"""Optional OpenAI-compatible embeddings for hybrid semantic memory recall.

Opt-in via ``EMBEDDING_MODEL`` env var. When unset, all functions cleanly no-op
so the bot runs purely on SQLite FTS5 with zero extra network calls.
"""

import math
import os
import threading

import httpx

from memory import store
from utils.logger import logger

_ORIGINAL_HTTPX_POST = httpx.post
_client_lock = threading.Lock()
_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    global _client
    if _client is None or _client.is_closed:
        with _client_lock:
            if _client is None or _client.is_closed:
                _client = httpx.Client(
                    limits=httpx.Limits(max_keepalive_connections=5, max_connections=10),
                )
    return _client


def close_client() -> None:
    global _client
    with _client_lock:
        if _client is not None and not _client.is_closed:
            _client.close()
        _client = None


def is_enabled() -> bool:
    return bool(os.environ.get("EMBEDDING_MODEL", "").strip())


def embed_text(text: str) -> list[float] | None:
    model = os.environ.get("EMBEDDING_MODEL", "").strip()
    if not model or not (text or "").strip():
        return None
    base_url = os.environ.get(
        "EMBEDDING_BASE_URL",
        os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    ).rstrip("/")
    api_key = os.environ.get(
        "EMBEDDING_API_KEY",
        os.environ.get("LLM_API_KEY", ""),
    )
    try:
        poster = _get_client().post if httpx.post is _ORIGINAL_HTTPX_POST else httpx.post
        resp = poster(
            f"{base_url}/embeddings",
            json={"model": model, "input": text[:2000]},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        if data and isinstance(data[0].get("embedding"), list):
            return [float(x) for x in data[0]["embedding"]]
    except Exception as exc:  # noqa: BLE001
        logger.info("Embedding request failed: %s", exc)
    return None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def embed_fact_if_enabled(fact_id: int, predicate: str, obj: str) -> bool:
    if not is_enabled():
        return False
    vec = embed_text(f"{predicate} {obj}")
    if not vec:
        return False
    store.set_fact_embedding(fact_id, vec)
    return True


def semantic_search_facts(
    query: str,
    *,
    guild_id=store._UNSET,
    subject: str | None = None,
    limit: int = 6,
    min_score: float = 0.45,
) -> list[dict]:
    if not is_enabled() or not (query or "").strip():
        return []
    qvec = embed_text(query)
    if not qvec:
        return []
    rows = store.facts_with_embeddings(guild_id=guild_id, subject=subject)
    scored = []
    for row in rows:
        sim = cosine_similarity(qvec, row["vector"])
        if sim >= min_score:
            scored.append((sim, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:limit]]


def backfill_missing_embeddings(limit: int = 50) -> int:
    """Compute embeddings for up to ``limit`` live facts that lack one."""
    if not is_enabled():
        return 0
    missing = store.facts_without_embeddings(limit=limit)
    embedded = 0
    for row in missing:
        if embed_fact_if_enabled(row["id"], row["predicate"], row["object"]):
            embedded += 1
    if embedded:
        logger.info("Backfilled embeddings for %d/%d facts", embedded, len(missing))
    return embedded
