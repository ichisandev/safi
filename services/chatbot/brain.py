"""Context assembly + compaction + fact extraction — the "brain" over the store.

Per turn the bot builds its prompt in a fixed order (persona -> long-term
summary -> relevant recalled facts -> recent buffer -> current message), mirroring
the layered-retrieval pattern used by mature LLM bots. Growth is bounded by
recursive summarization; durable knowledge is captured by LLM fact extraction.
"""

import json
import os
import re
import threading

from utils import config
from utils.logger import logger
from . import embeddings, gemini
from memory import store


_compact_locks_guard = threading.Lock()
_compact_locks: dict[str, threading.Lock] = {}


def _get_compact_lock(channel_id) -> threading.Lock:
    key = str(channel_id)
    with _compact_locks_guard:
        lock = _compact_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _compact_locks[key] = lock
        return lock


# --------------------------------------------------------------------------- #
# Persona
# --------------------------------------------------------------------------- #

def resolve_persona(guild_id) -> str:
    """Per-chat override if set, else the global default override, else the code default."""
    return (
        store.get_persona(guild_id)
        or store.get_persona("")
        or config.DEFAULT_PERSONA
    )


# --------------------------------------------------------------------------- #
# Context assembly
# --------------------------------------------------------------------------- #

MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "48000"))


def _msg_text_len(msg: dict) -> int:
    content = msg.get("content")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p.get("text", "")) for p in content if isinstance(p, dict))
    return 0


def _apply_prompt_budget(
    system_parts: list[str],
    history_msgs: list[dict],
    *,
    extra_idx: int | None = None,
    budget: int | None = None,
) -> tuple[list[str], list[dict]]:
    """Trim oldest history turns (and extra_context if still over) to fit ``budget``."""
    cap = MAX_PROMPT_CHARS if budget is None else budget
    total = sum(len(p) for p in system_parts) + sum(_msg_text_len(m) for m in history_msgs)
    while total > cap and len(history_msgs) > 1:
        dropped = history_msgs.pop(0)
        total -= _msg_text_len(dropped)
    if total > cap and extra_idx is not None and 0 <= extra_idx < len(system_parts):
        overflow = total - cap
        keep = max(500, len(system_parts[extra_idx]) - overflow)
        if keep < len(system_parts[extra_idx]):
            system_parts[extra_idx] = system_parts[extra_idx][:keep] + "\n…(konteks dipotong)"
    return system_parts, history_msgs


def build_messages(*, channel_id, guild_id, user_id, current_text, extra_context=None):
    """Assemble the OpenAI-style message list for a chat turn.

    Returns a list beginning with a system message (persona + memory) followed by
    the recent conversation rendered as alternating user/assistant turns.
    """
    system_parts = [resolve_persona(guild_id if guild_id is not None else channel_id)]

    overlay = store.get_persona_overlay(channel_id)
    if overlay:
        system_parts.append(
            "### Mode Persona / Roleplay Aktif (chat ini)\n"
            "Terapkan gaya bicara, karakter, dan arahan berikut secara konsisten di setiap balasan "
            "hingga pengguna meminta reset, sambil tetap mematuhi aturan inti dan penggunaan tool:\n"
            f"{overlay}"
        )

    summary = store.get_summary(channel_id)
    if summary:
        system_parts.append(f"### Ringkasan percakapan sebelumnya\n{summary}")

    memory_block = _recall_block(user_id, current_text, guild_id=guild_id)
    if memory_block:
        system_parts.append(f"### Yang kamu ingat\n{memory_block}")

    extra_idx = None
    if extra_context:
        extra_idx = len(system_parts)
        system_parts.append(extra_context)

    history_msgs = []
    for turn in store.recent_messages(channel_id, config.RECENT_BUFFER):
        if turn["role"] == "assistant":
            history_msgs.append({"role": "assistant", "content": turn["content"]})
        else:
            prefix = f"{turn['author']}: " if turn.get("author") else ""
            history_msgs.append({"role": "user", "content": f"{prefix}{turn['content']}"})

    system_parts, history_msgs = _apply_prompt_budget(
        system_parts, history_msgs, extra_idx=extra_idx
    )
    return [{"role": "system", "content": "\n\n".join(system_parts)}, *history_msgs]


# Facts below this confidence are surfaced but flagged tentative so the model
# treats them as uncertain rather than established.
_TENTATIVE_THRESHOLD = 0.5


def _recall_block(user_id, current_text, *, guild_id=store._UNSET) -> str:
    """Facts the bot should surface: the speaker's facts (newer + higher-confidence
    first, via the decayed store ranking) plus keyword matches on the message.

    When ``guild_id`` is provided, recall is strictly scoped to that server (or
    to the caller's own DM facts when ``guild_id is None``) so private DM secrets
    never leak into servers or across servers.
    """
    lines = []
    seen = set()

    def add(subject_label, predicate, obj, tentative=False):
        key = (subject_label, predicate, obj)
        if key in seen:
            return
        seen.add(key)
        prefix = "(mungkin) " if tentative else ""
        lines.append(f"- {prefix}{subject_label} {predicate} {obj}")

    if user_id is not None and not store.is_optout(user_id):
        # In DMs (guild_id is None), recall all of THIS user's own facts across DMs + servers.
        # In a server (guild_id is str), recall only facts from that server.
        rank_kwargs = {} if guild_id is None else {"guild_id": guild_id}
        for f in store.facts_ranked(f"user:{user_id}", **rank_kwargs):
            add("Pengguna", f["predicate"], f["object"], tentative=f["confidence"] < _TENTATIVE_THRESHOLD)

    # In DMs (guild_id is None), never search across other users' DM facts.
    if guild_id is not None:
        hits = list(store.search_facts(current_text, guild_id=guild_id))
        if embeddings.is_enabled():
            hits.extend(embeddings.semantic_search_facts(current_text, guild_id=guild_id))
        for f in hits:
            subj = f["subject"]
            if subj.startswith("user:"):
                uid = subj.split(":", 1)[1]
                if store.is_optout(uid):
                    continue
                label = "Pengguna" if str(uid) == str(user_id) else (
                    store.author_name(uid, guild_id=guild_id) or subj
                )
            elif subj.startswith("guild:"):
                label = "Grup"
            else:
                label = subj
            conf = f.get("confidence")
            tentative = conf is not None and float(conf) < _TENTATIVE_THRESHOLD
            add(label, f["predicate"], f["object"], tentative=tentative)

    # shortcut: cap recall at 20 facts; fine at hobby scale, revisit if users accrue more
    return "\n".join(lines[:20])


def recall_memory_tool(*, person=None, query=None, guild_id=None, caller_user_id=None, limit=20) -> str:
    """Execute the LLM-callable ``recall_memory`` tool strictly within ``guild_id``.

    Privacy guarantees:
    - Server context (``guild_id`` is a string): only facts recorded in that exact
      server are ever returned (never DMs, never other servers).
    - DM context (``guild_id is None``): only the caller's own DM facts are returned.
    - Opted-out users' facts are never surfaced.
    """
    person_clean = (person or "").strip()
    query_clean = (query or "").strip()
    if not person_clean and not query_clean:
        return "Berikan parameter 'person' (nama/mention) atau 'query' (kata kunci) untuk mencari memori."

    # DM privacy guard: global across all servers + DM, but strictly ONLY for the caller.
    if guild_id is None:
        if caller_user_id is None:
            return "Tidak ada memori yang tersedia di DM ini."
        if person_clean:
            cleaned = person_clean.strip("<@!>").lstrip("@")
            caller_name = store.author_name(caller_user_id)
            is_self = (
                cleaned == str(caller_user_id)
                or (caller_name and cleaned.lower() == caller_name.lower())
                or cleaned.lower() in ("aku", "saya", "gue", "gw", "me", "myself", "self")
            )
            if not is_self:
                return "Di DM, aku hanya bisa mengakses ingatan tentang kamu sendiri demi privasi."
        if store.is_optout(caller_user_id):
            return "Kamu memilih opt-out dari penyimpanan memori."
        facts = store.facts_ranked(f"user:{caller_user_id}", limit=limit)
        if query_clean:
            q_low = query_clean.lower()
            filtered = [f for f in facts if q_low in f["predicate"].lower() or q_low in f["object"].lower()]
            if filtered:
                facts = filtered
        if not facts:
            return "Belum ada fakta yang tersimpan tentang kamu."
        lines = [
            f"- {'(mungkin) ' if f['confidence'] < _TENTATIVE_THRESHOLD else ''}Kamu {f['predicate']} {f['object']}"
            for f in facts[:limit]
        ]
        return "\n".join(lines)

    # Server context: strictly scoped to guild_id.
    lines = []
    seen = set()

    def add_line(label, predicate, obj, tentative=False):
        key = (label, predicate, obj)
        if key in seen:
            return
        seen.add(key)
        prefix = "(mungkin) " if tentative else ""
        lines.append(f"- {prefix}{label} {predicate} {obj}")

    if person_clean:
        resolved = store.resolve_user(person_clean, guild_id=guild_id)
        if not resolved:
            return f"Tidak ditemukan ingatan tentang '{person_clean}' di server ini."
        target_uid, display_name = resolved
        if store.is_optout(target_uid):
            return f"{display_name} memilih untuk tidak menyimpan memori."
        facts = store.facts_ranked(f"user:{target_uid}", limit=limit, guild_id=guild_id)
        if query_clean:
            q_low = query_clean.lower()
            matched = [f for f in facts if q_low in f["predicate"].lower() or q_low in f["object"].lower()]
            if matched:
                facts = matched
        for f in facts:
            add_line(display_name, f["predicate"], f["object"], tentative=f["confidence"] < _TENTATIVE_THRESHOLD)
        if not lines:
            return f"Belum ada fakta yang tersimpan tentang {display_name} di server ini."
        return "\n".join(lines[:limit])

    # Query-only search across this server's live facts (FTS5 + optional embeddings).
    hits = list(store.search_facts(query_clean, limit=limit, guild_id=guild_id))
    if embeddings.is_enabled():
        hits.extend(embeddings.semantic_search_facts(query_clean, guild_id=guild_id, limit=limit))
    for f in hits:
        subj = f["subject"]
        if subj.startswith("user:"):
            uid = subj.split(":", 1)[1]
            if store.is_optout(uid):
                continue
            label = store.author_name(uid, guild_id=guild_id) or subj
        elif subj.startswith("guild:"):
            label = "Grup"
        else:
            label = subj
        conf = f.get("confidence")
        tentative = conf is not None and float(conf) < _TENTATIVE_THRESHOLD
        add_line(label, f["predicate"], f["object"], tentative=tentative)

    if not lines:
        return f"Tidak ada ingatan yang cocok dengan '{query_clean}' di server ini."
    return "\n".join(lines[:limit])


# --------------------------------------------------------------------------- #
# Chat history search, catch-up (/tldr), and briefings
# --------------------------------------------------------------------------- #

def search_history_tool(
    *,
    query: str | None = None,
    author: str | None = None,
    hours: float | None = None,
    channel_id=None,
    guild_id=None,
    limit: int = 12,
) -> str:
    """Search past chat messages scoped strictly to the current chat/group."""
    q = (query or "").strip() or None
    a = (author or "").strip() or None
    if not q and not a and not hours:
        return "Berikan setidaknya satu filter: 'query', 'author', atau 'hours'."
    since_ts = None
    if hours is not None:
        try:
            h = float(hours)
            if h > 0:
                import time
                since_ts = int(time.time() - h * 3600)
        except (TypeError, ValueError):
            pass

    if guild_id is None:
        rows = store.search_messages(
            q, channel_id=channel_id, guild_id=None, author=a, since_ts=since_ts, limit=limit
        )
    else:
        rows = store.search_messages(
            q, guild_id=guild_id, author=a, since_ts=since_ts, limit=limit
        )
    if not rows:
        return "Tidak ditemukan pesan yang cocok di riwayat chat."

    from datetime import datetime, timezone
    lines = []
    for r in reversed(rows):
        ts_str = datetime.fromtimestamp(int(r["ts"]), timezone.utc).strftime("%d %b %H:%M UTC")
        who = r["author"] if r["role"] == "user" and r["author"] else config.BOT_NAME
        snippet = " ".join(str(r["content"]).split())[:220]
        lines.append(f"[{ts_str}] {who}: {snippet}")
    return "\n".join(lines)


def summarize_catchup(channel_id, *, limit: int = 50, hours: float | None = None) -> str | None:
    """Produce a concise Indonesian TL;DR of recent messages in ``channel_id``."""
    rows = store.messages_since(channel_id, limit=limit, hours=hours)
    if not rows:
        return None
    transcript = "\n".join(
        f"{r['author'] or 'user'}: {r['content']}" if r["role"] == "user" else f"{config.BOT_NAME}: {r['content']}"
        for r in rows
    )
    system = (
        "Kamu adalah peringkas obrolan chat. Buat ringkasan TL;DR yang padat, jelas, "
        "dan mudah dibaca (pakai poin-poin singkat) dari percakapan berikut dalam Bahasa Indonesia. "
        "Sorot topik utama, keputusan penting, dan pertanyaan yang belum terjawab bila ada."
    )
    return gemini.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": transcript[:14000]}],
        timeout=90,
    )


def generate_briefing(topic: str, search_results: str | None) -> str | None:
    """Turn web search results into a short daily briefing post in Bahasa Indonesia."""
    system = (
        f"Kamu adalah {config.BOT_NAME}. Buat ringkasan briefing harian yang singkat, "
        "informatif, dan ramah dalam Bahasa Indonesia (pakai poin-poin) berdasarkan hasil pencarian berikut. "
        "Jangan mengarang fakta di luar hasil pencarian."
    )
    body = search_results or "(Tidak ada hasil pencarian terbaru.)"
    return gemini.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Topik briefing: {topic}\n\nHasil pencarian:\n{body[:12000]}"},
        ],
        timeout=90,
    )


# --------------------------------------------------------------------------- #
# Compaction (recursive summarization)
# --------------------------------------------------------------------------- #

def maybe_compact(channel_id) -> None:
    """If the channel has too many unsummarized messages, fold the oldest into the summary.

    Serialized per channel so concurrent turns never compact the same batch twice.
    """
    if store.unsummarized_count(channel_id) < config.SUMMARY_THRESHOLD:
        return

    with _get_compact_lock(channel_id):
        if store.unsummarized_count(channel_id) < config.SUMMARY_THRESHOLD:
            return

        batch = store.oldest_unsummarized(channel_id, config.SUMMARY_BATCH)
        if not batch:
            return

        transcript = "\n".join(
            f"{t['author'] or 'bot'}: {t['content']}" if t["role"] == "user" else f"{config.BOT_NAME}: {t['content']}"
            for t in batch
        )
        prior = store.get_summary(channel_id)

        system = (
            "Kamu adalah peringkas percakapan. Gabungkan ringkasan lama dengan transkrip baru "
            "menjadi satu ringkasan padat (maks ~200 kata) yang mempertahankan fakta penting, "
            "keputusan, dan nada. Tulis dalam Bahasa Indonesia, hanya ringkasannya."
        )
        user = f"Ringkasan lama:\n{prior or '(belum ada)'}\n\nTranskrip baru:\n{transcript}"

        result = gemini.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=gemini.get_fast_model(),
            timeout=90,
        )
        if result:
            store.set_summary(channel_id, result.strip(), batch[-1]["id"])
            logger.info("Compacted channel %s up to msg %s", channel_id, batch[-1]["id"])
        else:
            logger.warning(
                "Compaction LLM call returned no result for channel %s (batch up to msg %s); "
                "summary not advanced",
                channel_id, batch[-1]["id"],
            )


# --------------------------------------------------------------------------- #
# Fact extraction
# --------------------------------------------------------------------------- #

_EXTRACT_SYSTEM = (
    "Ekstrak fakta tahan-lama tentang pengguna dari pesan terbaru. Keluarkan HANYA JSON array. "
    "Setiap item: {\"predicate\": \"<relasi singkat spt 'suka','tinggal di','bernama','bekerja sebagai'>\", "
    "\"object\": \"<nilai singkat>\"}. "
    "Ambil hanya preferensi, identitas, atau keadaan yang stabil — bukan basa-basi, pertanyaan, "
    "atau hal sesaat. Nama panggilan bot (" + ", ".join(config.NICKNAME_LIST) + ") hanya menyapa bot; "
    "JANGAN dianggap nama pengguna. Jika ada daftar predicate yang sudah tersimpan, gunakan kembali "
    "nama predicate yang sama saat memperbarui fakta serupa agar tidak duplikat. Jika tidak ada fakta baru, keluarkan []."
)

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)

# Cheap greeting / filler tokens that almost never carry durable facts.
_GREETINGS = frozenset({
    "hai", "halo", "hello", "hi", "hey", "oi", "woi", "pagi", "siang", "sore",
    "malam", "thanks", "makasih", "terima", "kasih", "ok", "oke", "okay", "sip",
    "mantap", "wkwk", "wkwkwk", "haha", "hehe", "lol", "yoi", "yep", "yup",
    "iya", "ya", "yes", "no", "nggak", "ngga", "gak", "bye", "dadah",
})


def _looks_fact_bearing(text: str) -> bool:
    """Cheap pre-filter to skip an LLM call on obviously non-fact-bearing messages.

    Heuristic (documented): a message is worth extracting from only if it is not
    trivially short, not a pure question, and not a bare greeting/filler.
      - fewer than 3 word-tokens  -> skip (too little to assert anything durable)
      - ends with '?' and has no statement clause (no comma/period before it)
        -> skip (pure question, asking not telling)
      - every token is a greeting/filler word -> skip
    Conservative on purpose: when unsure it returns True so real facts are never
    dropped; the only goal is to avoid wasted LLM calls on the obvious cases.
    """
    t = text.strip()
    tokens = t.split()
    if len(tokens) < 3:
        return False
    low = t.lower()
    if low.endswith("?") and "," not in t and "." not in t[:-1]:
        return False
    words = [w.strip(".,!?;:'\"").lower() for w in tokens]
    if words and all(w in _GREETINGS or w == "" for w in words):
        return False
    return True


def extract_facts(user_id, guild_id, text, source_msg=None, *, channel_id=None) -> int:
    """Pull durable facts about a user from one message into the store. Returns count stored.

    Runs synchronously; callers should dispatch it to a worker thread so it never
    blocks the bot's event loop. Safe to no-op on malformed model output.

    Gated: returns 0 immediately (storing nothing) when the user has opted out of
    memory, and skips the LLM call entirely for messages the cheap heuristic
    ``_looks_fact_bearing`` rejects. When ``channel_id`` is given, includes the
    last 1-2 turns as read-only context and existing user predicates to reduce
    duplicates.
    """
    if user_id is None or len(text.strip()) < 4:
        return 0

    # Per-user opt-out: respect it before any work or storage.
    if store.is_optout(user_id):
        return 0

    # Cheap gate: avoid an LLM call on obviously non-fact-bearing messages.
    if not _looks_fact_bearing(text):
        return 0

    user_parts = []
    if channel_id is not None:
        try:
            recent = store.recent_messages(channel_id, 3)
            prior_turns = [t for t in recent if t.get("content") != text][-2:]
            if prior_turns:
                ctx_lines = [
                    f"{t.get('author') or t.get('role')}: {t.get('content', '')}"
                    for t in prior_turns
                ]
                user_parts.append("Konteks sebelumnya (hanya referensi, jangan ekstrak dari sini):\n" + "\n".join(ctx_lines))
        except Exception:  # noqa: BLE001
            pass

    try:
        rank_kwargs = {} if guild_id is None else {"guild_id": guild_id}
        existing = store.facts_ranked(f"user:{user_id}", **rank_kwargs)
        if existing:
            preds = sorted({f["predicate"] for f in existing})[:15]
            user_parts.append("Predicate yang sudah ada untuk pengguna ini: " + ", ".join(preds))
    except Exception:  # noqa: BLE001
        pass

    if user_parts:
        user_parts.append(f"Pesan terbaru pengguna:\n{text}")
        user_prompt = "\n\n".join(user_parts)
    else:
        user_prompt = text

    raw = gemini.chat(
        [
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        model=gemini.get_fast_model(),
        timeout=30,
        temperature=0,
    )
    if not raw:
        logger.warning(
            "Fact-extraction LLM call returned no result for user:%s (guild %s); skipping",
            user_id, guild_id,
        )
        return 0

    match = _JSON_ARRAY.search(raw)
    if not match:
        return 0
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return 0

    stored = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        predicate = str(item.get("predicate", "")).strip()
        obj = str(item.get("object", "")).strip()
        if not predicate or not obj or len(obj) > 200:
            continue
        fact_id = store.add_fact(
            f"user:{user_id}", predicate, obj,
            guild_id=guild_id, confidence=0.7, source_msg=source_msg,
        )
        embeddings.embed_fact_if_enabled(fact_id, predicate, obj)
        stored += 1
    if stored:
        logger.info("Stored %s fact(s) for user:%s", stored, user_id)
    return stored
