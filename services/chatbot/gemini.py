"""OpenRouter client (OpenAI-compatible) with retry logic.

Kept the module name `gemini` for backwards compatibility with existing imports.
The chat model is reached over the OpenAI-compatible /chat/completions endpoint,
configured via the LLM_BASE_URL / LLM_API_KEY / LLM_MODEL environment variables
(defaults point at OpenRouter).
"""

import json
import os
import threading
import time
import httpx
from dotenv import load_dotenv

from utils import config, metrics
from utils.logger import logger

load_dotenv()

BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODEL = os.environ.get("LLM_MODEL", "google/gemini-2.0-flash-exp:free")
FAST_MODEL = os.environ.get("LLM_FAST_MODEL", "").strip()
FALLBACK_MODELS = [
    m.strip() for m in os.environ.get("LLM_FALLBACK_MODEL", "").split(",") if m.strip()
]
STREAM_ENABLED = os.environ.get("LLM_STREAM", "1").strip().lower() not in ("0", "false", "no")

_client_lock = threading.Lock()
_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    """Return a shared pooled httpx.Client (lazy-initialized, thread-safe)."""
    global _client
    if _client is None or _client.is_closed:
        with _client_lock:
            if _client is None or _client.is_closed:
                _client = httpx.Client(
                    limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
                )
    return _client


def close_client() -> None:
    """Close the shared HTTP client cleanly."""
    global _client
    with _client_lock:
        if _client is not None and not _client.is_closed:
            _client.close()
        _client = None

# Curated list of cheap / popular OpenRouter models offered by the /model menu.
# Each entry: (label shown to the user, OpenRouter model id).
MODEL_CHOICES = [
    ("Gemini 2.0 Flash (gratis)", "google/gemini-2.0-flash-exp:free"),
    ("Llama 3.3 70B (murah)", "meta-llama/llama-3.3-70b-instruct"),
    ("DeepSeek V3 (murah)", "deepseek/deepseek-chat"),
    ("GPT-4o mini (murah)", "openai/gpt-4o-mini"),
    ("Claude 3.5 Haiku (murah)", "anthropic/claude-3.5-haiku"),
    ("Mistral Nemo (murah)", "mistralai/mistral-nemo"),
]

_MAX_RETRIES = 3


def _is_retryable_status(status_code: int) -> bool:
    """Retry only transient statuses: 408, 429, and 5xx."""
    return status_code in (408, 429) or status_code >= 500


def _retry_delay(attempt: int, resp: httpx.Response | None = None) -> float:
    """Honor Retry-After header (capped at 30s), else exponential backoff."""
    if resp is not None:
        ra = resp.headers.get("retry-after")
        if ra:
            try:
                val = float(ra.strip())
                if val > 0:
                    return min(val, 30.0)
            except ValueError:
                pass
    return float(2 ** attempt)


def _candidate_models(model: str | None) -> list[str]:
    """Return primary model followed by configured fallback models (deduplicated)."""
    primary = model or get_model()
    seen = {primary}
    out = [primary]
    for fb in FALLBACK_MODELS:
        if fb and fb not in seen:
            seen.add(fb)
            out.append(fb)
    return out

# Mutable runtime state: the model currently in use (starts from env / default).
_current_model = MODEL


def get_model():
    """Return the model id currently used for chat completions."""
    return _current_model


def get_fast_model():
    """Return ``FAST_MODEL`` if configured, else the active chat model."""
    return FAST_MODEL or get_model()


def set_model(model_id, *, persist: bool = True):
    """Override the model used for subsequent chat completions and persist in SQLite.

    Returns True if the id is one of the known MODEL_CHOICES, False otherwise
    (the model is still set, allowing arbitrary ids)."""
    global _current_model
    _current_model = str(model_id).strip()
    if persist:
        try:
            from memory import store
            store.set_setting("llm_model", _current_model)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed persisting llm_model: %s", exc)
    return any(_current_model == choice_id for _, choice_id in MODEL_CHOICES)


def reset_model(*, persist: bool = True):
    """Revert the active model back to env default ``MODEL``."""
    global _current_model
    _current_model = MODEL
    if persist:
        try:
            from memory import store
            store.delete_setting("llm_model")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed clearing persisted llm_model: %s", exc)
    return _current_model


def load_persisted_model():
    """Restore a previously saved ``llm_model`` from SQLite, if any."""
    global _current_model
    try:
        from memory import store
        saved = store.get_setting("llm_model")
        if saved:
            _current_model = saved
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed loading persisted llm_model: %s", exc)
    return _current_model


def get_model_label(model_id=None):
    """Human-friendly label for a model id (falls back to the raw id)."""
    model_id = model_id or _current_model
    for label, choice_id in MODEL_CHOICES:
        if choice_id == model_id:
            return label
    return model_id


def chat_message(messages, *, model=None, timeout=60, temperature=None, tools=None, tool_choice=None):
    """POST a chat-completions request. Returns the assistant message dict
    (inspect ``tool_calls``), or None after retries are exhausted."""
    client = _get_client()
    candidates = _candidate_models(model)
    t0 = time.monotonic()

    for idx, candidate in enumerate(candidates):
        payload = {"model": candidate, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = client.post(
                    f"{BASE_URL}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {API_KEY}"},
                    timeout=timeout,
                )
                if resp.status_code == 429:
                    if attempt >= _MAX_RETRIES:
                        logger.warning("Rate limited on %s (%s/%s)", candidate, attempt, _MAX_RETRIES)
                        break
                    wait = _retry_delay(attempt, resp)
                    logger.warning("Rate limited; retry in %ss (%s/%s)", wait, attempt, _MAX_RETRIES)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage") or {}
                metrics.record_llm(
                    (time.monotonic() - t0) * 1000.0,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    ok=True,
                )
                return body["choices"][0]["message"]
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                if not _is_retryable_status(code):
                    logger.warning("Non-retryable HTTP %s on model %s", code, candidate)
                    break
                if attempt >= _MAX_RETRIES:
                    logger.warning("HTTP %s on %s (%s/%s)", code, candidate, attempt, _MAX_RETRIES)
                    break
                wait = _retry_delay(attempt, e.response)
                logger.warning("HTTP %s; retry in %ss (%s/%s)", code, wait, attempt, _MAX_RETRIES)
                time.sleep(wait)
            except Exception as e:  # transport errors are non-fatal; retry
                logger.error("LLM error: %s", e)
                if attempt >= _MAX_RETRIES:
                    break
                time.sleep(2 ** attempt)

        if idx + 1 < len(candidates):
            logger.warning("Model %s failed; trying fallback model %s", candidate, candidates[idx + 1])

    metrics.record_llm((time.monotonic() - t0) * 1000.0, ok=False)
    logger.error("Max retries reached for LLM API.")
    return None


def chat_stream(messages, *, model=None, timeout=60, temperature=None, tools=None,
                tool_choice=None, on_delta=None):
    """Streaming SSE variant of ``chat_message``. Calls ``on_delta(text)`` as
    assistant text accumulates (only when no tool calls have started)."""
    payload = {"model": model or get_model(), "messages": messages, "stream": True}
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"

    client = _get_client()
    t0 = time.monotonic()
    for attempt in range(1, _MAX_RETRIES + 1):
        emitted_any = False
        try:
            with client.stream(
                "POST",
                f"{BASE_URL}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {API_KEY}"},
                timeout=timeout,
            ) as resp:
                if resp.status_code == 429:
                    if attempt >= _MAX_RETRIES:
                        break
                    wait = _retry_delay(attempt, resp)
                    logger.warning("Rate limited (stream); retry in %ss (%s/%s)", wait, attempt, _MAX_RETRIES)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()

                ctype = (resp.headers.get("content-type") or "").lower()
                if "application/json" in ctype:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    usage = data.get("usage") or {}
                    metrics.record_llm(
                        (time.monotonic() - t0) * 1000.0,
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        ok=True,
                    )
                    msg = data["choices"][0]["message"]
                    if on_delta and msg.get("content") and not msg.get("tool_calls"):
                        on_delta(msg["content"])
                    return msg

                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls_by_idx: dict[int, dict] = {}
                usage: dict = {}

                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if rc:
                        reasoning_parts.append(rc)

                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        entry = tool_calls_by_idx.setdefault(
                            idx,
                            {"id": "", "type": tc.get("type", "function"), "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

                    text_piece = delta.get("content")
                    if text_piece:
                        content_parts.append(text_piece)
                        emitted_any = True
                        if on_delta is not None and not tool_calls_by_idx:
                            try:
                                on_delta("".join(content_parts))
                            except Exception:  # noqa: BLE001
                                pass

                msg: dict = {
                    "role": "assistant",
                    "content": "".join(content_parts) if content_parts else None,
                }
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls_by_idx:
                    msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
                metrics.record_llm(
                    (time.monotonic() - t0) * 1000.0,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    ok=True,
                )
                return msg
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if not emitted_any and code in (400, 404, 422, 501):
                logger.info("Stream rejected (HTTP %s); falling back to chat_message", code)
                return chat_message(
                    messages, model=model, timeout=timeout, temperature=temperature,
                    tools=tools, tool_choice=tool_choice,
                )
            if not _is_retryable_status(code):
                logger.warning("Non-retryable stream HTTP %s", code)
                break
            if attempt >= _MAX_RETRIES:
                break
            wait = _retry_delay(attempt, e.response)
            logger.warning("Stream HTTP %s; retry in %ss (%s/%s)", code, wait, attempt, _MAX_RETRIES)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            logger.error("LLM stream error: %s", e)
            if attempt >= _MAX_RETRIES:
                break
            time.sleep(2 ** attempt)

    logger.error("Max retries reached for LLM stream API; falling back to chat_message.")
    return chat_message(
        messages, model=model, timeout=timeout, temperature=temperature,
        tools=tools, tool_choice=tool_choice,
    )


_ORIGINAL_CHAT_MESSAGE = chat_message
_ORIGINAL_CHAT_STREAM = chat_stream


def chat(messages, *, model=None, timeout=60, temperature=None):
    """Like ``chat_message`` but returns only the text (or None)."""
    msg = chat_message(messages, model=model, timeout=timeout, temperature=temperature)
    return None if msg is None else msg.get("content")


def generate_content(prompt, tools=None):
    """One-shot prompt under the default persona, for the JSON skills (poll, bill_note, ...).

    Returns an object with ``.text``, or None on failure. ``tools`` is ignored.
    """
    text = chat([
        {"role": "system", "content": config.DEFAULT_PERSONA},
        {"role": "user", "content": _build_user_content(prompt)},
    ])
    return None if text is None else type("Response", (), {"text": text})()


def _build_user_content(prompt):
    """Normalise the various prompt shapes used across skills into message content."""
    if isinstance(prompt, str):
        return prompt

    if isinstance(prompt, list):
        # Pure list of strings -> plain text.
        if all(isinstance(p, str) for p in prompt):
            return "\n".join(prompt)

        # Multimodal list: dicts with {"mime_type", "data"} (base64) become image_url
        # parts, plain strings become text parts. This matches the shape produced by
        # chatbot.get_image_prompt.
        parts = []
        for p in prompt:
            if isinstance(p, dict) and "data" in p:
                mime = p.get("mime_type", "image/jpeg")
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{p['data']}"},
                })
            elif isinstance(p, str):
                parts.append({"type": "text", "text": p})
        return parts if parts else str(prompt)

    return str(prompt)
