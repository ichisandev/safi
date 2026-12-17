"""Lightweight in-memory runtime metrics (tool usage, LLM latency/tokens, errors, uptime)."""

from collections import Counter
import threading
import time

_LOCK = threading.Lock()
_STARTED_AT = time.time()
_TOOL_COUNTS: Counter[str] = Counter()
_EVENT_COUNTS: Counter[str] = Counter()
_LLM_STATS = {
    "calls": 0,
    "errors": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_latency_ms": 0.0,
    "last_latency_ms": 0.0,
}


def record_tool(name: str) -> None:
    with _LOCK:
        _TOOL_COUNTS[name] += 1


def record_event(name: str) -> None:
    with _LOCK:
        _EVENT_COUNTS[name] += 1


def record_llm(
    latency_ms: float,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    ok: bool = True,
) -> None:
    with _LOCK:
        _LLM_STATS["calls"] += 1
        if not ok:
            _LLM_STATS["errors"] += 1
        _LLM_STATS["prompt_tokens"] += max(0, int(prompt_tokens or 0))
        _LLM_STATS["completion_tokens"] += max(0, int(completion_tokens or 0))
        _LLM_STATS["total_latency_ms"] += max(0.0, float(latency_ms or 0.0))
        _LLM_STATS["last_latency_ms"] = max(0.0, float(latency_ms or 0.0))


def snapshot() -> dict:
    with _LOCK:
        calls = _LLM_STATS["calls"]
        avg_ms = (_LLM_STATS["total_latency_ms"] / calls) if calls else 0.0
        return {
            "uptime_seconds": int(max(0, time.time() - _STARTED_AT)),
            "tools": dict(_TOOL_COUNTS),
            "events": dict(_EVENT_COUNTS),
            "llm": {
                "calls": calls,
                "errors": _LLM_STATS["errors"],
                "prompt_tokens": _LLM_STATS["prompt_tokens"],
                "completion_tokens": _LLM_STATS["completion_tokens"],
                "avg_latency_ms": round(avg_ms, 1),
                "last_latency_ms": round(_LLM_STATS["last_latency_ms"], 1),
            },
        }


def reset() -> None:
    global _STARTED_AT
    with _LOCK:
        _STARTED_AT = time.time()
        _TOOL_COUNTS.clear()
        _EVENT_COUNTS.clear()
        _LLM_STATS.update(
            calls=0,
            errors=0,
            prompt_tokens=0,
            completion_tokens=0,
            total_latency_ms=0.0,
            last_latency_ms=0.0,
        )
