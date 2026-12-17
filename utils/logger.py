"""Logging configuration for safi with secret redaction."""

import logging
import os
import re
import sys

_SECRET_PATTERNS = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "sk-[REDACTED]"),
    (re.compile(r"\bbot\d{6,}:[A-Za-z0-9_-]{20,}\b"), "bot[REDACTED]"),
)
_SECRET_ENV_KEYS = (
    "DISCORD_TOKEN", "TELEGRAM_BOT_TOKEN", "LLM_API_KEY", "VISION_API_KEY",
    "IMAGE_API_KEY", "EMBEDDING_API_KEY", "AUDIO_API_KEY", "SEARXNG_SECRET",
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, Bearer tokens, and configured secret env values."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    for key in _SECRET_ENV_KEYS:
        val = os.environ.get(key, "").strip()
        if len(val) >= 12 and val in out:
            out = out.replace(val, "[REDACTED]")
    return out


class _SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_secrets(rendered)
            if redacted != rendered:
                record.msg = redacted
                record.args = ()
        except Exception:  # noqa: BLE001
            pass
        return True


logger = logging.getLogger("safi")
if not logger.handlers:
    level_name = os.environ.get("LOG_LEVEL", "INFO").strip().upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))
    handler.addFilter(_SecretRedactingFilter())
    logger.addHandler(handler)
