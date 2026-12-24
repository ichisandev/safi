"""Regex builder for detecting bot-name mentions."""

import re

from utils import config


def get_regex(nicknames=None):
    raw = nicknames if nicknames else config.NICKNAME_LIST
    cleaned = sorted(
        {str(n).strip().lower() for n in raw if str(n).strip()},
        key=len,
        reverse=True,
    )
    if not cleaned:
        cleaned = sorted(
            {str(n).strip().lower() for n in config.NICKNAME_LIST if str(n).strip()},
            key=len,
            reverse=True,
        )
    names = "|".join(re.escape(n) for n in cleaned)
    return r"(?<![\w@])(?:" + names + r")(?!\w)"
