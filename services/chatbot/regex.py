"""Regex builder for detecting bot-name mentions."""

import re

from utils import config


def get_regex(nicknames=None):
    raw = nicknames if nicknames else config.NICKNAME_LIST
    names = "|".join(re.escape(str(n).strip().lower()) for n in raw if str(n).strip())
    if not names:
        names = "|".join(re.escape(n) for n in config.NICKNAME_LIST)
    return (
        r"\s(" + names + r")\b|\b(" + names + r")\s|\A(" + names + r")|@(" + names + r")"
    )
