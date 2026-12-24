"""Persistent memory layer for safi.

A single SQLite file holds four kinds of memory:

- ``messages``        episodic log of every turn (survives restarts)
- ``channel_summary`` recursive rolling summary per channel (bounds growth)
- ``facts``           extracted subject/predicate/object knowledge about users
- ``persona``         per-guild system prompt, editable by admins

Recall is keyword-based via FTS5 (no vector DB, no embedding model): at hobby
scale (hundreds of memories per user) FTS5 gives good recall with zero marginal
cost, full determinism, and no extra dependencies. Swap in embeddings only if
real conceptual-recall misses appear.

All access goes through this module so the rest of the bot never touches SQL.
The connection is guarded by a lock because the bot dispatches updates on a
single loop; fact
extraction runs in a worker thread.
"""

import datetime
import json
import math
import os
import sqlite3
import threading
import time
from zoneinfo import ZoneInfo

from utils import config
from utils.logger import logger

_UNSET = object()

DB_PATH = os.environ.get("MEMORY_DB_PATH", os.path.join(os.path.dirname(__file__), "safi_memory.db"))

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    guild_id   TEXT,
    channel_id TEXT NOT NULL,
    user_id    TEXT,
    author     TEXT,
    role       TEXT NOT NULL,          -- 'user' | 'assistant'
    content    TEXT NOT NULL,
    ts         INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_msg_channel_ts ON messages(channel_id, ts);

CREATE TABLE IF NOT EXISTS channel_summary (
    channel_id   TEXT PRIMARY KEY,
    summary      TEXT NOT NULL,
    covered_upto INTEGER NOT NULL      -- messages.id of last summarized row
);

CREATE TABLE IF NOT EXISTS facts (
    id            INTEGER PRIMARY KEY,
    guild_id      TEXT,
    subject       TEXT NOT NULL,       -- 'user:<id>' or a topic name
    predicate     TEXT NOT NULL,       -- 'likes', 'is', 'lives_in', ...
    object        TEXT NOT NULL,
    confidence    REAL DEFAULT 0.7,
    source_msg    INTEGER,
    created_at    INTEGER NOT NULL,
    superseded_by INTEGER              -- id of a fact that replaces this one
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject) WHERE superseded_by IS NULL;

-- FTS mirror of facts for keyword recall. Kept in sync by triggers.
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    subject, predicate, object,
    content='facts', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, subject, predicate, object)
    VALUES (new.id, new.subject, new.predicate, new.object);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, subject, predicate, object)
    VALUES ('delete', old.id, old.subject, old.predicate, old.object);
END;

CREATE TABLE IF NOT EXISTS persona (
    guild_id      TEXT PRIMARY KEY,    -- '' for the global default override
    system_prompt TEXT NOT NULL,
    updated_by    TEXT,
    updated_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS persona_overlays (
    channel_id  TEXT PRIMARY KEY,
    overlay     TEXT NOT NULL,
    updated_by  TEXT,
    updated_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS prefs (
    user_id    TEXT PRIMARY KEY,
    optout     INTEGER NOT NULL DEFAULT 0,   -- 1 = user opted out of memory/fact extraction
    timezone   TEXT,                         -- IANA timezone name, e.g. 'Asia/Jakarta'
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id         INTEGER PRIMARY KEY,
    guild_id   TEXT,
    channel_id TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    text       TEXT NOT NULL,
    remind_at  INTEGER NOT NULL,
    recurrence TEXT,                         -- NULL | 'daily' | 'weekly'
    sent       INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(sent, remind_at);

CREATE TABLE IF NOT EXISTS channel_settings (
    channel_id TEXT PRIMARY KEY,
    mode       TEXT NOT NULL DEFAULT 'normal', -- 'normal' | 'active' | 'muted'
    triggers   TEXT,                           -- JSON list subset of ['mention', 'reply', 'regex']; NULL = all
    updated_by TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS guild_settings (
    guild_id   TEXT PRIMARY KEY,
    nicknames  TEXT,                           -- JSON list of custom nicknames
    updated_by TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS briefings (
    id            INTEGER PRIMARY KEY,
    guild_id      TEXT,
    channel_id    TEXT NOT NULL,
    topic         TEXT NOT NULL,
    hour          INTEGER NOT NULL,
    minute        INTEGER NOT NULL DEFAULT 0,
    timezone      TEXT NOT NULL DEFAULT 'Asia/Jakarta',
    last_run_date TEXT,
    created_by    TEXT,
    created_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS birthdays (
    guild_id         TEXT NOT NULL,
    user_id          TEXT NOT NULL,
    month            INTEGER NOT NULL,
    day              INTEGER NOT NULL,
    label            TEXT,
    channel_id       TEXT,
    last_wished_year INTEGER,
    PRIMARY KEY (guild_id, user_id)
);

CREATE TABLE IF NOT EXISTS fact_embeddings (
    fact_id INTEGER PRIMARY KEY,
    vector  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    guild_id    TEXT,
    channel_id  TEXT NOT NULL,
    message_id  TEXT,
    user_id     TEXT,
    author      TEXT,
    filename    TEXT,
    url         TEXT NOT NULL,
    caption     TEXT,
    description TEXT,
    ts          INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_channel_ts ON images(channel_id, ts);

CREATE TABLE IF NOT EXISTS videos (
    id          INTEGER PRIMARY KEY,
    guild_id    TEXT,
    channel_id  TEXT NOT NULL,
    message_id  TEXT,
    user_id     TEXT,
    author      TEXT,
    filename    TEXT,
    url         TEXT NOT NULL,
    caption     TEXT,
    duration    REAL,
    description TEXT,
    ts          INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_videos_channel_ts ON videos(channel_id, ts);

CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id            INTEGER PRIMARY KEY,
    user_id       TEXT NOT NULL,
    guild_id      TEXT,
    channel_id    TEXT NOT NULL,
    title         TEXT NOT NULL,
    instruction   TEXT NOT NULL,
    schedule_spec TEXT NOT NULL,
    tz            TEXT NOT NULL DEFAULT 'Asia/Jakarta',
    next_run_at   INTEGER,
    last_run_at   INTEGER,
    last_status   TEXT,
    run_count     INTEGER NOT NULL DEFAULT 0,
    max_runs      INTEGER,
    enabled       INTEGER NOT NULL DEFAULT 1,
    created_at    INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_due ON scheduled_tasks(enabled, next_run_at);

CREATE TABLE IF NOT EXISTS scheduled_task_runs (
    id      INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL,
    ran_at  INTEGER NOT NULL,
    status  TEXT NOT NULL,
    output  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scheduled_task_runs_task ON scheduled_task_runs(task_id, ran_at DESC);

CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """Apply additive schema migrations for existing SQLite databases."""
    rem_cols = {r[1] for r in conn.execute("PRAGMA table_info(reminders)").fetchall()}
    if "recurrence" not in rem_cols:
        conn.execute("ALTER TABLE reminders ADD COLUMN recurrence TEXT")
    pref_cols = {r[1] for r in conn.execute("PRAGMA table_info(prefs)").fetchall()}
    if "timezone" not in pref_cols:
        conn.execute("ALTER TABLE prefs ADD COLUMN timezone TEXT")
    ch_cols = {r[1] for r in conn.execute("PRAGMA table_info(channel_settings)").fetchall()}
    if "triggers" not in ch_cols:
        conn.execute("ALTER TABLE channel_settings ADD COLUMN triggers TEXT")


def _connect() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute("PRAGMA busy_timeout=5000")
        _conn.execute("PRAGMA foreign_keys=ON")
        _conn.executescript(SCHEMA)
        _migrate(_conn)
        _conn.commit()
    return _conn


def init(db_path: str | None = None) -> None:
    """Open (or reopen) the database. Call once at startup."""
    global _conn, DB_PATH
    with _lock:
        if db_path is not None:
            DB_PATH = db_path
            if _conn is not None:
                _conn.close()
                _conn = None
        _connect()


def close() -> None:
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None


# --------------------------------------------------------------------------- #
# Runtime settings & online backups
# --------------------------------------------------------------------------- #

def get_setting(key: str, default: str | None = None) -> str | None:
    with _lock:
        row = _connect().execute(
            "SELECT value FROM settings WHERE key = ?", (str(key),)
        ).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO settings(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (str(key), str(value), int(time.time())),
        )
        conn.commit()


def delete_setting(key: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute("DELETE FROM settings WHERE key = ?", (str(key),))
        conn.commit()


def backup_db(backup_dir: str | None = None, *, keep: int = 5) -> str | None:
    """Create a safe online SQLite backup and rotate older snapshots."""
    if not DB_PATH or DB_PATH == ":memory:":
        return None
    src_dir = os.path.dirname(os.path.abspath(DB_PATH))
    stem = os.path.splitext(os.path.basename(DB_PATH))[0]
    target_dir = backup_dir or os.path.join(src_dir, "backups")
    os.makedirs(target_dir, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    dst_path = os.path.join(target_dir, f"{stem}_{stamp}.db")
    with _lock:
        src_conn = _connect()
        dst_conn = sqlite3.connect(dst_path)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    if keep > 0:
        prefix = f"{stem}_"
        snaps = [
            os.path.join(target_dir, name)
            for name in os.listdir(target_dir)
            if name.startswith(prefix) and name.endswith(".db")
        ]
        snaps.sort(key=lambda p: (os.path.getmtime(p), p), reverse=True)
        for old in snaps[keep:]:
            try:
                os.remove(old)
            except OSError:
                pass
    logger.info("Created SQLite backup: %s", dst_path)
    return dst_path


# --------------------------------------------------------------------------- #
# Episodic log
# --------------------------------------------------------------------------- #

def store_message(channel_id, role, content, *, guild_id=None, user_id=None, author=None) -> int:
    """Append one turn to the episodic log. Returns the new row id."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO messages (guild_id, channel_id, user_id, author, role, content, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_s(guild_id), str(channel_id), _s(user_id), author, role, content, int(time.time())),
        )
        conn.commit()
        return cur.lastrowid


def recent_messages(channel_id, limit=20):
    """Return the last ``limit`` turns for a channel, oldest first."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT author, role, content FROM messages WHERE channel_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (str(channel_id), limit),
        ).fetchall()
    return list(reversed([dict(r) for r in rows]))


def unsummarized_count(channel_id) -> int:
    """How many messages in this channel are not yet folded into the summary."""
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT covered_upto FROM channel_summary WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
        upto = row["covered_upto"] if row else 0
        c = conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE channel_id = ? AND id > ?",
            (str(channel_id), upto),
        ).fetchone()
    return c["n"]


def oldest_unsummarized(channel_id, limit):
    """Return the oldest unsummarized messages (for compaction), oldest first."""
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT covered_upto FROM channel_summary WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
        upto = row["covered_upto"] if row else 0
        rows = conn.execute(
            "SELECT id, author, role, content FROM messages WHERE channel_id = ? AND id > ? "
            "ORDER BY id ASC LIMIT ?",
            (str(channel_id), upto, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Channel summary (compaction)
# --------------------------------------------------------------------------- #

def get_summary(channel_id) -> str:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT summary FROM channel_summary WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
    return row["summary"] if row else ""


def set_summary(channel_id, summary, covered_upto) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO channel_summary (channel_id, summary, covered_upto) VALUES (?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET summary = excluded.summary, "
            "covered_upto = excluded.covered_upto",
            (str(channel_id), summary, covered_upto),
        )
        conn.commit()


# --------------------------------------------------------------------------- #
# Facts
# --------------------------------------------------------------------------- #

def add_fact(subject, predicate, obj, *, guild_id=None, confidence=0.7, source_msg=None) -> int:
    """Store a fact. If an identical (subject, predicate) exists, supersede it."""
    with _lock:
        conn = _connect()
        now = int(time.time())
        cur = conn.execute(
            "INSERT INTO facts (guild_id, subject, predicate, object, confidence, source_msg, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_s(guild_id), subject, predicate, obj, confidence, source_msg, now),
        )
        new_id = cur.lastrowid
        # Deprecate older live facts with the same subject+predicate in the same scope (guild or DM).
        conn.execute(
            "UPDATE facts SET superseded_by = ? "
            "WHERE subject = ? AND predicate = ? AND guild_id IS ? AND id != ? AND superseded_by IS NULL",
            (new_id, subject, predicate, _s(guild_id), new_id),
        )
        conn.commit()
        return new_id


def remember(subject, predicate, obj, *, guild_id=None, confidence=0.9, source_msg=None) -> int:
    """Store an explicitly user-stated fact ('remember that ...') at high confidence.

    Thin wrapper over ``add_fact`` (reusing its supersede logic) with a higher
    default confidence, since explicit statements are more reliable than facts
    inferred by the extractor.
    """
    return add_fact(
        subject, predicate, obj,
        guild_id=guild_id, confidence=confidence, source_msg=source_msg,
    )


def facts_for(subject, limit=25):
    """All live facts for a subject (e.g. a user), newest first."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, guild_id, predicate, object FROM facts WHERE subject = ? AND superseded_by IS NULL "
            "ORDER BY id DESC LIMIT ?",
            (subject, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# Half-life (seconds) for the recency factor used by facts_ranked. ~60 days: a
# 60-day-old fact is weighted half as much as a brand-new one of equal confidence.
_RECENCY_HALF_LIFE = 60 * 24 * 3600


def facts_ranked(subject, limit=25, *, guild_id=_UNSET):
    """Live facts for a subject ordered by a decayed relevance score, best first.

    score = confidence * recency_factor, where recency_factor decays exponentially
    with age (half-life ``_RECENCY_HALF_LIFE``). Newer and/or higher-confidence
    facts rank first. When ``guild_id`` is provided (including ``None`` for DMs),
    only facts stored in that scope are returned.
    """
    now = int(time.time())
    with _lock:
        conn = _connect()
        if guild_id is _UNSET:
            rows = conn.execute(
                "SELECT predicate, object, confidence, created_at FROM facts "
                "WHERE subject = ? AND superseded_by IS NULL",
                (subject,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT predicate, object, confidence, created_at FROM facts "
                "WHERE subject = ? AND guild_id IS ? AND superseded_by IS NULL",
                (subject, _s(guild_id)),
            ).fetchall()
    scored = []
    for r in rows:
        d = dict(r)
        conf = d.get("confidence")
        conf = 0.7 if conf is None else float(conf)
        age = max(0, now - int(d.get("created_at") or now))
        recency = math.exp(-age / _RECENCY_HALF_LIFE)
        scored.append({
            "predicate": d["predicate"],
            "object": d["object"],
            "confidence": conf,
            "score": conf * recency,
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:limit]


def search_facts(query, limit=8, *, guild_id=_UNSET):
    """FTS5 keyword recall over all live facts, ranked by bm25.

    Returns dicts with keys subject/predicate/object/confidence. When ``guild_id``
    is provided (including ``None`` for DMs), results are scoped strictly to that
    guild/DM.
    """
    match = _fts_query(query)
    if not match:
        return []
    with _lock:
        conn = _connect()
        try:
            if guild_id is _UNSET:
                rows = conn.execute(
                    "SELECT f.subject, f.predicate, f.object, f.confidence FROM facts_fts "
                    "JOIN facts f ON f.id = facts_fts.rowid "
                    "WHERE facts_fts MATCH ? AND f.superseded_by IS NULL "
                    "ORDER BY bm25(facts_fts) LIMIT ?",
                    (match, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT f.subject, f.predicate, f.object, f.confidence FROM facts_fts "
                    "JOIN facts f ON f.id = facts_fts.rowid "
                    "WHERE facts_fts MATCH ? AND f.guild_id IS ? AND f.superseded_by IS NULL "
                    "ORDER BY bm25(facts_fts) LIMIT ?",
                    (match, _s(guild_id), limit),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
    return [dict(r) for r in rows]


def author_name(user_id, *, guild_id=_UNSET) -> str | None:
    """Return the most recent known Telegram name for ``user_id`` (optionally scoped to ``guild_id``)."""
    with _lock:
        conn = _connect()
        if guild_id is _UNSET:
            row = conn.execute(
                "SELECT author FROM messages WHERE user_id = ? AND author IS NOT NULL "
                "ORDER BY id DESC LIMIT 1",
                (str(user_id),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT author FROM messages WHERE user_id = ? AND guild_id IS ? AND author IS NOT NULL "
                "ORDER BY id DESC LIMIT 1",
                (str(user_id), _s(guild_id)),
            ).fetchone()
    return row["author"] if row else None


def resolve_user(name_or_id: str, *, guild_id) -> tuple[str, str] | None:
    """Resolve an @username, numeric ID, username, or stored name fact
    to ``(user_id, display_name)`` strictly within ``guild_id``.

    Returns ``None`` if no matching user exists in that guild.
    """
    if not name_or_id:
        return None
    raw = name_or_id.strip()
    if not raw:
        return None

    # Strip a <@123> style wrapper or a leading '@'
    cleaned = raw
    if cleaned.startswith("<@") and cleaned.endswith(">"):
        cleaned = cleaned[2:-1].lstrip("!")
    elif cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    if not cleaned:
        return None

    gid = _s(guild_id)
    with _lock:
        conn = _connect()

        # 1. Numeric Telegram user ID
        if cleaned.isdigit():
            row = conn.execute(
                "SELECT user_id, author FROM messages "
                "WHERE user_id = ? AND guild_id IS ? ORDER BY id DESC LIMIT 1",
                (cleaned, gid),
            ).fetchone()
            if row:
                return (row["user_id"], row["author"] or f"user:{cleaned}")
            fact_row = conn.execute(
                "SELECT 1 FROM facts WHERE subject = ? AND guild_id IS ? AND superseded_by IS NULL LIMIT 1",
                (f"user:{cleaned}", gid),
            ).fetchone()
            if fact_row:
                return (cleaned, f"user:{cleaned}")
            return None

        # 2. Exact case-insensitive username match in this guild's messages
        row = conn.execute(
            "SELECT user_id, author FROM messages "
            "WHERE guild_id IS ? AND user_id IS NOT NULL AND LOWER(author) = LOWER(?) "
            "ORDER BY id DESC LIMIT 1",
            (gid, cleaned),
        ).fetchone()
        if row:
            return (row["user_id"], row["author"])

        # 3. Partial username match in this guild's messages
        row = conn.execute(
            "SELECT user_id, author FROM messages "
            "WHERE guild_id IS ? AND user_id IS NOT NULL AND LOWER(author) LIKE LOWER(?) "
            "ORDER BY id DESC LIMIT 1",
            (gid, f"%{cleaned}%"),
        ).fetchone()
        if row:
            return (row["user_id"], row["author"])

        # 4. Fallback: match a stored name fact (e.g. bernama/nama/name) in this guild
        row = conn.execute(
            "SELECT subject, object FROM facts "
            "WHERE guild_id IS ? AND superseded_by IS NULL AND subject LIKE 'user:%' "
            "AND LOWER(predicate) IN ('bernama', 'nama', 'name', 'dipanggil', 'panggilan') "
            "AND LOWER(object) LIKE LOWER(?) "
            "ORDER BY id DESC LIMIT 1",
            (gid, f"%{cleaned}%"),
        ).fetchone()
        if row:
            uid = row["subject"].split(":", 1)[1]
            return (uid, row["object"])

    return None


def delete_fact(fact_id, subject) -> bool:
    """Hard-delete a single fact by id only if its subject matches. Returns True if deleted."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "DELETE FROM facts WHERE id = ? AND subject = ?",
            (int(fact_id), subject),
        )
        conn.commit()
        return cur.rowcount > 0


def forget_subject(subject) -> int:
    """Hard-delete every fact for a subject. Returns rows removed."""
    with _lock:
        conn = _connect()
        cur = conn.execute("DELETE FROM facts WHERE subject = ?", (subject,))
        conn.commit()
        return cur.rowcount


# --------------------------------------------------------------------------- #
# Reminders
# --------------------------------------------------------------------------- #

_RECURRENCE_SECONDS = {
    "daily": 86400,
    "weekly": 7 * 86400,
}


def add_reminder(user_id, channel_id, text, remind_at, *, guild_id=None, recurrence=None) -> int:
    """Schedule a reminder for ``user_id`` in ``channel_id`` at unix timestamp ``remind_at``."""
    rec = recurrence if recurrence in _RECURRENCE_SECONDS else None
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO reminders (guild_id, channel_id, user_id, text, remind_at, recurrence, sent, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (_s(guild_id), str(channel_id), str(user_id), text, int(remind_at), rec, int(time.time())),
        )
        conn.commit()
        return cur.lastrowid


def due_reminders(now=None) -> list[dict]:
    """Return unsent reminders whose ``remind_at <= now``, ordered by ``remind_at ASC``."""
    cutoff = int(time.time()) if now is None else int(now)
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, guild_id, channel_id, user_id, text, remind_at, recurrence, sent, created_at "
            "FROM reminders WHERE sent = 0 AND remind_at <= ? "
            "ORDER BY remind_at ASC, id ASC",
            (cutoff,),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_reminder_sent(reminder_id) -> None:
    """Mark a reminder as sent."""
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE reminders SET sent = 1 WHERE id = ?",
            (int(reminder_id),),
        )
        conn.commit()


def complete_reminder(reminder_id, now=None) -> int | None:
    """Finish a delivered reminder: reschedule if recurring, else mark sent."""
    now_ts = int(time.time()) if now is None else int(now)
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT remind_at, recurrence FROM reminders WHERE id = ?",
            (int(reminder_id),),
        ).fetchone()
        if not row:
            return None
        step = _RECURRENCE_SECONDS.get(row["recurrence"])
        if step:
            nxt = int(row["remind_at"]) + step
            while nxt <= now_ts:
                nxt += step
            conn.execute(
                "UPDATE reminders SET remind_at = ?, sent = 0 WHERE id = ?",
                (nxt, int(reminder_id)),
            )
            conn.commit()
            return nxt
        conn.execute("UPDATE reminders SET sent = 1 WHERE id = ?", (int(reminder_id),))
        conn.commit()
        return None


def list_reminders(user_id) -> list[dict]:
    """Return unsent reminders for ``user_id``, ordered by ``remind_at ASC``."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, guild_id, channel_id, user_id, text, remind_at, recurrence, sent, created_at "
            "FROM reminders WHERE user_id = ? AND sent = 0 "
            "ORDER BY remind_at ASC, id ASC",
            (str(user_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_reminder(reminder_id, user_id) -> bool:
    """Delete a reminder only if both ``id`` and ``user_id`` match. Returns True if deleted."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "DELETE FROM reminders WHERE id = ? AND user_id = ?",
            (int(reminder_id), str(user_id)),
        )
        conn.commit()
        return cur.rowcount > 0


# --------------------------------------------------------------------------- #
# User preferences (memory opt-out)
# --------------------------------------------------------------------------- #

def set_optout(user_id, enabled: bool) -> None:
    """Set a user's memory opt-out flag. When opted out, fact extraction must skip them."""
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO prefs (user_id, optout, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET optout = excluded.optout, "
            "updated_at = excluded.updated_at",
            (str(user_id), 1 if enabled else 0, int(time.time())),
        )
        conn.commit()


def is_optout(user_id) -> bool:
    """True if the user has opted out of memory/fact extraction. Defaults to False."""
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT optout FROM prefs WHERE user_id = ?",
            (str(user_id),),
        ).fetchone()
    return bool(row["optout"]) if row else False


# --------------------------------------------------------------------------- #
# Retention (episodic log pruning)
# --------------------------------------------------------------------------- #

def prune_messages(max_age_days=None, keep_per_channel=None) -> int:
    """Delete old episodic ``messages`` rows. Returns rows deleted.

    Never touches facts, channel_summary, persona or prefs — only episodic turns.

    Safety rule: a row is only eligible when BOTH conditions below hold, so we
    never drop history a summary still depends on and never drop recent context:
      1. It is already folded into the channel summary
         (``id <= channel_summary.covered_upto``; channels without a summary keep
         everything), AND
      2. It falls outside the recent keep-window: it is not among the newest
         ``keep_per_channel`` rows of its channel AND older than ``max_age_days``.
    This preserves ``covered_upto`` bookkeeping: summarized ids below covered_upto
    are safe to drop; unsummarized rows (id > covered_upto) are always retained.

    Args default to ``config.RETENTION_DAYS`` / ``config.RETENTION_KEEP_PER_CHANNEL``.
    """
    if max_age_days is None:
        max_age_days = config.RETENTION_DAYS
    if keep_per_channel is None:
        keep_per_channel = config.RETENTION_KEEP_PER_CHANNEL
    cutoff_ts = int(time.time()) - int(max_age_days) * 24 * 3600
    with _lock:
        conn = _connect()
        cur = conn.execute(
            """
            DELETE FROM messages
            WHERE id IN (
                SELECT m.id FROM messages m
                JOIN channel_summary s ON s.channel_id = m.channel_id
                WHERE m.id <= s.covered_upto
                  AND m.ts < ?
                  AND m.id NOT IN (
                        SELECT id FROM messages m2
                        WHERE m2.channel_id = m.channel_id
                        ORDER BY m2.id DESC LIMIT ?
                  )
            )
            """,
            (cutoff_ts, int(keep_per_channel)),
        )
        conn.commit()
        deleted = cur.rowcount
    if deleted:
        logger.info("Pruned %s episodic message row(s)", deleted)
    return deleted


# --------------------------------------------------------------------------- #
# Persona
# --------------------------------------------------------------------------- #

def get_persona(guild_id) -> str | None:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT system_prompt FROM persona WHERE guild_id = ?",
            (_s(guild_id),),
        ).fetchone()
    return row["system_prompt"] if row else None


def set_persona(guild_id, system_prompt, updated_by=None) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO persona (guild_id, system_prompt, updated_by, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(guild_id) DO UPDATE SET system_prompt = excluded.system_prompt, "
            "updated_by = excluded.updated_by, updated_at = excluded.updated_at",
            (_s(guild_id), system_prompt, _s(updated_by), int(time.time())),
        )
        conn.commit()


def clear_persona(guild_id) -> bool:
    with _lock:
        conn = _connect()
        cur = conn.execute("DELETE FROM persona WHERE guild_id = ?", (_s(guild_id),))
        conn.commit()
        return cur.rowcount > 0


def get_persona_overlay(channel_id) -> str | None:
    if channel_id is None:
        return None
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT overlay FROM persona_overlays WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
    return row["overlay"] if row else None


def set_persona_overlay(channel_id, overlay: str, updated_by=None) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO persona_overlays (channel_id, overlay, updated_by, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET overlay = excluded.overlay, "
            "updated_by = excluded.updated_by, updated_at = excluded.updated_at",
            (str(channel_id), overlay, _s(updated_by), int(time.time())),
        )
        conn.commit()


def clear_persona_overlay(channel_id) -> bool:
    if channel_id is None:
        return False
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "DELETE FROM persona_overlays WHERE channel_id = ?",
            (str(channel_id),),
        )
        conn.commit()
        return cur.rowcount > 0


# --------------------------------------------------------------------------- #
# Catch-up & Chat History Search
# --------------------------------------------------------------------------- #

def messages_since(channel_id, *, limit=50, hours=None) -> list[dict]:
    limit = max(1, min(int(limit), 200))
    with _lock:
        conn = _connect()
        if hours is not None and hours > 0:
            cutoff = int(time.time() - float(hours) * 3600)
            rows = conn.execute(
                "SELECT id, author, role, content, ts FROM messages "
                "WHERE channel_id = ? AND ts >= ? ORDER BY id DESC LIMIT ?",
                (str(channel_id), cutoff, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, author, role, content, ts FROM messages "
                "WHERE channel_id = ? ORDER BY id DESC LIMIT ?",
                (str(channel_id), limit),
            ).fetchall()
    return list(reversed([dict(r) for r in rows]))


def search_messages(
    query: str | None = None,
    *,
    channel_id=None,
    guild_id=_UNSET,
    author: str | None = None,
    since_ts: int | None = None,
    limit: int = 15,
) -> list[dict]:
    limit = max(1, min(int(limit), 50))
    clauses = []
    params = []
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    if author:
        clauses.append("LOWER(author) LIKE LOWER(?)")
        params.append(f"%{author.strip()}%")
    if query:
        clauses.append("LOWER(content) LIKE LOWER(?)")
        params.append(f"%{query.strip()}%")
    if since_ts is not None:
        clauses.append("ts >= ?")
        params.append(int(since_ts))
    if not clauses:
        return []
    sql = (
        "SELECT id, channel_id, author, role, content, ts FROM messages "
        "WHERE " + " AND ".join(clauses) + " ORDER BY id DESC LIMIT ?"
    )
    params.append(limit)
    with _lock:
        conn = _connect()
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Timezone preferences
# --------------------------------------------------------------------------- #

def get_timezone(user_id, default: str = "Asia/Jakarta") -> str:
    if user_id is None:
        return default
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT timezone FROM prefs WHERE user_id = ?",
            (str(user_id),),
        ).fetchone()
    tz = row["timezone"] if row else None
    return tz or default


def set_timezone(user_id, tz_name: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO prefs (user_id, optout, timezone, updated_at) VALUES (?, 0, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET timezone = excluded.timezone, "
            "updated_at = excluded.updated_at",
            (str(user_id), tz_name.strip(), int(time.time())),
        )
        conn.commit()


# --------------------------------------------------------------------------- #
# Channel & Guild settings (auto-reply / mute / custom nicknames)
# --------------------------------------------------------------------------- #

_VALID_CHANNEL_MODES = frozenset({"normal", "active", "muted"})
VALID_CHANNEL_TRIGGERS = frozenset({"mention", "reply", "regex"})
DEFAULT_CHANNEL_TRIGGERS = VALID_CHANNEL_TRIGGERS


def get_channel_mode(channel_id) -> str:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT mode FROM channel_settings WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
    mode = row["mode"] if row else "normal"
    return mode if mode in _VALID_CHANNEL_MODES else "normal"


def set_channel_mode(channel_id, mode: str, updated_by=None) -> None:
    mode_clean = (mode or "").strip().lower()
    if mode_clean not in _VALID_CHANNEL_MODES:
        raise ValueError(f"Invalid channel mode: {mode!r}")
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO channel_settings (channel_id, mode, updated_by, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET mode = excluded.mode, "
            "updated_by = excluded.updated_by, updated_at = excluded.updated_at",
            (str(channel_id), mode_clean, _s(updated_by), int(time.time())),
        )
        conn.commit()


def get_channel_triggers(channel_id) -> set[str]:
    """Return enabled trigger kinds for ``channel_id`` (subset of ``{'mention', 'reply', 'regex'}``)."""
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT triggers FROM channel_settings WHERE channel_id = ?",
            (str(channel_id),),
        ).fetchone()
    if not row or not row["triggers"]:
        return set(DEFAULT_CHANNEL_TRIGGERS)
    try:
        items = json.loads(row["triggers"])
        if isinstance(items, list):
            valid = {str(t).strip().lower() for t in items} & VALID_CHANNEL_TRIGGERS
            if valid:
                return valid
    except (json.JSONDecodeError, TypeError):
        pass
    return set(DEFAULT_CHANNEL_TRIGGERS)


def set_channel_triggers(channel_id, triggers, updated_by=None) -> list[str]:
    """Persist enabled trigger kinds for ``channel_id`` (preserving ``mode``)."""
    cleaned = sorted({str(t).strip().lower() for t in triggers if str(t).strip()})
    invalid = [t for t in cleaned if t not in VALID_CHANNEL_TRIGGERS]
    if invalid:
        raise ValueError(f"Invalid trigger(s): {', '.join(invalid)}")
    if not cleaned:
        raise ValueError("At least one trigger must be enabled (mention, reply, or regex)")
    payload = json.dumps(cleaned)
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO channel_settings (channel_id, mode, triggers, updated_by, updated_at) "
            "VALUES (?, 'normal', ?, ?, ?) "
            "ON CONFLICT(channel_id) DO UPDATE SET triggers = excluded.triggers, "
            "updated_by = excluded.updated_by, updated_at = excluded.updated_at",
            (str(channel_id), payload, _s(updated_by), int(time.time())),
        )
        conn.commit()
    return cleaned


def clear_channel_triggers(channel_id) -> bool:
    """Reset ``channel_id`` triggers back to default (all enabled)."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "UPDATE channel_settings SET triggers = NULL, updated_at = ? "
            "WHERE channel_id = ? AND triggers IS NOT NULL",
            (int(time.time()), str(channel_id)),
        )
        conn.commit()
        return cur.rowcount > 0


def get_nicknames(guild_id) -> list[str] | None:
    if guild_id is None:
        return None
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT nicknames FROM guild_settings WHERE guild_id = ?",
            (str(guild_id),),
        ).fetchone()
    if not row or not row["nicknames"]:
        return None
    try:
        names = json.loads(row["nicknames"])
        if isinstance(names, list) and names:
            return [str(n) for n in names if str(n).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def set_nicknames(guild_id, names: list[str], updated_by=None) -> list[str]:
    cleaned = [n.strip().lower() for n in names if n and n.strip()]
    if not cleaned:
        raise ValueError("Nickname list cannot be empty")
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO guild_settings (guild_id, nicknames, updated_by, updated_at) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(guild_id) DO UPDATE SET nicknames = excluded.nicknames, "
            "updated_by = excluded.updated_by, updated_at = excluded.updated_at",
            (str(guild_id), json.dumps(cleaned, ensure_ascii=False), _s(updated_by), int(time.time())),
        )
        conn.commit()
    return cleaned


def clear_nicknames(guild_id) -> bool:
    with _lock:
        conn = _connect()
        cur = conn.execute("DELETE FROM guild_settings WHERE guild_id = ?", (str(guild_id),))
        conn.commit()
        return cur.rowcount > 0


# --------------------------------------------------------------------------- #
# Scheduled Briefings
# --------------------------------------------------------------------------- #

def add_briefing(
    channel_id,
    topic: str,
    hour: int,
    minute: int = 0,
    *,
    guild_id=None,
    timezone: str = "Asia/Jakarta",
    created_by=None,
) -> int:
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO briefings (guild_id, channel_id, topic, hour, minute, timezone, created_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (_s(guild_id), str(channel_id), topic.strip(), int(hour), int(minute), timezone, _s(created_by), int(time.time())),
        )
        conn.commit()
        return cur.lastrowid


def list_briefings(*, guild_id=_UNSET, channel_id=None) -> list[dict]:
    clauses = []
    params = []
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            f"SELECT id, guild_id, channel_id, topic, hour, minute, timezone, last_run_date, created_by, created_at "
            f"FROM briefings {where} ORDER BY hour ASC, minute ASC, id ASC",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def delete_briefing(briefing_id: int, *, guild_id=_UNSET) -> bool:
    with _lock:
        conn = _connect()
        if guild_id is _UNSET:
            cur = conn.execute("DELETE FROM briefings WHERE id = ?", (int(briefing_id),))
        else:
            cur = conn.execute(
                "DELETE FROM briefings WHERE id = ? AND guild_id IS ?",
                (int(briefing_id), _s(guild_id)),
            )
        conn.commit()
        return cur.rowcount > 0


def due_briefings(now_utc: datetime.datetime | None = None) -> list[dict]:
    now_u = now_utc or datetime.datetime.now(datetime.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=datetime.timezone.utc)
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, guild_id, channel_id, topic, hour, minute, timezone, last_run_date "
            "FROM briefings ORDER BY id ASC"
        ).fetchall()
    due = []
    for r in rows:
        d = dict(r)
        try:
            tz = ZoneInfo(d["timezone"] or "Asia/Jakarta")
        except Exception:  # noqa: BLE001
            tz = ZoneInfo("Asia/Jakarta")
        local_now = now_u.astimezone(tz)
        today_str = local_now.strftime("%Y-%m-%d")
        if d["last_run_date"] == today_str:
            continue
        if (local_now.hour, local_now.minute) >= (int(d["hour"]), int(d["minute"])):
            d["run_date"] = today_str
            due.append(d)
    return due


def mark_briefing_ran(briefing_id: int, date_str: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE briefings SET last_run_date = ? WHERE id = ?",
            (date_str, int(briefing_id)),
        )
        conn.commit()


# --------------------------------------------------------------------------- #
# Birthdays
# --------------------------------------------------------------------------- #

def set_birthday(guild_id, user_id, month: int, day: int, *, label=None, channel_id=None) -> None:
    gid = _s(guild_id) or ""
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO birthdays (guild_id, user_id, month, day, label, channel_id, last_wished_year) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL) "
            "ON CONFLICT(guild_id, user_id) DO UPDATE SET month = excluded.month, day = excluded.day, "
            "label = COALESCE(excluded.label, birthdays.label), "
            "channel_id = COALESCE(excluded.channel_id, birthdays.channel_id)",
            (gid, str(user_id), int(month), int(day), label, _s(channel_id)),
        )
        conn.commit()


def delete_birthday(guild_id, user_id) -> bool:
    gid = _s(guild_id) or ""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "DELETE FROM birthdays WHERE guild_id = ? AND user_id = ?",
            (gid, str(user_id)),
        )
        conn.commit()
        return cur.rowcount > 0


def list_birthdays(guild_id) -> list[dict]:
    gid = _s(guild_id) or ""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT guild_id, user_id, month, day, label, channel_id, last_wished_year "
            "FROM birthdays WHERE guild_id = ? ORDER BY month ASC, day ASC",
            (gid,),
        ).fetchall()
    return [dict(r) for r in rows]


def due_birthdays(month: int, day: int, year: int) -> list[dict]:
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT guild_id, user_id, month, day, label, channel_id, last_wished_year "
            "FROM birthdays WHERE month = ? AND day = ? AND (last_wished_year IS NULL OR last_wished_year < ?)",
            (int(month), int(day), int(year)),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_birthday_wished(guild_id, user_id, year: int) -> None:
    gid = _s(guild_id) or ""
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE birthdays SET last_wished_year = ? WHERE guild_id = ? AND user_id = ?",
            (int(year), gid, str(user_id)),
        )
        conn.commit()


# --------------------------------------------------------------------------- #
# Fact embeddings (optional hybrid semantic recall)
# --------------------------------------------------------------------------- #

def set_fact_embedding(fact_id: int, vector: list[float]) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "INSERT INTO fact_embeddings (fact_id, vector) VALUES (?, ?) "
            "ON CONFLICT(fact_id) DO UPDATE SET vector = excluded.vector",
            (int(fact_id), json.dumps(vector)),
        )
        conn.commit()


def facts_with_embeddings(*, guild_id=_UNSET, subject: str | None = None) -> list[dict]:
    clauses = ["f.superseded_by IS NULL"]
    params = []
    if guild_id is not _UNSET:
        clauses.append("f.guild_id IS ?")
        params.append(_s(guild_id))
    if subject is not None:
        clauses.append("f.subject = ?")
        params.append(subject)
    sql = (
        "SELECT f.id, f.guild_id, f.subject, f.predicate, f.object, f.confidence, e.vector "
        "FROM facts f JOIN fact_embeddings e ON e.fact_id = f.id "
        "WHERE " + " AND ".join(clauses)
    )
    with _lock:
        conn = _connect()
        rows = conn.execute(sql, params).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["vector"] = json.loads(d["vector"])
            out.append(d)
        except (json.JSONDecodeError, TypeError):
            continue
    return out


def facts_without_embeddings(limit: int = 50) -> list[dict]:
    """Return live facts that do not yet have a stored embedding vector."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT f.id, f.guild_id, f.subject, f.predicate, f.object "
            "FROM facts f LEFT JOIN fact_embeddings e ON e.fact_id = f.id "
            "WHERE f.superseded_by IS NULL AND e.fact_id IS NULL "
            "ORDER BY f.id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Image history (for revisiting earlier pictures via inspect_image tool)
# --------------------------------------------------------------------------- #

def store_image(
    channel_id,
    url: str,
    *,
    guild_id=None,
    message_id=None,
    user_id=None,
    author=None,
    filename=None,
    caption=None,
    description=None,
) -> int:
    """Record an image (Telegram file_id or URL) in SQLite so it can be revisited later."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO images (guild_id, channel_id, message_id, user_id, author, filename, url, caption, description, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _s(guild_id), str(channel_id), _s(message_id), _s(user_id),
                author, filename, url, caption, description, int(time.time()),
            ),
        )
        conn.commit()
        return cur.lastrowid


def update_image_description(image_id: int, description: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE images SET description = ? WHERE id = ?",
            (description, int(image_id)),
        )
        conn.commit()


def get_image(image_id: int, *, channel_id=None, guild_id=_UNSET) -> dict | None:
    """Fetch one image record by id, strictly scoped to channel/guild."""
    clauses = ["id = ?"]
    params = [int(image_id)]
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT id, guild_id, channel_id, message_id, user_id, author, filename, url, caption, description, ts "
            "FROM images WHERE " + " AND ".join(clauses),
            params,
        ).fetchone()
    return dict(row) if row else None


def recent_images(
    channel_id=None,
    *,
    guild_id=_UNSET,
    author: str | None = None,
    query: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Return recent recorded images (newest first), strictly scoped to channel/guild."""
    limit = max(1, min(int(limit), 50))
    clauses = []
    params = []
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    if author:
        clauses.append("LOWER(author) LIKE LOWER(?)")
        params.append(f"%{author.strip()}%")
    if query:
        q = f"%{query.strip()}%"
        clauses.append("(LOWER(COALESCE(caption, '')) LIKE LOWER(?) OR LOWER(COALESCE(filename, '')) LIKE LOWER(?) OR LOWER(COALESCE(description, '')) LIKE LOWER(?))")
        params.extend([q, q, q])
    if not clauses:
        return []
    sql = (
        "SELECT id, guild_id, channel_id, message_id, user_id, author, filename, url, caption, description, ts "
        "FROM images WHERE " + " AND ".join(clauses) + " ORDER BY id DESC LIMIT ?"
    )
    params.append(limit)
    with _lock:
        conn = _connect()
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Video history (for revisiting earlier videos via inspect_video tool)
# --------------------------------------------------------------------------- #

def store_video(
    channel_id,
    url: str,
    *,
    guild_id=None,
    message_id=None,
    user_id=None,
    author=None,
    filename=None,
    caption=None,
    duration=None,
    description=None,
) -> int:
    """Record a video attachment in SQLite so it can be inspected later."""
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO videos (guild_id, channel_id, message_id, user_id, author, filename, url, caption, duration, description, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                _s(guild_id), str(channel_id), _s(message_id), _s(user_id),
                author, filename, url, caption,
                float(duration) if duration is not None else None,
                description, int(time.time()),
            ),
        )
        conn.commit()
        return cur.lastrowid


def update_video_description(video_id: int, description: str) -> None:
    with _lock:
        conn = _connect()
        conn.execute(
            "UPDATE videos SET description = ? WHERE id = ?",
            (description, int(video_id)),
        )
        conn.commit()


def get_video(video_id: int, *, channel_id=None, guild_id=_UNSET) -> dict | None:
    """Fetch one video record by id, strictly scoped to channel/guild."""
    clauses = ["id = ?"]
    params = [int(video_id)]
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT id, guild_id, channel_id, message_id, user_id, author, filename, url, caption, duration, description, ts "
            "FROM videos WHERE " + " AND ".join(clauses),
            params,
        ).fetchone()
    return dict(row) if row else None


def recent_videos(
    channel_id=None,
    *,
    guild_id=_UNSET,
    author: str | None = None,
    query: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Return recent recorded videos (newest first), strictly scoped to channel/guild."""
    limit = max(1, min(int(limit), 50))
    clauses = []
    params = []
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    if author:
        clauses.append("LOWER(author) LIKE LOWER(?)")
        params.append(f"%{author.strip()}%")
    if query:
        q = f"%{query.strip()}%"
        clauses.append("(LOWER(COALESCE(caption, '')) LIKE LOWER(?) OR LOWER(COALESCE(filename, '')) LIKE LOWER(?) OR LOWER(COALESCE(description, '')) LIKE LOWER(?))")
        params.extend([q, q, q])
    if not clauses:
        return []
    sql = (
        "SELECT id, guild_id, channel_id, message_id, user_id, author, filename, url, caption, duration, description, ts "
        "FROM videos WHERE " + " AND ".join(clauses) + " ORDER BY id DESC LIMIT ?"
    )
    params.append(limit)
    with _lock:
        conn = _connect()
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------- #
# Stats & Memory Export
# --------------------------------------------------------------------------- #

def get_stats() -> dict:
    with _lock:
        conn = _connect()
        messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        facts_live = conn.execute("SELECT COUNT(*) FROM facts WHERE superseded_by IS NULL").fetchone()[0]
        summaries = conn.execute("SELECT COUNT(*) FROM channel_summary").fetchone()[0]
        reminders_active = conn.execute("SELECT COUNT(*) FROM reminders WHERE sent = 0").fetchone()[0]
        briefings = conn.execute("SELECT COUNT(*) FROM briefings").fetchone()[0]
        birthdays = conn.execute("SELECT COUNT(*) FROM birthdays").fetchone()[0]
    try:
        db_bytes = os.path.getsize(DB_PATH) if DB_PATH and os.path.exists(DB_PATH) else 0
    except OSError:
        db_bytes = 0
    return {
        "messages": messages,
        "facts_live": facts_live,
        "summaries": summaries,
        "reminders_active": reminders_active,
        "briefings": briefings,
        "birthdays": birthdays,
        "db_bytes": db_bytes,
    }


def export_user_memory(user_id) -> dict:
    uid = str(user_id)
    return {
        "user_id": uid,
        "exported_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "optout": is_optout(uid),
        "timezone": get_timezone(uid),
        "facts": facts_for(f"user:{uid}", limit=500),
        "reminders": list_reminders(uid),
    }


# --------------------------------------------------------------------------- #
# Scheduled agentic tasks
# --------------------------------------------------------------------------- #

def add_scheduled_task(
    user_id,
    channel_id,
    title: str,
    instruction: str,
    schedule_spec: str,
    next_run_at: int,
    *,
    guild_id=None,
    tz: str = "Asia/Jakarta",
    max_runs: int | None = None,
) -> int:
    now = int(time.time())
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO scheduled_tasks "
            "(user_id, guild_id, channel_id, title, instruction, schedule_spec, tz, "
            "next_run_at, max_runs, enabled, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
            (
                str(user_id), _s(guild_id), str(channel_id), title.strip(), instruction.strip(),
                schedule_spec, tz, int(next_run_at),
                int(max_runs) if max_runs is not None else None, now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def count_active_scheduled_tasks(user_id) -> int:
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT COUNT(*) FROM scheduled_tasks WHERE user_id = ? AND enabled = 1",
            (str(user_id),),
        ).fetchone()
    return int(row[0]) if row else 0


def list_scheduled_tasks(
    user_id=None,
    *,
    include_disabled: bool = True,
    channel_id=None,
    guild_id=_UNSET,
) -> list[dict]:
    clauses = []
    params = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(str(user_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    if guild_id is not _UNSET:
        clauses.append("guild_id IS ?")
        params.append(_s(guild_id))
    if not include_disabled:
        clauses.append("enabled = 1")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            f"SELECT * FROM scheduled_tasks{where} ORDER BY enabled DESC, next_run_at ASC, id ASC",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


def get_scheduled_task(task_id: int, user_id=None, *, channel_id=None) -> dict | None:
    clauses = ["id = ?"]
    params: list = [int(task_id)]
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(str(user_id))
    if channel_id is not None:
        clauses.append("channel_id = ?")
        params.append(str(channel_id))
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT * FROM scheduled_tasks WHERE " + " AND ".join(clauses),
            params,
        ).fetchone()
    return dict(row) if row else None


def due_scheduled_tasks(now: int | None = None) -> list[dict]:
    ts = int(time.time()) if now is None else int(now)
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT * FROM scheduled_tasks "
            "WHERE enabled = 1 AND next_run_at IS NOT NULL AND next_run_at <= ? "
            "ORDER BY next_run_at ASC",
            (ts,),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_scheduled_task_ran(
    task_id: int,
    *,
    next_run_at: int | None = None,
    status: str = "ok",
    now: int | None = None,
) -> None:
    ts = int(time.time()) if now is None else int(now)
    with _lock:
        conn = _connect()
        row = conn.execute(
            "SELECT run_count, max_runs FROM scheduled_tasks WHERE id = ?",
            (int(task_id),),
        ).fetchone()
        if not row:
            return
        new_count = int(row["run_count"]) + 1
        max_runs = row["max_runs"]
        still_enabled = 1
        if next_run_at is None or (max_runs is not None and new_count >= int(max_runs)):
            still_enabled = 0
            next_run_at = None
        conn.execute(
            "UPDATE scheduled_tasks "
            "SET run_count = ?, last_run_at = ?, last_status = ?, next_run_at = ?, enabled = ? "
            "WHERE id = ?",
            (new_count, ts, str(status)[:200], next_run_at, still_enabled, int(task_id)),
        )
        conn.commit()


def set_scheduled_task_enabled(
    task_id: int, user_id, enabled: bool, *, next_run_at: int | None = None
) -> bool:
    with _lock:
        conn = _connect()
        if user_id is None:
            if enabled and next_run_at is not None:
                cur = conn.execute(
                    "UPDATE scheduled_tasks SET enabled = 1, next_run_at = ? WHERE id = ?",
                    (int(next_run_at), int(task_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE scheduled_tasks SET enabled = ? WHERE id = ?",
                    (1 if enabled else 0, int(task_id)),
                )
        elif enabled and next_run_at is not None:
            cur = conn.execute(
                "UPDATE scheduled_tasks SET enabled = 1, next_run_at = ? WHERE id = ? AND user_id = ?",
                (int(next_run_at), int(task_id), str(user_id)),
            )
        else:
            cur = conn.execute(
                "UPDATE scheduled_tasks SET enabled = ? WHERE id = ? AND user_id = ?",
                (1 if enabled else 0, int(task_id), str(user_id)),
            )
        conn.commit()
        return cur.rowcount > 0


def delete_scheduled_task(task_id: int, user_id) -> bool:
    with _lock:
        conn = _connect()
        if user_id is None:
            cur = conn.execute("DELETE FROM scheduled_tasks WHERE id = ?", (int(task_id),))
        else:
            cur = conn.execute(
                "DELETE FROM scheduled_tasks WHERE id = ? AND user_id = ?",
                (int(task_id), str(user_id)),
            )
        if cur.rowcount > 0:
            conn.execute("DELETE FROM scheduled_task_runs WHERE task_id = ?", (int(task_id),))
        conn.commit()
        return cur.rowcount > 0


def record_scheduled_task_run(
    task_id: int,
    output: str,
    *,
    status: str = "ok",
    keep: int = 5,
    now: int | None = None,
) -> int:
    """Persist one scheduled task run output and retain only the latest ``keep`` runs."""
    ts = int(time.time()) if now is None else int(now)
    body = (output or "").strip()[:4000]
    with _lock:
        conn = _connect()
        cur = conn.execute(
            "INSERT INTO scheduled_task_runs (task_id, ran_at, status, output) VALUES (?, ?, ?, ?)",
            (int(task_id), ts, str(status)[:100], body),
        )
        conn.execute(
            "DELETE FROM scheduled_task_runs WHERE task_id = ? AND id NOT IN ("
            "SELECT id FROM scheduled_task_runs WHERE task_id = ? ORDER BY ran_at DESC, id DESC LIMIT ?)",
            (int(task_id), int(task_id), max(1, int(keep))),
        )
        conn.commit()
        return int(cur.lastrowid)


def recent_scheduled_task_runs(task_id: int, limit: int = 3) -> list[dict]:
    """Return the latest ``limit`` runs for ``task_id`` in chronological (oldest-first) order."""
    with _lock:
        conn = _connect()
        rows = conn.execute(
            "SELECT id, task_id, ran_at, status, output FROM scheduled_task_runs "
            "WHERE task_id = ? ORDER BY ran_at DESC, id DESC LIMIT ?",
            (int(task_id), max(1, int(limit))),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _s(value):
    return None if value is None else str(value)


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR query of its word tokens.

    Raw user text can contain FTS operators (``"``, ``*``, ``:``) that break the
    parser, so we keep only alphanumeric tokens and OR them together.
    """
    tokens = [t for t in "".join(c if c.isalnum() else " " for c in text).split() if len(t) > 2]
    return " OR ".join(tokens[:12])


def clear_channel(channel_id) -> None:
    """Forget a channel's episodic log and summary (facts are kept)."""
    with _lock:
        conn = _connect()
        conn.execute("DELETE FROM messages WHERE channel_id = ?", (str(channel_id),))
        conn.execute("DELETE FROM channel_summary WHERE channel_id = ?", (str(channel_id),))
        conn.commit()


def history_text(channel_id, limit=None) -> str:
    """Recent turns as one 'author: text' transcript, for the prompt-based skills."""
    turns = recent_messages(channel_id, limit or config.RECENT_BUFFER)
    return "".join(
        f"{(t['author'] or 'user') if t['role'] == 'user' else config.BOT_NAME}: {t['content']}\n"
        for t in turns
    )
