"""Agentic task scheduler: cron/interval/one-shot schedule parser & autonomous task runner."""

from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo

from memory import store
from services.chatbot import brain, utilities

MIN_INTERVAL_SECONDS = 900  # 15 minutes floor for recurring tasks
MAX_TASKS_PER_USER = 10
RECENT_RUNS_CONTEXT = 3
_PER_RUN_CONTEXT_CHARS = 1200

_DAY_MAP = {
    "sun": 0, "sunday": 0, "minggu": 0, "ahad": 0,
    "mon": 1, "monday": 1, "senin": 1,
    "tue": 2, "tuesday": 2, "selasa": 2,
    "wed": 3, "wednesday": 3, "rabu": 3,
    "thu": 4, "thursday": 4, "kamis": 4,
    "fri": 5, "friday": 5, "jumat": 5, "jum'at": 5,
    "sat": 6, "saturday": 6, "sabtu": 6,
}

_INTERVAL_RE = re.compile(
    r"^(?:every|tiap|setiap)\s+(\d+)\s*(m|min|mins|minute|minutes|menit|h|hr|hrs|hour|hours|jam|d|day|days|hari)$",
    re.IGNORECASE,
)
_DAILY_RE = re.compile(r"^(?:daily|harian|tiap\s+hari|setiap\s+hari)\s+(\d{1,2})(?::(\d{2}))?$", re.IGNORECASE)
_WEEKDAYS_RE = re.compile(r"^(?:weekdays|hari\s+kerja)\s+(\d{1,2})(?::(\d{2}))?$", re.IGNORECASE)
_WEEKENDS_RE = re.compile(r"^(?:weekends|akhir\s+pekan)\s+(\d{1,2})(?::(\d{2}))?$", re.IGNORECASE)
_WEEKLY_RE = re.compile(
    r"^(?:weekly|mingguan|tiap|setiap)\s+([a-z']+)\s+(\d{1,2})(?::(\d{2}))?$",
    re.IGNORECASE,
)
_MONTHLY_RE = re.compile(r"^(?:monthly|bulanan)\s+(\d{1,2})\s+(\d{1,2})(?::(\d{2}))?$", re.IGNORECASE)


def _parse_cron_field(field: str, lo: int, hi: int, *, is_dow: bool = False) -> set[int]:
    """Parse one 5-field cron component (*, */n, a-b, a-b/n, comma lists)."""
    out: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Field cron kosong: '{field}'")
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            if not step_s.isdigit() or int(step_s) <= 0:
                raise ValueError(f"Step cron tidak valid: '{part}'")
            step = int(step_s)
        else:
            base = part

        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            if not (a_s.isdigit() and b_s.isdigit()):
                raise ValueError(f"Rentang cron tidak valid: '{part}'")
            start, end = int(a_s), int(b_s)
        elif base.isdigit():
            start = end = int(base)
        else:
            raise ValueError(f"Nilai cron tidak valid: '{part}'")

        if start < lo or end > hi or start > end:
            raise ValueError(f"Nilai cron di luar batas ({lo}-{hi}): '{part}'")
        for val in range(start, end + 1, step):
            out.add(0 if (is_dow and val == 7) else val)
    if not out:
        raise ValueError(f"Field cron tidak valid: '{field}'")
    return out


def _parse_cron(expr: str) -> tuple[set[int], set[int], set[int], set[int], set[int]]:
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError("Ekspresi cron harus 5 field: 'menit jam tanggal bulan hari'.")
    mins = _parse_cron_field(parts[0], 0, 59)
    hours = _parse_cron_field(parts[1], 0, 23)
    doms = _parse_cron_field(parts[2], 1, 31)
    months = _parse_cron_field(parts[3], 1, 12)
    dows = _parse_cron_field(parts[4], 0, 7, is_dow=True)

    if len(mins) > 1:
        sorted_m = sorted(mins)
        gaps = [b - a for a, b in zip(sorted_m, sorted_m[1:])]
        gaps.append(60 - sorted_m[-1] + sorted_m[0])
        if min(gaps) < 15:
            raise ValueError("Interval cron minimal 15 menit (mis. '*/15 * * * *').")
    return mins, hours, doms, months, dows


def _next_cron_ts(expr: str, tz_name: str, after_ts: int) -> int:
    mins, hours, doms, months, dows = _parse_cron(expr)
    canon_tz = utilities.resolve_timezone(tz_name) or "Asia/Jakarta"
    tz = ZoneInfo(canon_tz)
    dt = datetime.fromtimestamp(after_ts, tz).replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = dt + timedelta(days=366 * 4)

    while dt < limit:
        if dt.month not in months:
            if dt.month == 12:
                dt = dt.replace(year=dt.year + 1, month=1, day=1, hour=0, minute=0)
            else:
                dt = dt.replace(month=dt.month + 1, day=1, hour=0, minute=0)
            continue
        cron_dow = (dt.weekday() + 1) % 7
        if dt.day not in doms or cron_dow not in dows:
            dt = (dt + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if dt.hour not in hours:
            dt = (dt + timedelta(hours=1)).replace(minute=0)
            continue
        if dt.minute not in mins:
            dt = dt + timedelta(minutes=1)
            continue
        return int(dt.astimezone(timezone.utc).timestamp())

    raise ValueError(f"Tidak menemukan jadwal berikutnya untuk cron '{expr}'.")


def _validate_hm(h_s: str, m_s: str | None) -> tuple[int, int]:
    h, m = int(h_s), int(m_s or "0")
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Jam tidak valid: {h:02d}:{m:02d}")
    return h, m


def parse_schedule(spec: str, tz_name: str = "Asia/Jakarta", *, now_ts: int | None = None) -> tuple[str, int]:
    """Parse a human, interval, cron, or one-shot schedule into ``(canonical_spec, next_run_ts)``."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Jadwal tidak boleh kosong.")
    now = int(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())
    canon_tz = utilities.resolve_timezone(tz_name) or "Asia/Jakarta"

    m = _INTERVAL_RE.match(raw)
    if m:
        amount = int(m.group(1))
        unit = m.group(2).lower()
        mult = 60 if unit.startswith("m") else (3600 if unit.startswith(("h", "j")) else 86400)
        secs = amount * mult
        if secs < MIN_INTERVAL_SECONDS:
            raise ValueError("Interval berulang minimal 15 menit (mis. 'every 15m' atau 'every 1h').")
        return f"every:{secs}", now + secs

    m = _DAILY_RE.match(raw)
    if m:
        h, mi = _validate_hm(m.group(1), m.group(2))
        cron_expr = f"{mi} {h} * * *"
        return f"cron:{cron_expr}", _next_cron_ts(cron_expr, canon_tz, now)

    m = _WEEKDAYS_RE.match(raw)
    if m:
        h, mi = _validate_hm(m.group(1), m.group(2))
        cron_expr = f"{mi} {h} * * 1-5"
        return f"cron:{cron_expr}", _next_cron_ts(cron_expr, canon_tz, now)

    m = _WEEKENDS_RE.match(raw)
    if m:
        h, mi = _validate_hm(m.group(1), m.group(2))
        cron_expr = f"{mi} {h} * * 0,6"
        return f"cron:{cron_expr}", _next_cron_ts(cron_expr, canon_tz, now)

    m = _WEEKLY_RE.match(raw)
    if m and m.group(1).lower() in _DAY_MAP:
        dow = _DAY_MAP[m.group(1).lower()]
        h, mi = _validate_hm(m.group(2), m.group(3))
        cron_expr = f"{mi} {h} * * {dow}"
        return f"cron:{cron_expr}", _next_cron_ts(cron_expr, canon_tz, now)

    m = _MONTHLY_RE.match(raw)
    if m:
        dom = int(m.group(1))
        if not (1 <= dom <= 31):
            raise ValueError("Tanggal bulanan harus 1-31.")
        h, mi = _validate_hm(m.group(2), m.group(3))
        cron_expr = f"{mi} {h} {dom} * *"
        return f"cron:{cron_expr}", _next_cron_ts(cron_expr, canon_tz, now)

    if len(raw.split()) == 5 and any(ch in raw for ch in ("*", "/", ",")) or (
        len(raw.split()) == 5 and all(re.fullmatch(r"[\d*/,-]+", p) for p in raw.split())
    ):
        expr = " ".join(raw.split())
        return f"cron:{expr}", _next_cron_ts(expr, canon_tz, now)

    if hasattr(utilities, "parse_natural_time"):
        ts = utilities.parse_natural_time(raw, tz_name=canon_tz)
        if ts and ts > now:
            return "once", int(ts)

    rel = re.match(
        r"^(?:in\s+)?(\d+)\s*(m|min|minute|minutes|menit|h|hr|hour|hours|jam|d|day|days|hari)(?:\s+lagi)?$",
        raw,
        re.IGNORECASE,
    )
    if rel:
        amt = int(rel.group(1))
        unit = rel.group(2).lower()
        mult = 60 if unit.startswith("m") else (3600 if unit.startswith(("h", "j")) else 86400)
        return "once", now + amt * mult

    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=ZoneInfo(canon_tz))
        ts = int(dt.astimezone(timezone.utc).timestamp())
        if ts > now:
            return "once", ts
    except ValueError:
        pass

    raise ValueError(
        f"Format jadwal '{raw}' tidak dikenali. Contoh: 'daily 08:00', 'weekdays 09:00', "
        "'weekly mon 10:00', 'every 6h', '0 8 * * 1-5', atau 'in 2 hours'."
    )


def compute_next_run(canonical_spec: str, tz_name: str = "Asia/Jakarta", *, after_ts: int | None = None) -> int | None:
    """Compute the next unix timestamp for a canonical schedule, or None if one-shot."""
    now = int(after_ts if after_ts is not None else datetime.now(timezone.utc).timestamp())
    if not canonical_spec or canonical_spec == "once":
        return None
    if canonical_spec.startswith("every:"):
        secs = max(MIN_INTERVAL_SECONDS, int(canonical_spec.split(":", 1)[1]))
        return now + secs
    if canonical_spec.startswith("cron:"):
        expr = canonical_spec.split(":", 1)[1]
        return _next_cron_ts(expr, tz_name, now)
    return None


def describe_schedule(canonical_spec: str) -> str:
    if not canonical_spec or canonical_spec == "once":
        return "sekali jalan"
    if canonical_spec.startswith("every:"):
        secs = int(canonical_spec.split(":", 1)[1])
        if secs % 86400 == 0:
            return f"tiap {secs // 86400} hari"
        if secs % 3600 == 0:
            return f"tiap {secs // 3600} jam"
        return f"tiap {secs // 60} menit"
    if canonical_spec.startswith("cron:"):
        return f"cron `{canonical_spec.split(':', 1)[1]}`"
    return canonical_spec


def run_scheduled_task(task: dict, *, generate_fn, record_run: bool = True) -> tuple[str | None, list[dict]]:
    """Execute one scheduled agentic task through the bot's full tool loop,
    injecting the last few run results as continuity memory and recording the new result.
    """
    tz_name = utilities.resolve_timezone(task.get("tz") or "Asia/Jakarta") or "Asia/Jakarta"
    tz_obj = ZoneInfo(tz_name)
    now_str = datetime.now(timezone.utc).astimezone(tz_obj).strftime("%Y-%m-%d %H:%M %Z")

    guild_id = task.get("guild_id")
    user_id = task.get("user_id")
    channel_id = task.get("channel_id")

    sys_parts = [brain.resolve_persona(guild_id if guild_id is not None else channel_id)]
    mem_block = brain._recall_block(user_id, task.get("instruction", ""), guild_id=guild_id)
    if mem_block:
        sys_parts.append(f"### Yang kamu ingat\n{mem_block}")

    prev_runs = store.recent_scheduled_task_runs(task["id"], limit=RECENT_RUNS_CONTEXT)
    if prev_runs:
        run_lines = []
        for r in prev_runs:
            ts_str = datetime.fromtimestamp(int(r["ran_at"]), tz_obj).strftime("%Y-%m-%d %H:%M")
            body = (r.get("output") or "").strip()
            if len(body) > _PER_RUN_CONTEXT_CHARS:
                body = body[:_PER_RUN_CONTEXT_CHARS] + "…"
            run_lines.append(f"[{ts_str}] ({r.get('status', 'ok')})\n{body}")
        sys_parts.append(
            "### Riwayat hasil eksekusi tugas sebelumnya\n"
            "Gunakan riwayat ini untuk menghindari pengulangan info yang sudah dilaporkan "
            "dan menyoroti perubahan/update terbaru sejak eksekusi terakhir:\n\n"
            + "\n\n---\n\n".join(run_lines)
        )

    sys_parts.append(
        "### Mode Tugas Terjadwal Otomatis\n"
        f"Waktu saat ini: {now_str} ({tz_name}).\n"
        "Kamu baru saja terbangun untuk menjalankan tugas terjadwal milik pengguna secara mandiri. "
        "Gunakan tool yang relevan (web_search, deep_research, fetch_url, analyze_youtube, "
        "run_python_sandbox, export_file, generate_image, dll.) sesuai instruksi, lalu berikan "
        "hasil yang ringkas, jelas, dan langsung siap dibaca di chat."
    )

    messages = [
        {"role": "system", "content": "\n\n".join(sys_parts)},
        {
            "role": "user",
            "content": f"[Tugas Terjadwal #{task['id']}: {task['title']}]\n{task['instruction']}",
        },
    ]

    pending_actions: list[dict] = []
    reply = generate_fn(
        messages,
        guild_id=guild_id,
        caller_user_id=user_id,
        channel_id=channel_id,
        author=f"scheduler:{user_id}",
        pending_actions=pending_actions,
        allow_schedule=False,
    )
    if record_run and reply and reply.strip():
        store.record_scheduled_task_run(task["id"], reply, status="ok")
    return reply, pending_actions
