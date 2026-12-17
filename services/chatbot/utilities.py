"""Pure utility helpers: safe math evaluator, unit converter, world clock, time & birthday parsing."""

import ast
from datetime import datetime, timezone
import math
import operator
import re
from zoneinfo import ZoneInfo

try:
    import dateparser
except ImportError:  # pragma: no cover
    dateparser = None


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "pow": pow,
    "factorial": math.factorial,
}

_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _MATH_CONSTS:
            return _MATH_CONSTS[key]
        raise ValueError(f"Simbol tidak dikenal: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Pangkat terlalu besar.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id.lower()
        if fn_name not in _MATH_FUNCS:
            raise ValueError(f"Fungsi tidak dikenal: {node.func.id}")
        args = [_eval_node(a) for a in node.args]
        if fn_name == "factorial" and (len(args) != 1 or args[0] > 100 or args[0] < 0):
            raise ValueError("Factorial hanya mendukung 0..100.")
        return _MATH_FUNCS[fn_name](*args)
    raise ValueError("Ekspresi matematika tidak didukung.")


def calculate(expression: str) -> str:
    """Safely evaluate a math expression and return a formatted result string."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 200:
        return "Ekspresi matematika tidak valid."
    expr_clean = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr_clean, mode="eval")
        val = _eval_node(tree)
    except ZeroDivisionError:
        return "Error: pembagian dengan nol."
    except Exception as exc:  # noqa: BLE001
        return f"Gagal menghitung: {exc}"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "Hasil tidak terhingga / tidak valid."
        if val.is_integer():
            return f"{expr} = {int(val)}"
        return f"{expr} = {val:.6g}"
    return f"{expr} = {val}"


_UNIT_GROUPS: list[dict[str, float]] = [
    {
        "mm": 0.001, "cm": 0.01, "m": 1.0, "meter": 1.0, "km": 1000.0,
        "in": 0.0254, "inch": 0.0254, "ft": 0.3048, "feet": 0.3048,
        "yd": 0.9144, "mi": 1609.344, "mile": 1609.344,
    },
    {
        "mg": 0.001, "g": 1.0, "gram": 1.0, "kg": 1000.0, "ton": 1_000_000.0,
        "oz": 28.349523125, "lb": 453.59237, "lbs": 453.59237,
    },
    {
        "ml": 0.001, "l": 1.0, "liter": 1.0, "cup": 0.236588,
        "pt": 0.473176, "gal": 3.785411784,
    },
    {
        "b": 1.0, "byte": 1.0, "kb": 1024.0, "mb": 1024.0 ** 2,
        "gb": 1024.0 ** 3, "tb": 1024.0 ** 4,
    },
    {
        "ms": 0.001, "s": 1.0, "sec": 1.0, "detik": 1.0,
        "min": 60.0, "menit": 60.0, "h": 3600.0, "hr": 3600.0, "jam": 3600.0,
        "d": 86400.0, "day": 86400.0, "hari": 86400.0, "week": 604800.0, "minggu": 604800.0,
    },
    {
        "m/s": 1.0, "km/h": 1000.0 / 3600.0, "kmh": 1000.0 / 3600.0,
        "mph": 1609.344 / 3600.0, "knot": 0.514444,
    },
]

_TEMP_ALIASES = {
    "c": "c", "celsius": "c", "celcius": "c", "°c": "c",
    "f": "f", "fahrenheit": "f", "°f": "f",
    "k": "k", "kelvin": "k",
}


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert ``value`` from ``from_unit`` to ``to_unit``."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "Nilai harus berupa angka."
    fu = (from_unit or "").strip().lower()
    tu = (to_unit or "").strip().lower()
    if not fu or not tu:
        return "Satuan asal dan tujuan harus diisi."

    if fu in _TEMP_ALIASES and tu in _TEMP_ALIASES:
        f_t, t_t = _TEMP_ALIASES[fu], _TEMP_ALIASES[tu]
        if f_t == "c":
            c_val = val
        elif f_t == "f":
            c_val = (val - 32.0) * 5.0 / 9.0
        else:
            c_val = val - 273.15
        if t_t == "c":
            out = c_val
        elif t_t == "f":
            out = c_val * 9.0 / 5.0 + 32.0
        else:
            out = c_val + 273.15
        return f"{val:g} {fu.upper()} = {out:.4g} {tu.upper()}"

    for group in _UNIT_GROUPS:
        if fu in group and tu in group:
            out = val * group[fu] / group[tu]
            return f"{val:g} {fu} = {out:.6g} {tu}"

    return f"Tidak bisa mengonversi dari '{from_unit}' ke '{to_unit}'."


_TZ_ALIASES = {
    "wib": "Asia/Jakarta",
    "jakarta": "Asia/Jakarta",
    "bandung": "Asia/Jakarta",
    "surabaya": "Asia/Jakarta",
    "wita": "Asia/Makassar",
    "bali": "Asia/Makassar",
    "makassar": "Asia/Makassar",
    "wit": "Asia/Jayapura",
    "jayapura": "Asia/Jayapura",
    "singapore": "Asia/Singapore",
    "sg": "Asia/Singapore",
    "tokyo": "Asia/Tokyo",
    "jst": "Asia/Tokyo",
    "japan": "Asia/Tokyo",
    "seoul": "Asia/Seoul",
    "kst": "Asia/Seoul",
    "london": "Europe/London",
    "uk": "Europe/London",
    "gmt": "UTC",
    "utc": "UTC",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "new york": "America/New_York",
    "ny": "America/New_York",
    "est": "America/New_York",
    "los angeles": "America/Los_Angeles",
    "la": "America/Los_Angeles",
    "pst": "America/Los_Angeles",
    "sydney": "Australia/Sydney",
}


def resolve_timezone(name: str) -> str | None:
    raw = (name or "").strip()
    if not raw:
        return None
    canonical = _TZ_ALIASES.get(raw.lower(), raw)
    try:
        ZoneInfo(canonical)
        return canonical
    except Exception:  # noqa: BLE001
        return None


def world_clock(tz_or_city: str = "Asia/Jakarta", *, now_utc: datetime | None = None) -> str:
    tz_name = resolve_timezone(tz_or_city)
    if not tz_name:
        return f"Zona waktu '{tz_or_city}' tidak dikenal. Contoh: Asia/Jakarta, WIB, Tokyo, London, UTC."
    now_u = now_utc or datetime.now(timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=timezone.utc)
    local = now_u.astimezone(ZoneInfo(tz_name))
    return f"Waktu di {tz_name}: {local.strftime('%A, %d %b %Y %H:%M %Z')}"


_ID_TIME_REPLACEMENTS = [
    (r"\bbesok\b", "tomorrow"),
    (r"\blusa\b", "in 2 days"),
    (r"\bhari ini\b", "today"),
    (r"\bmalam ini\b", "tonight"),
    (r"\bjam\b", ""),
    (r"\bpukul\b", ""),
    (r"\bpagi\b", "am"),
    (r"\bsore\b", "pm"),
    (r"\bmalam\b", "pm"),
    (r"\bmenit lagi\b", "minutes from now"),
    (r"\bjam lagi\b", "hours from now"),
    (r"\bhari lagi\b", "days from now"),
]


def parse_reminder_time(when_text: str, *, tz_name: str = "Asia/Jakarta", now_utc: datetime | None = None) -> int | None:
    raw = (when_text or "").strip()
    if not raw:
        return None
    tz_canon = resolve_timezone(tz_name) or "Asia/Jakarta"
    tz = ZoneInfo(tz_canon)
    base_utc = now_utc or datetime.now(timezone.utc)
    if base_utc.tzinfo is None:
        base_utc = base_utc.replace(tzinfo=timezone.utc)
    base_local = base_utc.astimezone(tz)

    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        ts = int(dt.timestamp())
        if ts > int(base_utc.timestamp()):
            return ts
    except ValueError:
        pass

    if dateparser is not None:
        settings = {
            "TIMEZONE": tz_canon,
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": base_local.replace(tzinfo=None),
        }
        candidates = [raw]
        norm = raw.lower()
        for pat, repl in _ID_TIME_REPLACEMENTS:
            norm = re.sub(pat, repl, norm)
        norm = " ".join(norm.split())
        if norm != raw.lower():
            candidates.append(norm)

        for cand in candidates:
            dt = dateparser.parse(cand, settings=settings)
            if dt is not None:
                ts = int(dt.timestamp())
                if ts > int(base_utc.timestamp()):
                    return ts
    return None


def parse_birthday_ddmm(text: str) -> tuple[int, int] | None:
    raw = (text or "").strip()
    m = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})", raw)
    if not m:
        return None
    day, month = int(m.group(1)), int(m.group(2))
    try:
        datetime(2024, month, day)
    except ValueError:
        return None
    return (month, day)


def parse_hhmm(text: str) -> tuple[int, int] | None:
    raw = (text or "").strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", raw)
    if not m:
        return None
    hour, minute = int(m.group(1)), int(m.group(2))
    if 0 <= hour <= 23 and 0 <= minute <= 59:
        return (hour, minute)
    return None
