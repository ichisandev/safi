"""LLM tool calling: tool schemas, dispatch, and the bounded tool-use loop."""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from utils import config, metrics
from utils.logger import logger
from memory import store
from services.embed_component import generate_image
from . import brain, content_fetcher, gemini, power_tools, scheduler, urlreader, utilities, video, websearch


def format_time(ts, tz_name: str = "Asia/Jakarta") -> str:
    """Render a unix timestamp in the requested timezone (default WIB)."""
    canon = utilities.resolve_timezone(tz_name) or "Asia/Jakarta"
    tz = ZoneInfo(canon)
    dt = datetime.fromtimestamp(int(ts), tz)
    suffix = "WIB" if canon == "Asia/Jakarta" else dt.strftime("%Z")
    return f"{dt.strftime('%d %b %H:%M')} {suffix}"


#: Max tool rounds before forcing a plain reply — caps fetches per turn.
_MAX_TOOL_ROUNDS = 4

_FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": (
            "Ambil isi sebuah link (artikel, halaman web, atau transkrip video "
            "YouTube) jika kamu perlu membacanya untuk menjawab. Link bisa dari "
            "pesan terbaru atau pesan sebelumnya dalam percakapan."
        ),
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "URL http(s) lengkap"}},
            "required": ["url"],
        },
    },
}


_RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_memory",
        "description": (
            "Cari ingatan/fakta yang tersimpan di grup ini tentang seseorang "
            "atau topik tertentu. Panggil tool ini saat pengguna bertanya apa yang "
            "kamu ingat tentang orang lain, atau saat kamu perlu mengecek fakta "
            "tentang seseorang/topik di grup ini."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "person": {
                    "type": "string",
                    "description": "Nama, username, atau @username orang yang ingin diingat (opsional).",
                },
                "query": {
                    "type": "string",
                    "description": "Kata kunci atau topik yang ingin dicari di memori grup ini (opsional).",
                },
            },
        },
    },
}

_MAX_REMINDER_MINUTES = 525600  # 1 year

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_FEEDBACK_PATH = _REPO_ROOT / "feedback.json"
_FEEDBACK_LOCK = threading.Lock()


def _get_feedback_path() -> Path:
    """Return the configured feedback JSON path (env ``FEEDBACK_PATH`` or repo default)."""
    env_path = os.environ.get("FEEDBACK_PATH")
    return Path(env_path) if env_path else _DEFAULT_FEEDBACK_PATH


def _append_feedback(entry: dict) -> Path:
    """Thread-safely append one feedback entry to the JSON array file."""
    with _FEEDBACK_LOCK:
        path = _get_feedback_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = []
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    data = loaded
            except (OSError, json.JSONDecodeError):
                data = []
        data.append(entry)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path


def read_feedback() -> list[dict]:
    """Thread-safely read all logged feedback entries."""
    with _FEEDBACK_LOCK:
        path = _get_feedback_path()
        if not path.exists():
            return []
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, list) else []
        except (OSError, json.JSONDecodeError):
            return []


def clear_feedback(index: int | None = None) -> int:
    """Clear all feedback entries (index=None) or a 1-based entry. Returns count removed."""
    with _FEEDBACK_LOCK:
        path = _get_feedback_path()
        if not path.exists():
            return 0
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, list) else []
        except (OSError, json.JSONDecodeError):
            data = []
        if not data:
            return 0
        if index is None:
            removed = len(data)
            data = []
        else:
            idx = int(index) - 1
            if idx < 0 or idx >= len(data):
                return 0
            data.pop(idx)
            removed = 1
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return removed


_WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Cari informasi terkini, berita, harga, cuaca, atau fakta eksternal "
            "di internet. Gunakan hanya saat perlu info terbaru/live atau fakta di "
            "luar percakapan — jangan gunakan untuk obrolan pribadi."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Kata kunci pencarian web yang singkat dan spesifik.",
                }
            },
            "required": ["query"],
        },
    },
}


_REMINDER_TOOL = {
    "type": "function",
    "function": {
        "name": "set_reminder",
        "description": (
            "Pengingat SEDERHANA (teks statis) untuk pengguna di chat ini — hanya mengirim "
            "pesan teks pengingat biasa pada waktu tertentu (mis. 'minum obat', 'meeting jam 3'). "
            "JANGAN pakai ini jika pengguna meminta bot melakukan riset, cek web, analisis, "
            "atau menjalankan tool otomatis di masa depan (pakai `schedule_task` untuk itu). "
            "Gunakan `delay_minutes` untuk durasi relatif ATAU `when` untuk waktu spesifik "
            "(mis. 'besok jam 8 pagi', '2026-12-05 09:00'). Opsional `recurrence` ('daily'/'weekly')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Isi hal yang ingin diingatkan kepada pengguna.",
                },
                "delay_minutes": {
                    "type": "number",
                    "description": (
                        "Berapa menit dari sekarang pengingat dikirim (harus > 0, "
                        "maksimal 525600 menit / 1 tahun). Opsional jika `when` diisi."
                    ),
                },
                "when": {
                    "type": "string",
                    "description": "Waktu spesifik dalam bahasa alami atau ISO (mis. 'besok jam 8 pagi').",
                },
                "recurrence": {
                    "type": "string",
                    "description": "Pengulangan opsional: 'daily' atau 'weekly'.",
                    "enum": ["daily", "weekly"],
                },
            },
            "required": ["text"],
        },
    },
}


_FEEDBACK_TOOL = {
    "type": "function",
    "function": {
        "name": "log_feedback",
        "description": (
            "Catat saran fitur, laporan bug, atau masukan pengguna tentang safi "
            "ketika pengguna berharap bot bisa melakukan sesuatu atau memberi feedback."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "suggestion": {
                    "type": "string",
                    "description": "Ringkasan singkat permintaan fitur, perbaikan, atau masukan pengguna.",
                },
                "category": {
                    "type": "string",
                    "description": "Kategori masukan: 'feature', 'bug', atau 'improvement' (default 'feature').",
                    "enum": ["feature", "bug", "improvement"],
                },
            },
            "required": ["suggestion"],
        },
    },
}


_SEARCH_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "search_history",
        "description": (
            "Cari pesan lama di riwayat chat ini berdasarkan kata kunci, nama pengirim, atau rentang jam terakhir."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Kata kunci yang dicari dalam isi pesan (opsional)."},
                "author": {"type": "string", "description": "Nama pengguna yang dicari (opsional)."},
                "hours": {"type": "number", "description": "Batasi pencarian ke N jam terakhir (opsional)."},
            },
        },
    },
}


_CREATE_POLL_TOOL = {
    "type": "function",
    "function": {
        "name": "create_poll",
        "description": "Buat dan kirim poll voting Telegram ketika pengguna benar-benar meminta dibuatkan poll.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Pertanyaan poll (maks 250 karakter)."},
                "options": {
                    "type": "array",
                    "description": "Daftar 2–10 pilihan poll.",
                    "items": {"type": "string"},
                },
            },
            "required": ["question", "options"],
        },
    },
}


_GENERATE_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "Buat gambar AI dan kirimkan ke chat saat pengguna meminta digambarkan/dibuatkan gambar.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Deskripsi gambar yang jelas dan detail (disarankan Bahasa Inggris).",
                },
            },
            "required": ["prompt"],
        },
    },
}


_CALCULATE_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Hitung ekspresi matematika secara akurat (aritmetika, pangkat, sqrt, sin/cos, log, dll).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Ekspresi matematika, mis. '(125000 * 1.11) / 3'."},
            },
            "required": ["expression"],
        },
    },
}


_CONVERT_UNITS_TOOL = {
    "type": "function",
    "function": {
        "name": "convert_units",
        "description": "Konversi satuan panjang, berat, suhu (C/F/K), volume, data (MB/GB), kecepatan, atau waktu.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Nilai angka yang akan dikonversi."},
                "from_unit": {"type": "string", "description": "Satuan asal, mis. 'km', 'lb', 'c', 'gb'."},
                "to_unit": {"type": "string", "description": "Satuan tujuan, mis. 'mi', 'kg', 'f', 'mb'."},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
}


_WORLD_CLOCK_TOOL = {
    "type": "function",
    "function": {
        "name": "world_clock",
        "description": "Cek waktu dan tanggal saat ini di kota atau zona waktu tertentu (mis. WIB, Tokyo, London, UTC).",
        "parameters": {
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "Nama kota, singkatan, atau zona waktu IANA."},
            },
            "required": ["timezone"],
        },
    },
}


_INSPECT_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect_image",
        "description": (
            "Lihat ulang dan analisis gambar/foto/screenshot yang dikirim sebelumnya di "
            "chat/grup ini. Gunakan saat pengguna merujuk gambar sebelumnya ('gambar tadi', "
            "'foto Budi', 'cek ulang detail di gambar #12')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Apa yang ingin dilihat atau ditanyakan tentang gambar tersebut.",
                },
                "image_id": {
                    "type": "integer",
                    "description": "ID gambar spesifik jika diketahui (mis. dari '[gambar #12]' di riwayat).",
                },
                "author": {
                    "type": "string",
                    "description": "Filter berdasarkan nama pengirim gambar (opsional).",
                },
                "query": {
                    "type": "string",
                    "description": "Kata kunci dari caption, nama file, atau deskripsi gambar (opsional).",
                },
                "offset": {
                    "type": "integer",
                    "description": "0 = gambar terbaru yang cocok (default), 1 = sebelumnya lagi, dst.",
                },
            },
            "required": ["question"],
        },
    },
}


_INSPECT_VIDEO_TOOL = {
    "type": "function",
    "function": {
        "name": "inspect_video",
        "description": (
            "Lihat dan analisis video/video note/animasi yang dikirim sebelumnya di chat/grup ini ATAU dari link video "
            "(TikTok, Instagram Reels, X/Twitter, Reddit, YouTube untuk pertanyaan visual, atau URL file video) "
            "menggunakan frame storyboard + transkrip audio. Mendukung zoom ke rentang waktu tertentu "
            "(start_sec / end_sec) untuk melihat detail momen tertentu lebih jelas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Apa yang ingin dilihat atau ditanyakan tentang video tersebut.",
                },
                "video_id": {
                    "type": "integer",
                    "description": "ID video spesifik jika diketahui (mis. dari '[video #5]' di riwayat).",
                },
                "author": {
                    "type": "string",
                    "description": "Filter berdasarkan nama pengirim video (opsional).",
                },
                "query": {
                    "type": "string",
                    "description": "Kata kunci dari caption, nama file, atau deskripsi video (opsional).",
                },
                "offset": {
                    "type": "integer",
                    "description": "0 = video terbaru yang cocok (default), 1 = sebelumnya lagi, dst.",
                },
                "start_sec": {
                    "type": "number",
                    "description": "Opsional: detik mulai untuk zoom ke segmen video tertentu (mis. 30).",
                },
                "end_sec": {
                    "type": "number",
                    "description": "Opsional: detik akhir untuk zoom ke segmen video tertentu (mis. 60).",
                },
                "url": {
                    "type": "string",
                    "description": "URL video langsung atau link TikTok/Instagram Reels/X/Reddit/YouTube (opsional).",
                },
            },
            "required": ["question"],
        },
    },
}


_ANALYZE_YOUTUBE_TOOL = {
    "type": "function",
    "function": {
        "name": "analyze_youtube",
        "description": (
            "Ambil transkrip LENGKAP video YouTube beserta timestamp [MM:SS] dan analisis isinya "
            "(atau jawab pertanyaan spesifik dengan timestamp). Lebih baik dari fetch_url untuk "
            "video YouTube panjang atau saat pengguna menanyakan bagian/menit tertentu."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "URL video YouTube."},
                "question": {
                    "type": "string",
                    "description": "Pertanyaan spesifik tentang video (opsional; kosongkan untuk ringkasan ber-timestamp).",
                },
            },
            "required": ["url"],
        },
    },
}

_DEEP_RESEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "deep_research",
        "description": (
            "Riset mendalam multi-kueri: jalankan beberapa pencarian web paralel, gabungkan dan "
            "baca sumber-sumber unik teratas untuk perbandingan teknis, troubleshooting mendalam, "
            "atau riset yang butuh banyak referensi sekaligus."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Topik utama yang diriset."},
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2-4 kueri pencarian spesifik dari sudut pandang berbeda (opsional).",
                },
                "max_sources": {
                    "type": "integer",
                    "description": "Jumlah maksimum halaman sumber unik yang dibaca (1-6, default 5).",
                },
            },
            "required": ["topic"],
        },
    },
}

_PYTHON_SANDBOX_TOOL = {
    "type": "function",
    "function": {
        "name": "run_python_sandbox",
        "description": (
            "Jalankan skrip Python singkat di sandbox terisolasi (tanpa akses jaringan) untuk "
            "analisis data, simulasi/finansial, parsing CSV/JSON, atau membuat grafik/gambar. "
            "Simpan gambar ke 'output.png' di direktori kerja agar otomatis dikirim ke chat."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Kode Python yang akan dijalankan."},
            },
            "required": ["code"],
        },
    },
}

_EXPORT_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "export_file",
        "description": (
            "Buat file teks terstruktur (.md, .csv, .json, .txt, .py, .yaml, .html, .sql) dan "
            "kirim langsung sebagai lampiran file yang bisa diunduh pengguna di chat."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Nama file beserta ekstensi, mis. 'ringkasan.md' atau 'data.csv'.",
                },
                "content": {"type": "string", "description": "Isi lengkap file."},
            },
            "required": ["filename", "content"],
        },
    },
}


_SCHEDULE_TASK_TOOL = {
    "type": "function",
    "function": {
        "name": "schedule_task",
        "description": (
            "Jadwalkan TUGAS AGENTIC otomatis: bot akan bangun sesuai jadwal dan MENJALANKAN "
            "instruksi secara mandiri menggunakan seluruh tool-nya (web_search, deep_research, "
            "fetch_url, analyze_youtube, run_python_sandbox, export_file, generate_image, dll.) "
            "lalu mengirim hasilnya ke chat ini. Untuk pengingat teks biasa tanpa eksekusi "
            "tool, gunakan `set_reminder`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Judul singkat tugas (mis. 'Ringkasan berita AI pagi').",
                },
                "instruction": {
                    "type": "string",
                    "description": "Instruksi lengkap yang akan dijalankan bot secara otonom saat jadwal tiba.",
                },
                "schedule": {
                    "type": "string",
                    "description": (
                        "Jadwal dalam zona waktu pengguna. Mendukung: 'daily 08:00', 'weekdays 09:00', "
                        "'weekends 10:00', 'weekly mon 10:00', 'monthly 1 09:00', 'every 6h', "
                        "'every 30m' (min 15m), cron 5-field ('0 8 * * 1-5'), atau sekali jalan "
                        "('in 2 hours', 'besok jam 09:00', '2026-12-20 08:00')."
                    ),
                },
                "max_runs": {
                    "type": "integer",
                    "description": "Batas jumlah eksekusi opsional (mis. 5 kali lalu berhenti otomatis).",
                },
            },
            "required": ["title", "instruction", "schedule"],
        },
    },
}

_MANAGE_SCHEDULED_TASKS_TOOL = {
    "type": "function",
    "function": {
        "name": "manage_scheduled_tasks",
        "description": (
            "Kelola tugas agentic terjadwal milik pengguna: 'list' (lihat semua), "
            "'history' (lihat riwayat hasil eksekusi terakhir), 'pause' (jeda sementara), "
            "'resume' (aktifkan lagi), 'delete' (hapus), atau 'run_now' (jalankan sekarang)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "history", "pause", "resume", "delete", "run_now"],
                    "description": "Aksi yang dilakukan.",
                },
                "task_id": {
                    "type": "integer",
                    "description": "ID tugas (wajib untuk history/pause/resume/delete/run_now).",
                },
            },
            "required": ["action"],
        },
    },
}


_DELETE_MESSAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "delete_my_message",
        "description": (
            "Hapus pesan atau gambar yang dikirim oleh bot sendiri di chat ini "
            "(baik pesan bot spesifik yang sedang di-reply pengguna, maupun 1–5 pesan/gambar "
            "terakhir milik bot). Hanya menghapus pesan milik bot sendiri, bukan pesan orang lain."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "count": {
                    "type": "integer",
                    "description": "Jumlah pesan/gambar bot terakhir yang dihapus (1-5, default 1). Diabaikan jika pengguna me-reply pesan bot tertentu.",
                },
                "target": {
                    "type": "string",
                    "enum": ["auto", "replied", "recent"],
                    "description": "'auto' (default: hapus pesan bot yang di-reply jika ada, else pesan bot terakhir), 'replied', atau 'recent'.",
                },
            },
            "required": [],
        },
    },
}


_MANAGE_PERSONA_TOOL = {
    "type": "function",
    "function": {
        "name": "manage_persona",
        "description": (
            "Atur, lihat, atau reset mode persona / roleplay sementara (overlay) untuk chat/grup ini. "
            "Overlay ini disisipkan langsung di system prompt sehingga bertahan antar-pesan sampai direset, "
            "tanpa menghapus aturan inti maupun kemampuan tool bot. "
            "Gunakan saat pengguna meminta kamu memerankan karakter/gaya bicara tertentu secara berkelanjutan "
            "atau meminta kembali ke sifat normal (reset=true)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "persona": {
                    "type": "string",
                    "description": (
                        "Instruksi persona/roleplay/gaya bicara yang ingin diaktifkan secara persisten "
                        "(maks 1500 karakter). Abaikan jika reset=true atau show=true."
                    ),
                },
                "reset": {
                    "type": "boolean",
                    "description": "Set true untuk menghapus mode persona aktif dan kembali ke persona default/normal.",
                },
                "show": {
                    "type": "boolean",
                    "description": "Set true untuk mengecek mode persona overlay yang sedang aktif di chat ini.",
                },
            },
            "required": [],
        },
    },
}


_ALL_TOOLS = [
    _FETCH_TOOL,
    _RECALL_TOOL,
    _WEB_SEARCH_TOOL,
    _REMINDER_TOOL,
    _FEEDBACK_TOOL,
    _SEARCH_HISTORY_TOOL,
    _CREATE_POLL_TOOL,
    _GENERATE_IMAGE_TOOL,
    _CALCULATE_TOOL,
    _CONVERT_UNITS_TOOL,
    _WORLD_CLOCK_TOOL,
    _INSPECT_IMAGE_TOOL,
    _INSPECT_VIDEO_TOOL,
    _ANALYZE_YOUTUBE_TOOL,
    _DEEP_RESEARCH_TOOL,
    _PYTHON_SANDBOX_TOOL,
    _EXPORT_FILE_TOOL,
    _SCHEDULE_TASK_TOOL,
    _MANAGE_SCHEDULED_TASKS_TOOL,
    _DELETE_MESSAGE_TOOL,
    _MANAGE_PERSONA_TOOL,
]


def _execute_tool(
    name: str,
    raw_args: str,
    *,
    guild_id=None,
    caller_user_id=None,
    channel_id=None,
    author=None,
    pending_actions=None,
    fetch_image_b64=None,
    fetch_video_bytes=None,
    is_admin: bool = False,
) -> str:
    """Dispatch one LLM tool call and return its string result."""
    metrics.record_tool(name)
    try:
        args = json.loads(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            args = {}
    except (json.JSONDecodeError, TypeError):
        args = {}

    if name == "fetch_url":
        url = args.get("url", "")
        result = urlreader.fetch_one(url) if url else "URL tidak diberikan."
        logger.info("fetch_url tool: %s (%d chars)", url, len(result))
        return result

    if name == "recall_memory":
        result = brain.recall_memory_tool(
            person=args.get("person"),
            query=args.get("query"),
            guild_id=guild_id,
            caller_user_id=caller_user_id,
        )
        logger.info("recall_memory tool (guild=%s, person=%r, query=%r) -> %d chars",
                    guild_id, args.get("person"), args.get("query"), len(result))
        return result

    if name == "web_search":
        query = (args.get("query") or "").strip()
        if not query:
            return "Query pencarian tidak diberikan."
        result = websearch.search(query) or "Tidak ditemukan hasil pencarian."
        logger.info("web_search tool: %r (%d chars)", query, len(result))
        return result

    if name == "set_reminder":
        text = (args.get("text") or "").strip()
        if not text:
            return "Isi pengingat tidak boleh kosong."
        when_str = (args.get("when") or "").strip()
        raw_delay = args.get("delay_minutes")
        recurrence = (args.get("recurrence") or "").strip().lower() or None
        if recurrence not in (None, "daily", "weekly"):
            recurrence = None
        tz_name = store.get_timezone(caller_user_id)

        if when_str:
            remind_at = utilities.parse_reminder_time(when_str, tz_name=tz_name)
            if remind_at is None:
                return f"Gagal memahami waktu '{when_str}'. Coba format seperti 'besok jam 8 pagi' atau delay_minutes."
            if remind_at - time.time() > _MAX_REMINDER_MINUTES * 60:
                return f"Durasi pengingat maksimal {_MAX_REMINDER_MINUTES} menit (1 tahun)."
        else:
            if isinstance(raw_delay, bool):
                return "Durasi delay_minutes harus berupa angka lebih dari 0."
            try:
                delay_minutes = float(raw_delay)
            except (TypeError, ValueError):
                return "Durasi delay_minutes harus berupa angka lebih dari 0."
            if not math.isfinite(delay_minutes) or delay_minutes <= 0:
                return "Durasi delay_minutes harus berupa angka lebih dari 0."
            if delay_minutes > _MAX_REMINDER_MINUTES:
                return f"Durasi pengingat maksimal {_MAX_REMINDER_MINUTES} menit (1 tahun)."
            remind_at = int(time.time() + delay_minutes * 60)

        rem_kwargs = dict(
            user_id=caller_user_id,
            channel_id=channel_id,
            text=text,
            remind_at=remind_at,
            guild_id=guild_id,
        )
        if recurrence:
            rem_kwargs["recurrence"] = recurrence
        reminder_id = store.add_reminder(**rem_kwargs)
        logger.info("set_reminder tool: id=%s user=%s channel=%s remind_at=%s rec=%s",
                    reminder_id, caller_user_id, channel_id, remind_at, recurrence)
        rec_note = f" (berulang {recurrence})" if recurrence else ""
        return f"Pengingat #{reminder_id} dijadwalkan untuk {format_time(remind_at, tz_name)}{rec_note}: {text}"

    if name == "log_feedback":
        suggestion = (args.get("suggestion") or "").strip()
        if not suggestion:
            return "Isi saran atau feedback tidak boleh kosong."
        category = (args.get("category") or "feature").strip() or "feature"
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": caller_user_id,
            "author": author,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "category": category,
            "suggestion": suggestion,
        }
        path = _append_feedback(entry)
        logger.info("log_feedback tool: category=%r path=%s", category, path)
        return f"Feedback ({category}) berhasil dicatat: {suggestion}"

    if name == "search_history":
        return brain.search_history_tool(
            query=args.get("query"),
            author=args.get("author"),
            hours=args.get("hours"),
            channel_id=channel_id,
            guild_id=guild_id,
        )

    if name == "create_poll":
        question = (args.get("question") or "").strip()[:250]
        raw_options = args.get("options") or []
        options = [str(o).strip()[:100] for o in raw_options if str(o).strip()][:10]
        if not question or len(options) < 2:
            return "Poll membutuhkan pertanyaan dan minimal 2 pilihan."
        if pending_actions is not None:
            pending_actions.append({"type": "poll", "question": question, "options": options})
        return f"Poll '{question}' dengan {len(options)} pilihan siap dikirim ke chat."

    if name == "generate_image":
        prompt = (args.get("prompt") or "").strip()
        if not prompt:
            return "Prompt gambar tidak boleh kosong."
        try:
            img_bytes, caption = generate_image.generate_image_bytes(prompt)
        except Exception as exc:  # noqa: BLE001
            logger.error("generate_image tool failed: %s", exc)
            return f"Gagal membuat gambar: {exc}"
        if img_bytes is None:
            return caption
        if pending_actions is not None:
            pending_actions.append({"type": "image", "bytes": img_bytes, "caption": caption})
        return "Gambar berhasil dibuat dan akan dikirim bersama balasan ini."

    if name == "calculate":
        return utilities.calculate(args.get("expression", ""))

    if name == "convert_units":
        return utilities.convert_units(
            args.get("value"), args.get("from_unit", ""), args.get("to_unit", "")
        )

    if name == "world_clock":
        return utilities.world_clock(args.get("timezone", "Asia/Jakarta"))

    if name == "inspect_image":
        question = (args.get("question") or "").strip() or "Describe this image in detail"
        rec = None
        raw_id = args.get("image_id")
        if raw_id is not None and not isinstance(raw_id, bool):
            try:
                iid = int(raw_id)
            except (TypeError, ValueError):
                return "image_id harus berupa angka."
            if guild_id is None:
                rec = store.get_image(iid, channel_id=channel_id, guild_id=None)
            else:
                rec = store.get_image(iid, guild_id=guild_id)
        else:
            try:
                offset = max(0, int(args.get("offset") or 0))
            except (TypeError, ValueError):
                offset = 0
            author_f = (args.get("author") or "").strip() or None
            query_f = (args.get("query") or "").strip() or None
            if guild_id is None:
                rows = store.recent_images(
                    channel_id, guild_id=None, author=author_f, query=query_f, limit=offset + 5
                )
            else:
                rows = store.recent_images(
                    channel_id, guild_id=guild_id, author=author_f, query=query_f, limit=offset + 5
                )
            if offset < len(rows):
                rec = rows[offset]

        if rec is None:
            return "Tidak ditemukan gambar sebelumnya yang cocok di percakapan ini."
        if fetch_image_b64 is None:
            return "Pengambilan gambar Telegram tidak tersedia di konteks ini."
        try:
            b64 = fetch_image_b64(rec["url"])
            desc = content_fetcher.describe_image_base64(b64, question)
        except Exception as exc:  # noqa: BLE001
            logger.warning("inspect_image vision call failed: %s", exc)
            return f"Gagal membaca gambar: {exc}"

        if not rec.get("description") and desc:
            store.update_image_description(rec["id"], desc)
        who = rec.get("author") or "Pengguna"
        fname = rec.get("filename") or "gambar"
        return f"[Gambar #{rec['id']} dari {who} ({fname})]\n{desc}"

    if name == "inspect_video":
        question = (args.get("question") or "").strip() or "Jelaskan apa yang terjadi di video ini."
        direct_url = (args.get("url") or "").strip()
        start_sec = args.get("start_sec")
        end_sec = args.get("end_sec")
        try:
            start_sec = float(start_sec) if start_sec is not None else None
        except (TypeError, ValueError):
            start_sec = None
        try:
            end_sec = float(end_sec) if end_sec is not None else None
        except (TypeError, ValueError):
            end_sec = None

        if direct_url:
            try:
                return video.analyze_video_url(
                    direct_url,
                    question=question,
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("inspect_video url failed: %s", exc)
                return f"Gagal menganalisis video: {exc}"

        rec = None
        raw_id = args.get("video_id")
        if raw_id is not None and not isinstance(raw_id, bool):
            try:
                vid = int(raw_id)
            except (TypeError, ValueError):
                return "video_id harus berupa angka."
            if guild_id is None:
                rec = store.get_video(vid, channel_id=channel_id, guild_id=None)
            else:
                rec = store.get_video(vid, guild_id=guild_id)
        else:
            try:
                offset = max(0, int(args.get("offset") or 0))
            except (TypeError, ValueError):
                offset = 0
            author_f = (args.get("author") or "").strip() or None
            query_f = (args.get("query") or "").strip() or None
            if guild_id is None:
                rows = store.recent_videos(
                    channel_id, guild_id=None, author=author_f, query=query_f, limit=offset + 5
                )
            else:
                rows = store.recent_videos(
                    channel_id, guild_id=guild_id, author=author_f, query=query_f, limit=offset + 5
                )
            if offset < len(rows):
                rec = rows[offset]

        if rec is None:
            return "Tidak ditemukan video sebelumnya yang cocok di percakapan ini."
        if fetch_video_bytes is None:
            return "Pengambilan video Telegram tidak tersedia di konteks ini."
        fname = rec.get("filename") or "video.mp4"
        try:
            raw_bytes = fetch_video_bytes(rec["url"])
            analysis = video.analyze_video(
                raw_bytes,
                question=question,
                filename=fname,
                start_sec=start_sec,
                end_sec=end_sec,
                cache_key=f"vid-{rec['id']}",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("inspect_video failed: %s", exc)
            return f"Gagal menganalisis video: {exc}"

        if not rec.get("description") and analysis:
            store.update_video_description(rec["id"], analysis[:1500])
        who = rec.get("author") or "Pengguna"
        return f"[Video #{rec['id']} dari {who} ({fname})]\n{analysis}"

    if name == "analyze_youtube":
        return power_tools.analyze_youtube(
            args.get("url", ""),
            question=args.get("question"),
        )

    if name == "deep_research":
        return power_tools.deep_research(
            args.get("topic", ""),
            queries=args.get("queries"),
            max_sources=args.get("max_sources", 5),
        )

    if name == "run_python_sandbox":
        text_out, img_bytes = power_tools.run_python_sandbox(args.get("code", ""))
        if img_bytes and pending_actions is not None:
            pending_actions.append({
                "type": "image",
                "bytes": img_bytes,
                "caption": "📊 Hasil visualisasi Python",
            })
        return text_out

    if name == "export_file":
        msg, action = power_tools.export_file(args.get("filename", ""), args.get("content", ""))
        if action and pending_actions is not None:
            pending_actions.append(action)
        return msg

    if name == "schedule_task":
        if caller_user_id is None or channel_id is None:
            return "Tugas terjadwal tidak bisa dibuat tanpa konteks user/chat."
        title = (args.get("title") or "").strip()[:120]
        instruction = (args.get("instruction") or "").strip()[:2000]
        sched_raw = (args.get("schedule") or "").strip()
        if not title or not instruction or not sched_raw:
            return "Judul, instruksi, dan jadwal tidak boleh kosong."
        if store.count_active_scheduled_tasks(caller_user_id) >= scheduler.MAX_TASKS_PER_USER:
            return f"Maksimal {scheduler.MAX_TASKS_PER_USER} tugas terjadwal aktif per pengguna. Hapus/jeda dulu yang lama."
        tz_name = store.get_timezone(caller_user_id)
        try:
            canon_spec, next_ts = scheduler.parse_schedule(sched_raw, tz_name=tz_name)
        except ValueError as exc:
            return str(exc)
        max_runs = args.get("max_runs")
        if max_runs is not None:
            try:
                max_runs = max(1, int(max_runs))
            except (TypeError, ValueError):
                max_runs = None
        tid = store.add_scheduled_task(
            caller_user_id,
            channel_id,
            title,
            instruction,
            canon_spec,
            next_ts,
            guild_id=guild_id,
            tz=tz_name,
            max_runs=max_runs,
        )
        desc = scheduler.describe_schedule(canon_spec)
        return (
            f"Tugas terjadwal [#{tid}] {title} disimpan ({desc}, zona {tz_name}). "
            f"Eksekusi berikutnya: {format_time(next_ts, tz_name)}."
        )

    if name == "manage_scheduled_tasks":
        if caller_user_id is None:
            return "Tidak ada konteks pengguna."
        action = (args.get("action") or "list").strip().lower()
        tz_name = store.get_timezone(caller_user_id)
        # In group chats (guild_id is not None), strictly scope to this chat so private DM
        # tasks or tasks from other groups are never leaked.
        scope_channel = channel_id if (guild_id is not None and channel_id is not None) else None
        admin_override = bool(
            is_admin or str(caller_user_id) in {str(i) for i in config.ADMIN_IDS}
        ) and (scope_channel is not None)
        owner_filter = None if admin_override else caller_user_id
        if action == "list":
            tasks = store.list_scheduled_tasks(owner_filter, channel_id=scope_channel)
            if not tasks:
                return (
                    "Belum ada tugas agentic terjadwal di chat ini."
                    if scope_channel is not None
                    else "Kamu belum punya tugas agentic terjadwal."
                )
            lines = []
            for t in tasks:
                badge = "🟢 aktif" if t["enabled"] else "⏸️ nonaktif"
                desc = scheduler.describe_schedule(t["schedule_spec"])
                nxt = format_time(t["next_run_at"], t.get("tz") or tz_name) if t.get("next_run_at") else "selesai"
                owner_tag = f", oleh user:{t['user_id']}" if admin_override and str(t["user_id"]) != str(caller_user_id) else ""
                lines.append(
                    f"• [#{t['id']}] {t['title']} ({badge}, {desc}, jalan {t['run_count']}x{owner_tag}, berikutnya: {nxt})"
                )
            return "\n".join(lines)

        tid_raw = args.get("task_id")
        try:
            tid = int(tid_raw)
        except (TypeError, ValueError):
            return f"Berikan `task_id` yang valid untuk aksi '{action}'."

        task = store.get_scheduled_task(tid, owner_filter, channel_id=scope_channel)
        if not task:
            return f"Tugas [#{tid}] tidak ditemukan di chat ini atau bukan milikmu."

        if action == "history":
            runs = store.recent_scheduled_task_runs(tid, limit=5)
            if not runs:
                return f"Belum ada riwayat eksekusi untuk tugas [#{tid}] {task['title']}."
            lines = [f"Riwayat eksekusi tugas [#{tid}] {task['title']}:"]
            for r in runs:
                snippet = (r["output"] or "").strip()[:500]
                lines.append(f"• {format_time(r['ran_at'], task.get('tz') or tz_name)} ({r['status']}):\n{snippet}")
            return "\n\n".join(lines)
        if action == "pause":
            store.set_scheduled_task_enabled(tid, owner_filter, False)
            return f"Tugas [#{tid}] {task['title']} dijeda ⏸️"
        if action == "resume":
            nxt = scheduler.compute_next_run(task["schedule_spec"], task.get("tz") or tz_name)
            if nxt is None:
                return f"Tugas [#{tid}] bersifat sekali jalan dan sudah selesai; buat jadwal baru jika ingin dijalankan lagi."
            store.set_scheduled_task_enabled(tid, owner_filter, True, next_run_at=nxt)
            return f"Tugas [#{tid}] {task['title']} diaktifkan lagi ▶️ (berikutnya: {format_time(nxt, task.get('tz') or tz_name)})."
        if action == "delete":
            store.delete_scheduled_task(tid, owner_filter)
            return f"Tugas [#{tid}] {task['title']} dihapus 🗑️"
        if action == "run_now":
            reply, actions = scheduler.run_scheduled_task(task, generate_fn=generate_with_tools)
            if pending_actions is not None and actions:
                pending_actions.extend(actions)
            return reply or f"Tugas [#{tid}] selesai dijalankan tanpa teks output."
        return f"Aksi tidak dikenal: {action}"

    if name == "delete_my_message":
        try:
            count = max(1, min(int(args.get("count") or 1), 5))
        except (TypeError, ValueError):
            count = 1
        target = (args.get("target") or "auto").strip().lower()
        if target not in ("auto", "replied", "recent"):
            target = "auto"
        if pending_actions is not None:
            pending_actions.append({"type": "delete_bot_messages", "count": count, "target": target})
        return f"Siap menghapus {count} pesan/gambar terakhir milikku di chat ini."

    if name == "manage_persona":
        if channel_id is None:
            return "Chat tidak diketahui sehingga mode persona tidak bisa diubah."
        do_reset = bool(args.get("reset"))
        do_show = bool(args.get("show"))
        persona_text = (args.get("persona") or "").strip()

        if do_show or (not do_reset and not persona_text):
            current = store.get_persona_overlay(channel_id)
            if not current:
                return "Saat ini tidak ada mode persona/roleplay overlay yang aktif di chat ini (menggunakan persona normal)."
            return f"Mode persona/roleplay aktif di chat ini:\n{current}"

        if guild_id is not None and not is_admin:
            return (
                "Maaf, hanya admin grup yang bisa mengubah atau mereset mode persona di grup ini. "
                "Kalau mau roleplay bebas, bisa langsung di chat pribadi (DM) ya."
            )

        if do_reset:
            removed = store.clear_persona_overlay(channel_id)
            if removed:
                return "Mode persona/roleplay aktif di chat ini telah direset. Segera balas kembali dengan persona normal/default."
            return "Memang belum ada mode persona/roleplay aktif di chat ini (sudah persona normal)."

        persona_text = persona_text[:1500]
        store.set_persona_overlay(channel_id, persona_text, updated_by=caller_user_id)
        return (
            "Mode persona/roleplay overlay berhasil disimpan untuk chat ini dan akan bertahan sampai direset. "
            f"Segera terapkan persona ini di balasanmu sekarang:\n{persona_text}"
        )

    return f"Tool tidak dikenal: {name}"


_STATUS_REASONING_CHARS = 200  # reasoning shown per step in the status message
_STATUS_ARG_CHARS = 80


def _short(text, limit):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_tool_call(call) -> str:
    """One status line for a tool call, e.g. '🔎 Mencari: harga emas'."""
    fn = call.get("function") or {}
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except (json.JSONDecodeError, TypeError):
        args = {}
    if not isinstance(args, dict):
        args = {}
    if name == "web_search":
        line = f"🔎 Mencari: {args.get('query', '')}"
    elif name == "fetch_url":
        line = f"📖 Membaca: {args.get('url', '')}"
    elif name == "recall_memory":
        what = " · ".join(str(v) for v in (args.get("person"), args.get("query")) if v)
        line = f"🧠 Mengingat: {what}" if what else "🧠 Mengingat…"
    elif name == "set_reminder":
        line = f"⏰ Membuat pengingat: {args.get('text', '')}"
    elif name == "log_feedback":
        line = "📝 Mencatat feedback"
    elif name == "search_history":
        what = " · ".join(str(v) for v in (args.get("author"), args.get("query")) if v)
        line = f"📜 Mencari riwayat: {what}" if what else "📜 Mencari riwayat…"
    elif name == "create_poll":
        line = f"📊 Membuat poll: {args.get('question', '')}"
    elif name == "generate_image":
        line = f"🎨 Menggambar: {args.get('prompt', '')}"
    elif name == "calculate":
        line = f"🧮 Menghitung: {args.get('expression', '')}"
    elif name == "convert_units":
        line = f"📐 Mengonversi: {args.get('value', '')} {args.get('from_unit', '')} → {args.get('to_unit', '')}"
    elif name == "world_clock":
        line = f"🕒 Cek waktu: {args.get('timezone', '')}"
    elif name == "inspect_image":
        iid = args.get("image_id")
        prefix = f"🖼️ Melihat gambar #{iid}: " if iid is not None else "🖼️ Melihat gambar: "
        line = prefix + str(args.get("question", ""))
    elif name == "inspect_video":
        vid = args.get("video_id")
        prefix = f"🎬 Melihat video #{vid}: " if vid is not None else "🎬 Melihat video: "
        line = prefix + str(args.get("question", ""))
    elif name == "analyze_youtube":
        target = args.get("question") or args.get("url", "")
        line = f"🎬 Menganalisis YouTube: {target}"
    elif name == "deep_research":
        line = f"🔬 Riset mendalam: {args.get('topic', '')}"
    elif name == "run_python_sandbox":
        line = "🐍 Menjalankan skrip Python…"
    elif name == "export_file":
        line = f"📄 Membuat file: {args.get('filename', 'output.txt')}"
    elif name == "schedule_task":
        line = f"🗓️ Menjadwalkan tugas: {args.get('title', '')}"
    elif name == "manage_scheduled_tasks":
        line = f"🗓️ Mengelola tugas terjadwal ({args.get('action', 'list')})"
    elif name == "delete_my_message":
        line = "🗑️ Menghapus pesanku…"
    elif name == "manage_persona":
        if args.get("reset"):
            line = "🎭 Mereset mode persona ke normal"
        elif args.get("show") or not (args.get("persona") or "").strip():
            line = "🎭 Mengecek mode persona aktif"
        else:
            line = f"🎭 Mengubah mode persona: {args.get('persona', '')}"
    else:
        line = f"🔧 {name}"
    return _short(line, _STATUS_ARG_CHARS + 20)


def status_lines(reasoning, tool_calls) -> list[str]:
    """Status lines for one tool round: the model's reasoning, then each call."""
    lines = ["💭 " + _short(reasoning, _STATUS_REASONING_CHARS)] if reasoning else []
    return lines + [describe_tool_call(c) for c in tool_calls]


def status_text(lines) -> str:
    """Render status lines, capped below Telegram's 4096-char message limit."""
    return "\n".join(lines)[-4000:]


_MAX_PARALLEL_TOOLS = 4
_TOOL_TIMEOUT_S = float(os.environ.get("TOOL_TIMEOUT_SECONDS", "30"))
_SLOW_TOOL_TIMEOUTS = {
    "generate_image": 120.0,
    "deep_research": 60.0,
    "analyze_youtube": 60.0,
    "inspect_video": 120.0,
}
_MAX_TOOL_RESULT_CHARS = int(os.environ.get("MAX_TOOL_RESULT_CHARS", "8000"))


def _cap_tool_result(result) -> str:
    text = result if isinstance(result, str) else str(result)
    if len(text) > _MAX_TOOL_RESULT_CHARS:
        return text[:_MAX_TOOL_RESULT_CHARS] + "\n…(hasil alat dipotong)"
    return text


def generate_with_tools(
    messages,
    *,
    guild_id=None,
    caller_user_id=None,
    channel_id=None,
    author=None,
    on_step=None,
    on_delta=None,
    pending_actions=None,
    fetch_image_b64=None,
    fetch_video_bytes=None,
    allow_schedule: bool = True,
    is_admin: bool = False,
):
    """Run a bounded tool-use loop so the model can call tools before replying.
    Returns reply text or None.

    Blocking (httpx + LLM); callers run it in a worker thread. Tools are only
    offered while rounds remain, so the final round always yields text.
    Multiple tool calls in a single round execute concurrently while preserving
    response ordering.
    """
    active_tools = (
        _ALL_TOOLS
        if allow_schedule
        else [
            t for t in _ALL_TOOLS
            if (t.get("function") or {}).get("name") not in ("schedule_task", "manage_scheduled_tasks", "manage_persona")
        ]
    )
    use_stream = (
        on_delta is not None
        and gemini.STREAM_ENABLED
        and (
            gemini.chat_stream is not gemini._ORIGINAL_CHAT_STREAM
            or gemini.chat_message is gemini._ORIGINAL_CHAT_MESSAGE
        )
    )
    convo = list(messages)
    for round_no in range(_MAX_TOOL_ROUNDS + 1):
        tools = active_tools if round_no < _MAX_TOOL_ROUNDS else None
        if use_stream:
            msg = gemini.chat_stream(convo, tools=tools, on_delta=on_delta)
        else:
            msg = gemini.chat_message(convo, tools=tools)
        if msg is None:
            return None
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return msg.get("content")
        if on_step is not None:
            try:
                on_step(msg.get("reasoning_content") or msg.get("reasoning"), tool_calls)
            except Exception as e:  # noqa: BLE001 - progress display is best-effort
                logger.info("on_step callback failed: %s", e)
        # Echo the assistant tool-call turn, then answer each call.
        convo.append({"role": "assistant", "content": msg.get("content"),
                      "tool_calls": tool_calls})
        local_action_lists: list[list[dict]] = [[] for _ in tool_calls]

        def _run_one(idx, call):
            fn = call.get("function") or {}
            return _execute_tool(
                fn.get("name", ""),
                fn.get("arguments", ""),
                guild_id=guild_id,
                caller_user_id=caller_user_id,
                channel_id=channel_id,
                author=author,
                pending_actions=local_action_lists[idx] if pending_actions is not None else None,
                fetch_image_b64=fetch_image_b64,
                fetch_video_bytes=fetch_video_bytes,
                is_admin=is_admin,
            )

        pool = ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_TOOLS, len(tool_calls)))
        try:
            futures = [pool.submit(_run_one, idx, call) for idx, call in enumerate(tool_calls)]
            results = []
            for call, fut in zip(tool_calls, futures):
                fname = (call.get("function") or {}).get("name", "tool")
                timeout_s = max(_TOOL_TIMEOUT_S, _SLOW_TOOL_TIMEOUTS.get(fname, _TOOL_TIMEOUT_S))
                try:
                    raw = fut.result(timeout=timeout_s)
                    results.append(_cap_tool_result(raw))
                except FuturesTimeoutError:
                    logger.warning("Tool '%s' timed out after %ss", fname, timeout_s)
                    results.append(f"Alat '{fname}' melebihi batas waktu ({int(timeout_s)}s).")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Tool '%s' raised: %s", fname, exc)
                    results.append(f"Alat '{fname}' gagal dijalankan: {exc}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        for idx, (call, result) in enumerate(zip(tool_calls, results)):
            convo.append({"role": "tool", "tool_call_id": call.get("id"), "content": result})
            if pending_actions is not None and local_action_lists[idx]:
                pending_actions.extend(local_action_lists[idx])
    return None
