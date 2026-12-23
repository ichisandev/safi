"""Video understanding pipeline: ffprobe + ffmpeg keyframes storyboard + optional audio STT.

Supports two tracks:
- Track A (universal default): extracts evenly-spaced keyframes across the video
  (or a requested ``[start_sec, end_sec]`` window), composes a timestamped
  storyboard grid via Pillow, optionally extracts & transcribes the audio track
  via ``media.transcribe_audio``, and asks the configured ``VISION_MODEL`` to
  answer the user's question using both visuals and transcript.
- Track B (optional fast path, ``VIDEO_NATIVE=1``): for short clips (<= 15 MB)
  without a timestamp zoom window, sends the video directly to a video-capable
  multimodal model (``VIDEO_MODEL`` / ``VISION_MODEL``), automatically falling
  back to Track A on any error.
"""

import base64
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict

import httpx

from services.chatbot import media
from utils.logger import logger

_DEFAULT_MAX_VIDEO_BYTES = 20 * 1024 * 1024  # 20 MB (Telegram Bot API download limit)
_DEFAULT_MAX_DURATION_S = 300.0              # 5 minutes
_DEFAULT_MAX_FRAMES = 9                      # 3x3 storyboard
_DEFAULT_TILE_WIDTH = 480
_DEFAULT_FFMPEG_TIMEOUT_S = 60
_NATIVE_MAX_BYTES = 15 * 1024 * 1024         # 15 MB

_CACHE_TTL_S = 600.0
_CACHE_MAX = 16
_cache_lock = threading.Lock()
_extract_cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()


def _max_video_bytes() -> int:
    return int(os.environ.get("VIDEO_MAX_BYTES", str(_DEFAULT_MAX_VIDEO_BYTES)))


def _max_duration_s() -> float:
    return float(os.environ.get("VIDEO_MAX_DURATION_S", str(_DEFAULT_MAX_DURATION_S)))


def _max_frames() -> int:
    return max(1, min(int(os.environ.get("VIDEO_MAX_FRAMES", str(_DEFAULT_MAX_FRAMES))), 12))


def _tile_width() -> int:
    return max(240, min(int(os.environ.get("VIDEO_TILE_WIDTH", str(_DEFAULT_TILE_WIDTH))), 768))


def _ffmpeg_timeout() -> int:
    return max(10, int(os.environ.get("VIDEO_FFMPEG_TIMEOUT_S", str(_DEFAULT_FFMPEG_TIMEOUT_S))))


def _native_enabled() -> bool:
    return os.environ.get("VIDEO_NATIVE", "0").strip().lower() in ("1", "true", "yes", "on")


def _vision_config() -> tuple[str, str, str]:
    base_url = (
        os.environ.get("VIDEO_BASE_URL")
        or os.environ.get("VISION_BASE_URL")
        or os.environ.get("LLM_BASE_URL")
        or "https://openrouter.ai/api/v1"
    ).rstrip("/")
    api_key = (
        os.environ.get("VIDEO_API_KEY")
        or os.environ.get("VISION_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or ""
    )
    model = (
        os.environ.get("VIDEO_MODEL")
        or os.environ.get("VISION_MODEL")
        or os.environ.get("LLM_MODEL")
        or ""
    )
    return base_url, api_key, model


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``MM:SS`` or ``H:MM:SS``."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def clear_cache() -> None:
    with _cache_lock:
        _extract_cache.clear()


def _cache_get(key: tuple) -> dict | None:
    now = time.monotonic()
    with _cache_lock:
        item = _extract_cache.get(key)
        if item is None:
            return None
        ts, val = item
        if now - ts > _CACHE_TTL_S:
            _extract_cache.pop(key, None)
            return None
        _extract_cache.move_to_end(key)
        return val


def _cache_put(key: tuple, val: dict) -> None:
    now = time.monotonic()
    with _cache_lock:
        _extract_cache[key] = (now, val)
        _extract_cache.move_to_end(key)
        while len(_extract_cache) > _CACHE_MAX:
            _extract_cache.popitem(last=False)


def probe_video(path: str) -> dict:
    """Return ``{duration, width, height, has_audio}`` via ``ffprobe``."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_format",
                "-show_streams",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"duration": 0.0, "width": 0, "height": 0, "has_audio": False}
        info = json.loads(proc.stdout)
    except FileNotFoundError:
        raise RuntimeError("ffprobe tidak ditemukan di container (pastikan ffmpeg terpasang).")
    except Exception as exc:  # noqa: BLE001
        logger.warning("ffprobe failed: %s", exc)
        return {"duration": 0.0, "width": 0, "height": 0, "has_audio": False}

    duration = 0.0
    fmt = info.get("format") or {}
    try:
        duration = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    width = 0
    height = 0
    has_audio = False
    for stream in info.get("streams") or []:
        ctype = stream.get("codec_type")
        if ctype == "video" and not width:
            try:
                width = int(stream.get("width") or 0)
                height = int(stream.get("height") or 0)
            except (TypeError, ValueError):
                pass
            if duration <= 0:
                try:
                    duration = float(stream.get("duration") or 0.0)
                except (TypeError, ValueError):
                    pass
        elif ctype == "audio":
            has_audio = True

    return {
        "duration": max(0.0, duration),
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def compute_sample_timestamps(
    duration: float,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_frames: int = 9,
) -> list[float]:
    """Choose evenly-spaced timestamps inside ``[start_sec, end_sec]``."""
    max_frames = max(1, min(int(max_frames), 12))
    dur = max(0.0, float(duration or 0.0))
    if dur <= 0.5:
        return [0.0]

    lo = max(0.0, float(start_sec)) if start_sec is not None else 0.0
    hi = min(dur, float(end_sec)) if end_sec is not None else dur
    if hi <= lo:
        hi = min(dur, lo + 5.0)
    span = hi - lo
    if span <= 0.5:
        return [round(lo, 2)]

    if span <= 3.0:
        n = min(max_frames, 3)
    elif span <= 10.0:
        n = min(max_frames, 6)
    else:
        n = max_frames

    step = span / n
    return [round(min(dur - 0.05, lo + (i + 0.5) * step), 2) for i in range(n)]


def extract_frames(
    path: str,
    *,
    duration: float,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_frames: int | None = None,
    tile_width: int | None = None,
) -> list[tuple[float, bytes]]:
    """Extract JPEG keyframes at sampled timestamps using fast input seeking."""
    n = max_frames if max_frames is not None else _max_frames()
    tw = tile_width if tile_width is not None else _tile_width()
    timeout_s = _ffmpeg_timeout()
    timestamps = compute_sample_timestamps(duration, start_sec=start_sec, end_sec=end_sec, max_frames=n)

    frames: list[tuple[float, bytes]] = []
    per_frame_timeout = max(10, timeout_s // max(1, len(timestamps)) + 5)

    for ts in timestamps:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel", "error",
            "-threads", "2",
            "-ss", f"{ts:.2f}",
            "-i", path,
            "-frames:v", "1",
            "-vf", f"scale='min({tw},iw)':-2",
            "-q:v", "4",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=per_frame_timeout, check=False)
        except FileNotFoundError:
            raise RuntimeError("ffmpeg tidak ditemukan di container.")
        except subprocess.TimeoutExpired:
            logger.warning("ffmpeg frame extraction timed out at %.2fs", ts)
            continue
        if proc.returncode == 0 and proc.stdout:
            frames.append((ts, proc.stdout))

    if not frames:
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2",
            "-i", path, "-frames:v", "1",
            "-vf", f"scale='min({tw},iw)':-2",
            "-q:v", "4", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=15, check=False)
        if proc.returncode == 0 and proc.stdout:
            frames.append((0.0, proc.stdout))

    return frames


def build_storyboard(frames: list[tuple[float, bytes]], *, tile_width: int | None = None) -> bytes:
    """Stitch ``[(ts, jpeg_bytes), ...]`` into a timestamp-labeled JPEG grid."""
    if not frames:
        raise ValueError("No frames to build storyboard")

    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return frames[len(frames) // 2][1]

    decoded: list[tuple[float, Image.Image]] = []
    for ts, raw in frames:
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            decoded.append((ts, img))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping corrupt frame at %.2fs: %s", ts, exc)

    if not decoded:
        return frames[0][1]

    tw = tile_width if tile_width is not None else _tile_width()
    w0, h0 = decoded[0][1].size
    cell_w = min(tw, max(240, w0))
    cell_h = max(160, min(int(round(cell_w * (h0 / max(1, w0)))), int(cell_w * 1.6)))

    n = len(decoded)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    pad = 4

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (ts, img) in enumerate(decoded):
        r, c = divmod(idx, cols)
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + pad)

        tile = img.copy()
        tile.thumbnail((cell_w, cell_h))
        ox = x + (cell_w - tile.width) // 2
        oy = y + (cell_h - tile.height) // 2
        canvas.paste(tile, (ox, oy))

        label = f" {format_timestamp(ts)} "
        badge_w = max(46, len(label) * 7 + 6)
        draw.rectangle([x + 4, y + 4, x + 4 + badge_w, y + 22], fill=(0, 0, 0))
        draw.text((x + 7, y + 7), label, fill=(255, 255, 255))

    out = io.BytesIO()
    canvas.save(out, format="JPEG", quality=82, optimize=True)
    return out.getvalue()


def extract_audio(
    path: str,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_duration: float | None = None,
) -> bytes | None:
    """Extract mono 16kHz MP3 audio from ``path`` for speech transcription."""
    cap_dur = max_duration if max_duration is not None else _max_duration_s()
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{float(start_sec):.2f}"]
    cmd += ["-i", path]
    if end_sec is not None:
        span = max(1.0, float(end_sec) - float(start_sec or 0.0))
        cmd += ["-t", f"{min(span, cap_dur):.2f}"]
    else:
        cmd += ["-t", f"{cap_dur:.2f}"]
    cmd += [
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-b:a", "32k",
        "-f", "mp3",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=_ffmpeg_timeout(), check=False)
    except Exception as exc:  # noqa: BLE001
        logger.info("Audio extraction failed: %s", exc)
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    if len(proc.stdout) > 10 * 1024 * 1024:
        return proc.stdout[: 10 * 1024 * 1024]
    return proc.stdout


def _call_native_video(video_bytes: bytes, *, filename: str, question: str) -> str | None:
    """Optional Track B: send short clip directly to a native video-capable model."""
    if len(video_bytes) > _NATIVE_MAX_BYTES:
        return None
    base_url, api_key, model = _vision_config()
    if not model:
        return None
    ext = os.path.splitext((filename or "video.mp4").lower())[1]
    mime = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".m4v": "video/mp4",
    }.get(ext, "video/mp4")
    b64 = base64.b64encode(video_bytes).decode()
    prompt = question or "Jelaskan secara rinci apa yang terjadi di video ini (visual, teks di layar, dan audio)."
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }],
            },
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=120,
        )
        resp.raise_for_status()
        content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        return content or None
    except Exception as exc:  # noqa: BLE001
        logger.info("Native video call unavailable, falling back to storyboard: %s", exc)
        return None


def _call_vision_storyboard(
    storyboard_jpeg: bytes,
    *,
    question: str,
    meta_line: str,
    transcript: str | None,
) -> str:
    base_url, api_key, model = _vision_config()
    if not model:
        raise RuntimeError("VISION_MODEL / LLM_MODEL belum dikonfigurasi.")
    b64 = base64.b64encode(storyboard_jpeg).decode()

    prompt_lines = [
        "Gambar berikut adalah storyboard kronologis (kiri-ke-kanan, atas-ke-bawah) berisi frame-frame kunci dari sebuah video, lengkap dengan label timestamp [MM:SS] di sudut kiri atas tiap frame.",
        f"Metadata video: {meta_line}",
    ]
    if transcript:
        prompt_lines.append(f"Transkrip audio video:\n{transcript[:4000]}")
    else:
        prompt_lines.append("Transkrip audio: (tidak tersedia atau video tanpa suara)")
    prompt_lines.append(
        f"Pertanyaan/instruksi pengguna: {question or 'Jelaskan secara rinci apa yang terjadi di video ini.'}"
    )
    prompt_lines.append(
        "Jawab secara akurat berdasarkan bukti visual di storyboard (sebutkan timestamp jika relevan) dan transkrip audio. "
        "Jika ada detail yang terlalu cepat/buram sehingga tidak terlihat di frame, katakan terus terang."
    )

    resp = httpx.post(
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "\n\n".join(prompt_lines)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
        },
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120,
    )
    resp.raise_for_status()
    return (resp.json()["choices"][0]["message"].get("content") or "").strip()


def analyze_video(
    video_bytes: bytes,
    *,
    question: str | None = None,
    filename: str = "video.mp4",
    start_sec: float | None = None,
    end_sec: float | None = None,
    cache_key: str | None = None,
) -> str:
    """Analyze a video clip and return a structured textual analysis for the LLM."""
    if not video_bytes:
        return "File video kosong."
    cap = _max_video_bytes()
    if len(video_bytes) > cap:
        return (
            f"Maaf, ukuran video ({len(video_bytes) / (1024 * 1024):.1f} MB) "
            f"melebihi batas {cap // (1024 * 1024)} MB."
        )

    q = (question or "").strip()

    if _native_enabled() and start_sec is None and end_sec is None:
        native_ans = _call_native_video(video_bytes, filename=filename, question=q)
        if native_ans:
            return f"[Analisis Video: {filename}]\n{native_ans}"

    key_hash = cache_key or hashlib.sha256(video_bytes).hexdigest()[:16]
    ckey = (
        key_hash,
        round(float(start_sec), 1) if start_sec is not None else None,
        round(float(end_sec), 1) if end_sec is not None else None,
    )
    cached = _cache_get(ckey)

    if cached is None:
        ext = os.path.splitext((filename or "video.mp4").lower())[1] or ".mp4"
        with tempfile.TemporaryDirectory(prefix="botvid_") as tmpdir:
            vpath = os.path.join(tmpdir, f"input{ext}")
            with open(vpath, "wb") as fh:
                fh.write(video_bytes)

            meta = probe_video(vpath)
            dur = meta["duration"]
            max_dur = _max_duration_s()
            effective_end = end_sec
            truncated_note = ""
            if dur > max_dur and start_sec is None and end_sec is None:
                effective_end = max_dur
                truncated_note = f" (dianalisis {format_timestamp(max_dur)} pertama dari {format_timestamp(dur)})"

            frames = extract_frames(
                vpath,
                duration=dur,
                start_sec=start_sec,
                end_sec=effective_end,
            )
            if not frames:
                return f"Maaf, aku tidak bisa mengekstrak frame dari video {filename}."

            storyboard = build_storyboard(frames)

            transcript = None
            if meta.get("has_audio"):
                audio_bytes = extract_audio(vpath, start_sec=start_sec, end_sec=effective_end)
                if audio_bytes:
                    transcript = media.transcribe_audio(audio_bytes, filename="track.mp3")

            cached = {
                "meta": meta,
                "storyboard": storyboard,
                "timestamps": [ts for ts, _ in frames],
                "transcript": transcript,
                "truncated_note": truncated_note,
            }
            _cache_put(ckey, cached)

    meta = cached["meta"]
    ts_list = cached["timestamps"]
    transcript = cached["transcript"]
    dur_str = format_timestamp(meta["duration"]) if meta.get("duration") else "?"
    res_str = f"{meta['width']}x{meta['height']}" if meta.get("width") and meta.get("height") else "?"
    window_str = ""
    if start_sec is not None or end_sec is not None:
        window_str = f" | segmen {format_timestamp(start_sec or 0)}–{format_timestamp(end_sec or meta.get('duration') or 0)}"
    meta_line = (
        f"{filename} | durasi {dur_str}{cached.get('truncated_note', '')}{window_str} "
        f"| resolusi {res_str} | {len(ts_list)} frame ({', '.join(format_timestamp(t) for t in ts_list)})"
    )

    try:
        vision_ans = _call_vision_storyboard(
            cached["storyboard"],
            question=q,
            meta_line=meta_line,
            transcript=transcript,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Vision storyboard analysis failed for %s: %s", filename, exc)
        if transcript:
            return (
                f"[Video: {meta_line}]\n"
                f"(Analisis visual gagal: {exc})\n\n"
                f"Transkrip audio:\n{transcript[:3000]}"
            )
        return f"Gagal menganalisis video {filename}: {exc}"

    parts = [f"[Video: {meta_line}]", vision_ans]
    if transcript:
        parts.append(f"Transkrip audio:\n{transcript[:2000]}")
    return "\n\n".join(parts)
