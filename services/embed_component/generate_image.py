"""AI image generation via OpenRouter / OpenAI-compatible endpoints."""

import asyncio
import base64
import io
import os
import re
import time

import httpx
from dotenv import load_dotenv

from memory import store
from services.chatbot import gemini, urlreader
from utils import config
from utils.logger import logger

load_dotenv()

IMAGE_BASE_URL = os.environ.get("IMAGE_BASE_URL", "")
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", "")
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "google/gemini-2.5-flash-image")

trigger_words = ["gambarkan", "gambarin", "editin"]
_MAX_IMAGE_BYTES = 15_000_000
_endpoint_preference: dict[tuple[str, str], str] = {}

generate_image_prompt = f"""
Kamu adalah gadis yang sangat bersahabat dan loyal bernama {config.BOT_NAME}.
Kamu adalah pembuat image prompt.
Responlah hanya image prompt yang singkat dan jelas dalam bahasa inggris.
Fokuskan image prompt pada permintaan terakhir.
"""


def _strip_names(text: str) -> str:
    cleaned = re.sub(r"\b(safi|saf|fi)\b", "", text or "", flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def _env_or_const(key: str, const_val: str) -> str:
    return os.environ[key] if key in os.environ else const_val


def _resolve_config() -> tuple[str, str, str]:
    base_url = (
        _env_or_const("IMAGE_BASE_URL", IMAGE_BASE_URL)
        or os.environ.get("LLM_BASE_URL")
        or "https://openrouter.ai/api/v1"
    ).strip().rstrip("/")
    api_key = (
        _env_or_const("IMAGE_API_KEY", IMAGE_API_KEY)
        or os.environ.get("LLM_API_KEY")
        or ""
    ).strip()
    model = (_env_or_const("IMAGE_MODEL", IMAGE_MODEL) or "").strip()
    return base_url, api_key, model


def _decode_image_ref(ref: str) -> bytes | None:
    """Decode a data URI, download a public http(s) image URL, or decode raw base64."""
    ref = (ref or "").strip()
    if not ref:
        return None
    if ref.startswith("data:") and "," in ref:
        return base64.b64decode(ref.split(",", 1)[1])
    if ref.startswith(("http://", "https://")):
        if not urlreader._validate_public_url(ref):
            logger.warning("Refusing non-public generated image URL: %s", ref)
            return None
        resp = httpx.get(ref, timeout=30, follow_redirects=False)
        resp.raise_for_status()
        if len(resp.content) > _MAX_IMAGE_BYTES:
            raise ValueError("Generated image exceeds size limit.")
        return resp.content
    return base64.b64decode(ref)


def _extract_image_from_message(msg: dict) -> tuple[bytes | None, str]:
    """Extract image bytes and optional caption text from a chat-completion message."""
    caption_parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        caption_parts.append(content.strip())

    for item in msg.get("images") or []:
        ref = None
        if isinstance(item, str):
            ref = item
        elif isinstance(item, dict):
            if isinstance(item.get("image_url"), dict):
                ref = item["image_url"].get("url")
            elif isinstance(item.get("image_url"), str):
                ref = item["image_url"]
            elif item.get("b64_json"):
                ref = item["b64_json"]
            elif item.get("url"):
                ref = item["url"]
        if ref:
            data = _decode_image_ref(ref)
            if data:
                return data, "\n".join(caption_parts)

    if isinstance(content, list):
        found_bytes: bytes | None = None
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and part.get("text"):
                caption_parts.append(str(part["text"]).strip())
            elif found_bytes is None and ptype in ("image_url", "image", "output_image"):
                img_obj = part.get("image_url")
                ref = (
                    img_obj.get("url") if isinstance(img_obj, dict)
                    else (img_obj if isinstance(img_obj, str) else (part.get("url") or part.get("b64_json")))
                )
                if ref:
                    found_bytes = _decode_image_ref(ref)
        if found_bytes:
            return found_bytes, "\n".join(caption_parts)

    return None, "\n".join(caption_parts)


def _parse_429_wait(resp: httpx.Response) -> float:
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            v = float(ra.strip())
            if v > 0:
                return min(v, 15.0)
        except ValueError:
            pass
    m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*s", resp.text or "", re.IGNORECASE)
    if m:
        return min(float(m.group(1)) + 1.0, 15.0)
    return 6.0


def _post_with_429_retry(url: str, payload: dict, headers: dict) -> httpx.Response:
    for attempt in range(2):
        resp = httpx.post(url, json=payload, headers=headers, timeout=120)
        if resp.status_code == 429 and attempt == 0:
            wait = _parse_429_wait(resp)
            logger.warning("Image endpoint 429 on %s; retrying in %.1fs", url, wait)
            time.sleep(wait)
            continue
        return resp
    return resp


def _try_images_generations(base_url: str, api_key: str, model: str, prompt: str) -> tuple[bytes | None, str, int]:
    """Call standard OpenAI /images/generations endpoint. Returns ``(bytes, caption, status_code)``."""
    resp = _post_with_429_retry(
        f"{base_url}/images/generations",
        {"model": model, "prompt": prompt, "n": 1},
        {"Authorization": f"Bearer {api_key}"},
    )
    if resp.status_code in (400, 404, 422, 501):
        return None, "", resp.status_code
    resp.raise_for_status()
    data_list = resp.json().get("data") or []
    if data_list and isinstance(data_list[0], dict):
        item = data_list[0]
        ref = item.get("b64_json") or item.get("url")
        if ref:
            img_bytes = _decode_image_ref(ref)
            if img_bytes:
                return img_bytes, (item.get("revised_prompt") or "berikut request gambarmu!😊"), resp.status_code
    return None, "Waduh maaf, nggak bisa generate gambar kamu nih😔", resp.status_code


def _try_chat_completions(base_url: str, api_key: str, model: str, prompt: str) -> tuple[bytes | None, str, int]:
    """Call /chat/completions with image modalities. Returns ``(bytes, caption, status_code)``."""
    resp = _post_with_429_retry(
        f"{base_url}/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "modalities": ["image", "text"],
        },
        {"Authorization": f"Bearer {api_key}"},
    )
    if resp.status_code in (400, 404, 422, 501):
        return None, "", resp.status_code
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    img_bytes, caption = _extract_image_from_message(msg)
    return img_bytes, (caption or "berikut request gambarmu!😊"), resp.status_code


def _preferred_order(base_url: str, model: str) -> list[str]:
    mode = os.environ.get("IMAGE_ENDPOINT", "auto").strip().lower()
    if mode == "images":
        return ["images"]
    if mode == "chat":
        return ["chat"]
    cached = _endpoint_preference.get((base_url, model))
    if cached == "images":
        return ["images", "chat"]
    if cached == "chat":
        return ["chat", "images"]
    if "openrouter.ai" in base_url.lower() or "gemini" in model.lower():
        return ["chat", "images"]
    return ["images", "chat"]


def generate_image_bytes(prompt: str) -> tuple[bytes | None, str]:
    """Generate an image via OpenRouter / OpenAI-compatible API. Returns ``(png_bytes_or_None, caption_or_error)``."""
    base_url, api_key, model = _resolve_config()
    if not base_url or not model:
        return None, "Maaf, fitur generate gambar belum tersedia di mode ini 😔"

    order = _preferred_order(base_url, model)
    last_msg = "Waduh maaf, nggak bisa generate gambar kamu nih😔"
    for idx, kind in enumerate(order):
        if kind == "images":
            img_bytes, caption, status = _try_images_generations(base_url, api_key, model, prompt)
        else:
            img_bytes, caption, status = _try_chat_completions(base_url, api_key, model, prompt)

        if img_bytes:
            _endpoint_preference[(base_url, model)] = kind
            return img_bytes, caption
        if status in (400, 404, 422, 501) and idx + 1 < len(order):
            logger.info("Image endpoint '%s' returned HTTP %s; trying '%s'", kind, status, order[idx + 1])
            continue
        if caption:
            last_msg = caption
        break

    return None, last_msg


async def main(update, context):
    base_url, _, model = _resolve_config()
    if not base_url or not model:
        await context.bot.send_message(
            chat_id=update.message.chat.id,
            text="Maaf, fitur generate gambar belum tersedia di mode ini 😔",
        )
        return

    raw_text = str(update.message.text or "")
    if "gambarkan" in raw_text.lower():
        image_prompt = _strip_names(raw_text)
    else:
        history = store.history_text(str(update.message.chat.id))
        result = await asyncio.to_thread(
            gemini.generate_content, generate_image_prompt + "\n\n" + str(history)
        )
        image_prompt = _strip_names(result.text) if result else _strip_names(raw_text)
        await context.bot.send_message(chat_id=update.message.chat.id, text=image_prompt)

    try:
        img_bytes, caption = await asyncio.to_thread(generate_image_bytes, image_prompt)
        if img_bytes:
            caption = (caption or "berikut request gambarmu!😊")[:1024]
            with io.BytesIO(img_bytes) as file:
                await context.bot.send_photo(chat_id=update.message.chat.id, photo=file, caption=caption)
            store.store_message(str(update.message.chat.id), "assistant", caption)
        else:
            warning_message = (caption or "Waduh maaf, nggak bisa generate gambar kamu nih😔")[:4000]
            await context.bot.send_message(chat_id=update.message.chat.id, text=warning_message)
            store.store_message(str(update.message.chat.id), "assistant", warning_message)
    except Exception as exc:  # noqa: BLE001
        logger.error("Image generation failed: %s", exc)
        warning_message = "Waduh maaf, nggak bisa generate gambar kamu nih😔"
        await context.bot.send_message(chat_id=update.message.chat.id, text=warning_message)
        store.store_message(str(update.message.chat.id), "assistant", warning_message)
    return
