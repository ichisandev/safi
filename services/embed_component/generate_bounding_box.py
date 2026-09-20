"""Object detection + labeled bounding boxes via OpenRouter vision.

Note: this skill is not currently wired into the message router. It expects a
Telegram photo message and draws boxes returned by a vision model.
"""

import os
import io
import json
import base64
import httpx
from PIL import Image, ImageDraw
from dotenv import load_dotenv

from services.chatbot import content_fetcher

load_dotenv()

VISION_BASE_URL = os.environ.get("VISION_BASE_URL", os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"))
VISION_API_KEY = os.environ.get("VISION_API_KEY", os.environ.get("LLM_API_KEY", ""))
VISION_MODEL = os.environ.get("VISION_MODEL", os.environ.get("LLM_MODEL", "google/gemini-2.0-flash-exp:free"))

BBOX_PROMPT = """Detect objects in this image. Respond ONLY with a JSON array of objects,
each: {"label": "name", "xmin": 0, "ymin": 0, "xmax": 1000, "ymax": 1000}.
Coordinates are normalised on a 0-1000 scale."""


def normalize_bbox(width, height, bbox):
    return [bbox[0] * width / 1000, bbox[1] * height / 1000, bbox[2] * width / 1000, bbox[3] * height / 1000]


def _parse_json(text):
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


async def send_bounding_box(update, context):
    image = await content_fetcher.get_image_pillow(update.message.photo[-1], context)
    width, height = image.size
    while width > 1000 and height > 1000:
        width = int(width / 2)
        height = int(height / 2)
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    resp = httpx.post(
        f"{VISION_BASE_URL}/chat/completions",
        json={
            "model": VISION_MODEL,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": BBOX_PROMPT + " " + str(update.message.caption or "")},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]}],
        },
        headers={"Authorization": f"Bearer {VISION_API_KEY}"},
        timeout=120,
    )
    resp.raise_for_status()
    objects = _parse_json(resp.json()["choices"][0]["message"]["content"])

    for obj in objects:
        bbox = [obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]]
        normalized_bbox = normalize_bbox(width, height, bbox)
        draw.rectangle(normalized_bbox, outline="red", width=5)
        draw.text((normalized_bbox[0], normalized_bbox[1]), obj["label"], fill="yellow")

    out = io.BytesIO()
    image.save(out, format="PNG")
    out.seek(0)
    await context.bot.send_photo(chat_id=update.message.chat.id, photo=out)
    return
