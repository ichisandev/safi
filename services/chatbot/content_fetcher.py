from io import BytesIO
import base64
import os

import httpx
from PIL import Image


async def get_file_bytes(file_id: str, context) -> bytes:
    """Download a Telegram file by ``file_id`` and return raw bytes."""
    file = await context.bot.get_file(file_id)
    byte_stream = BytesIO()
    await file.download_to_memory(out=byte_stream)
    return byte_stream.getvalue()


async def get_file_base64(file_id: str, context) -> str:
    """Download a Telegram file by ``file_id`` and return base64-encoded bytes."""
    return base64.b64encode(await get_file_bytes(file_id, context)).decode("utf-8")


async def get_image_base64(photo, context):
    return await get_file_base64(photo.file_id, context)


async def get_image_pillow(photo, context):
    file = await context.bot.get_file(photo.file_id)
    byte_stream = BytesIO()
    await file.download_to_memory(out=byte_stream)
    byte_stream.seek(0)
    image_data = Image.open(byte_stream)
    return image_data


def describe_image_base64(b64_data: str, question: str = "Describe this image in detail") -> str:
    """Describe or answer a question about a base64-encoded image via the configured vision model."""
    base_url = os.environ.get(
        "VISION_BASE_URL",
        os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    ).rstrip("/")
    api_key = os.environ.get("VISION_API_KEY", os.environ.get("LLM_API_KEY", ""))
    model = os.environ.get("VISION_MODEL", os.environ.get("LLM_MODEL", ""))
    resp = httpx.post(
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question or "Describe this image in detail"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}},
            ]}],
        },
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
