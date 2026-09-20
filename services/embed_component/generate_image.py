"""AI image generation via OpenRouter (chat completions with modalities)."""

import os
import io
import base64
import httpx
from dotenv import load_dotenv

from utils import config
from services.chatbot import memory, gemini

load_dotenv()

IMAGE_BASE_URL = os.environ.get("IMAGE_BASE_URL", os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"))
IMAGE_API_KEY = os.environ.get("IMAGE_API_KEY", os.environ.get("LLM_API_KEY", ""))
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "google/gemini-2.5-flash-image")

trigger_words = ["gambarkan", "gambarin", "editin"]

generate_image_prompt = f"""
Kamu adalah gadis yang sangat bersahabat dan loyal bernama {config.BOT_NAME}.
Kamu adalah pembuat image prompt.
Responlah hanya image prompt yang singkat dan jelas dalam bahasa inggris.
Fokuskan image prompt pada permintaan terakhir.
"""


def _strip_names(text):
    return text.replace("safi", "").replace("saf", "").replace("fi", "")


async def main(update, context):
    if not IMAGE_BASE_URL or not IMAGE_MODEL:
        await context.bot.send_message(chat_id=update.message.chat.id, text="Maaf, fitur generate gambar belum tersedia di mode ini 😔")
        return

    if "gambarkan" in str(update.message.text).lower():
        image_prompt = _strip_names(str(update.message.text).lower())
    else:
        # Derive a concise English image prompt from chat history.
        history = memory.get_chat_history(str(update.message.chat.id))
        result = gemini.generate_content(generate_image_prompt + "\n\n" + str(history))
        image_prompt = _strip_names(result.text.lower()) if result else _strip_names(str(update.message.text).lower())
        await context.bot.send_message(chat_id=update.message.chat.id, text=image_prompt)

    try:
        resp = httpx.post(
            f"{IMAGE_BASE_URL}/chat/completions",
            json={
                "model": IMAGE_MODEL,
                "messages": [{"role": "user", "content": image_prompt}],
                "modalities": ["image", "text"],
            },
            headers={"Authorization": f"Bearer {IMAGE_API_KEY}"},
            timeout=120,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]

        if msg.get("images"):
            image_url = msg["images"][0]["image_url"]["url"]
            b64_data = image_url.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
            caption = msg.get("content") or "berikut request gambarmu!😊"
            with io.BytesIO(img_bytes) as file:
                await context.bot.send_photo(chat_id=update.message.chat.id, photo=file, caption=caption)
            memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {caption}")
        else:
            warning_message = "Waduh maaf, nggak bisa generate gambar kamu nih😔"
            await context.bot.send_message(chat_id=update.message.chat.id, text=warning_message)
            memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {warning_message}")
    except Exception:
        warning_message = "Waduh maaf, nggak bisa generate gambar kamu nih😔"
        await context.bot.send_message(chat_id=update.message.chat.id, text=warning_message)
        memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {warning_message}")
    return
