"""Poll creation from natural language via OpenRouter (JSON prompt)."""

import json

from ..chatbot import memory, gemini
from utils import config

POLL_PROMPT = """Berdasarkan percakapan berikut, buat poll dalam format JSON:
{"poll_question": "pertanyaan (maks 250 karakter)", "poll_choice": ["pilihan 1", "pilihan 2"]}
Minimal 2 pilihan, maksimal 10. Respond HANYA dengan JSON, tanpa teks lain.

Percakapan:
"""


def _parse_json(text):
    cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(cleaned)


async def main(update, context):
    history = memory.get_chat_history(str(update.message.chat.id))
    prompt = POLL_PROMPT + str(history)

    result = gemini.generate_content(prompt)
    if result is None:
        await context.bot.send_message(chat_id=update.message.chat.id, text="Maaf, gagal membuat poll 😔")
        return

    try:
        data = _parse_json(result.text)
        question = data["poll_question"]
        options = data["poll_choice"]
    except (json.JSONDecodeError, KeyError):
        await context.bot.send_message(chat_id=update.message.chat.id, text="Maaf, gagal membuat poll 😔")
        return

    await context.bot.send_poll(
        chat_id=update.message.chat.id,
        question=question,
        options=options,
        is_anonymous=False,
    )
    memory.store_message(
        chatroom_id=str(update.message.chat.id),
        message=f"{config.BOT_NAME}: *sending poll, question={question}, options={options}",
    )
    return
