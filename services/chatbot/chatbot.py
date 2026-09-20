import re
import textwrap

from utils import config

from . import memory, gemini, content_fetcher
from ..agents import link_reader


async def get_image_prompt(photo, text, context):
    image_base_64 = await content_fetcher.get_image_base64(photo, context)
    prompt = [
        {"mime_type": "image/jpeg", "data": image_base_64},
        str(text) if text is not None else "Jelaskan gambar ini",
    ]
    return prompt


def get_link_prompt(message):
    links = re.findall(r"https://[^\s\"'>]+", str(message.text))
    images = [link_reader.get_link_ss(link) for link in links]
    prompt = [{"mime_type": "image/jpeg", "data": image} for image in images]
    prompt.append(message.text)
    return prompt


async def main(update, context):
    if update.message.photo:
        prompt = await get_image_prompt(update.message.photo[-1], update.message.caption, context)
    elif update.message.reply_to_message:
        try:
            prompt = await get_image_prompt(update.message.reply_to_message.photo[-1], update.message.text, context)
        except Exception:
            prompt = memory.get_chat_history(str(update.message.chat.id))
    else:
        prompt = memory.get_chat_history(str(update.message.chat.id))

    result = gemini.generate_content(prompt)
    if result is None:
        warning = "Maaf yaa, aku lagi nggak bisa jawab sekarang 😔"
        await context.bot.send_message(chat_id=update.message.chat.id, text=warning)
        memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {warning}")
        return

    result_filtered = result.text.replace("safi: ", "").replace("Safi: ", "")
    for response_part in textwrap.wrap(result_filtered, 1999, expand_tabs=False, replace_whitespace=False, drop_whitespace=False):
        memory.store_message(chatroom_id=str(update.message.chat.id), message=f"{config.BOT_NAME}: {response_part}")
        await context.bot.send_message(chat_id=update.message.chat.id, text=response_part)
    return
