import asyncio
import re
import time
import traceback

from utils import config, metrics
from utils.logger import logger
from memory import store
from services.chatbot import chatbot, media, regex
from services.embed_component import bill_note

COOLDOWN_SECONDS = 3.0
_last_answered: dict[int, float] = {}


def should_respond(last_ts, now, cooldown=COOLDOWN_SECONDS) -> bool:
    """Return True if a user may be answered now, given their last-answered
    timestamp (``None`` if never) and the current monotonic ``now``."""
    if last_ts is None:
        return True
    return (now - last_ts) >= cooldown


def should_engage(
    content: str,
    *,
    is_private: bool = False,
    is_mentioned: bool = False,
    is_reply_to_bot: bool = False,
    channel_mode: str = "normal",
    nicknames=None,
    triggers=None,
) -> bool:
    """Pure trigger decision: decide whether Safi should reply to a Telegram message."""
    if channel_mode == "muted":
        return False
    if channel_mode == "active":
        return True
    if is_private:
        return True
    active = store.DEFAULT_CHANNEL_TRIGGERS if triggers is None else {str(t).lower() for t in triggers}
    if "mention" in active and is_mentioned:
        return True
    if "reply" in active and is_reply_to_bot:
        return True
    if "regex" in active and re.search(regex.get_regex(nicknames), (content or "").lower()):
        return True
    return False


def _is_bot_mentioned(msg, bot_username: str | None) -> bool:
    if not bot_username:
        return False
    text = (msg.text or msg.caption or "").lower()
    return bool(re.search(rf"(?<!\w)@{re.escape(bot_username.lower())}(?!\w)", text))


def _is_reply_to_bot(msg, bot_id) -> bool:
    reply = getattr(msg, "reply_to_message", None)
    if not reply or not bot_id:
        return False
    from_user = getattr(reply, "from_user", None)
    return bool(from_user and getattr(from_user, "id", None) == bot_id)


async def route(update, context):
    msg = update.message
    chat_id = str(msg.chat.id)
    guild_id = None if msg.chat.type == "private" else chat_id
    username = " ".join(p for p in (msg.from_user.first_name, msg.from_user.last_name) if p)
    user_message = msg.text or ""
    if msg.photo:
        photo = msg.photo[-1]
        iid = store.store_image(
            chat_id,
            photo.file_id,
            guild_id=guild_id,
            message_id=str(getattr(msg, "message_id", "")) or None,
            user_id=str(msg.from_user.id),
            author=username,
            filename="photo.jpg",
            caption=(msg.caption or "").strip() or None,
        )
        user_message = f"[gambar #{iid}]" + (f" {msg.caption}" if msg.caption else "")
    elif getattr(msg, "video", None) or getattr(msg, "video_note", None) or getattr(msg, "animation", None):
        vobj = getattr(msg, "video", None) or getattr(msg, "video_note", None) or getattr(msg, "animation", None)
        fname = getattr(vobj, "file_name", None) or (
            "video_note.mp4" if getattr(msg, "video_note", None) else
            "animation.mp4" if getattr(msg, "animation", None) else "video.mp4"
        )
        vid = store.store_video(
            chat_id,
            vobj.file_id,
            guild_id=guild_id,
            message_id=str(getattr(msg, "message_id", "")) or None,
            user_id=str(msg.from_user.id),
            author=username,
            filename=fname,
            caption=(msg.caption or "").strip() or None,
            duration=getattr(vobj, "duration", None),
        )
        user_message = f"[video #{vid}: {fname}]" + (f" {msg.caption}" if msg.caption else "")
    elif getattr(msg, "voice", None) or getattr(msg, "audio", None):
        user_message = "*mengirim pesan suara*" + (f" {msg.caption}" if msg.caption else "")
    elif getattr(msg, "document", None):
        fname = getattr(msg.document, "file_name", "dokumen")
        mime = getattr(msg.document, "mime_type", None)
        kind = media.classify_attachment(fname, mime)
        if kind == "image":
            iid = store.store_image(
                chat_id,
                msg.document.file_id,
                guild_id=guild_id,
                message_id=str(getattr(msg, "message_id", "")) or None,
                user_id=str(msg.from_user.id),
                author=username,
                filename=fname,
                caption=(msg.caption or "").strip() or None,
            )
            user_message = f"[gambar #{iid}: {fname}]" + (f" {msg.caption}" if msg.caption else "")
        elif kind == "video":
            vid = store.store_video(
                chat_id,
                msg.document.file_id,
                guild_id=guild_id,
                message_id=str(getattr(msg, "message_id", "")) or None,
                user_id=str(msg.from_user.id),
                author=username,
                filename=fname,
                caption=(msg.caption or "").strip() or None,
            )
            user_message = f"[video #{vid}: {fname}]" + (f" {msg.caption}" if msg.caption else "")
        else:
            user_message = f"*mengirim dokumen ({fname})*" + (f" {msg.caption}" if msg.caption else "")

    store.store_message(
        chat_id, "user", user_message,
        guild_id=guild_id, user_id=str(msg.from_user.id), author=username,
    )
    logger.info("%s [%s]: %s", username, chat_id, user_message)

    lowered = user_message.lower()
    if lowered == f"{config.BOT_NAME} reset":
        store.clear_channel(chat_id)
        await context.bot.send_message(chat_id=msg.chat.id, text="Riwayat chat ini sudah direset (fakta tentang kamu tetap kuingat).")
        return

    bot_user = getattr(context, "bot", None)
    bot_id = getattr(bot_user, "id", None)
    bot_username = getattr(bot_user, "username", None)
    channel_mode = store.get_channel_mode(chat_id)
    channel_triggers = store.get_channel_triggers(chat_id)
    nicknames = store.get_nicknames(guild_id) if guild_id is not None else None

    if not should_engage(
        user_message,
        is_private=(guild_id is None),
        is_mentioned=_is_bot_mentioned(msg, bot_username),
        is_reply_to_bot=_is_reply_to_bot(msg, bot_id),
        channel_mode=channel_mode,
        nicknames=nicknames,
        triggers=channel_triggers,
    ):
        if channel_mode != "muted":
            raw_text = msg.text or msg.caption or ""
            asyncio.create_task(
                chatbot.passive_learn(str(msg.from_user.id), guild_id, raw_text, chat_id)
            )
        return

    # Per-user cooldown: silently drop rapid repeats.
    now = time.monotonic()
    uid = msg.from_user.id
    if not should_respond(_last_answered.get(uid), now):
        return
    _last_answered[uid] = now

    try:
        if any(w in lowered for w in bill_note.trigger_words):
            await bill_note.main(update, context)
        else:
            await chatbot.main(update, context)
    except Exception:
        metrics.record_event("chat_error")
        logger.error("Routing error: %s", traceback.format_exc())
        await context.bot.send_message(chat_id=msg.chat.id, text="Maaf, terjadi kesalahan 😔")
