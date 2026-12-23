import asyncio
from collections import deque
import io
import os
import textwrap
import time

from telegram.error import BadRequest, TelegramError

from utils import config
from utils.logger import logger
from memory import store
from . import brain, content_fetcher, gemini, media, tools, video

_CHUNK_WIDTH = 4000  # Telegram caps messages at 4096 chars
_STREAM_EDIT_INTERVAL = 1.0  # seconds between progressive streaming edits
PASSIVE_FACT_EXTRACTION = os.environ.get("PASSIVE_FACT_EXTRACTION", "1").strip().lower() not in ("0", "false", "no")
_NAME_PREFIXES = tuple(f"{n}:" for n in {config.BOT_NAME, config.BOT_NAME.capitalize(), "safi", "Safi"})


def strip_name_prefix(text: str) -> str:
    text = text.lstrip()
    for p in _NAME_PREFIXES:
        if text.startswith(p):
            return text[len(p):].lstrip()
    return text


def chunk_text(text, width=_CHUNK_WIDTH):
    """Split ``text`` into Telegram-sized chunks, preferring paragraph/line breaks
    and cleanly closing/reopening fenced code blocks across chunk boundaries.
    """
    if not text or len(text) <= width:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= width:
            chunks.append(remaining)
            break

        has_fence = "```" in remaining[:width]
        limit = max(1, width - 4) if has_fence else width
        window = remaining[:limit]

        cut = window.rfind("\n\n")
        if cut >= limit // 2:
            cut += 2
        else:
            nl = window.rfind("\n")
            if nl > 0:
                cut = nl + 1
            else:
                sp = window.rfind(" ")
                cut = (sp + 1) if sp > 0 else limit

        piece = remaining[:cut]
        rest = remaining[cut:]

        open_fence: str | None = None
        if has_fence:
            for line in piece.splitlines():
                stripped = line.strip()
                if stripped.startswith("```"):
                    if open_fence is None:
                        open_fence = stripped[:32]
                    else:
                        open_fence = None

        if open_fence is not None and rest:
            piece = piece.rstrip("\n") + "\n```"
            remaining = f"{open_fence}\n" + rest.lstrip("\n")
        else:
            remaining = rest

        chunks.append(piece)

    return chunks or [text]


async def _photo_of(message):
    """The photo (or image document) in the message, or in the message it replies to."""
    if message.photo:
        return message.photo[-1]
    doc = getattr(message, "document", None)
    if doc is not None and media.classify_attachment(
        getattr(doc, "file_name", ""), getattr(doc, "mime_type", None)
    ) == "image":
        return doc
    reply = message.reply_to_message
    if reply and reply.photo:
        return reply.photo[-1]
    if reply:
        rdoc = getattr(reply, "document", None)
        if rdoc is not None and media.classify_attachment(
            getattr(rdoc, "file_name", ""), getattr(rdoc, "mime_type", None)
        ) == "image":
            return rdoc
    return None


def _video_of(message):
    """Return ``(media_obj, filename)`` for a video/video_note/animation/video-document on message or reply."""
    def _from_msg(m):
        if m is None:
            return None
        v = getattr(m, "video", None)
        if v is not None:
            return v, getattr(v, "file_name", None) or "video.mp4"
        vn = getattr(m, "video_note", None)
        if vn is not None:
            return vn, "video_note.mp4"
        an = getattr(m, "animation", None)
        if an is not None:
            return an, getattr(an, "file_name", None) or "animation.mp4"
        doc = getattr(m, "document", None)
        if doc is not None and media.classify_attachment(
            getattr(doc, "file_name", ""), getattr(doc, "mime_type", None)
        ) == "video":
            return doc, getattr(doc, "file_name", None) or "video.mp4"
        return None

    return _from_msg(message) or _from_msg(getattr(message, "reply_to_message", None))


async def _attachment_context(message, context, *, question: str | None = None) -> str | None:
    """Analyze video, transcribe voice/audio, or extract text from a document attachment."""
    vid_pair = _video_of(message)
    if vid_pair is not None:
        vobj, fname = vid_pair
        fsize = getattr(vobj, "file_size", None)
        max_b = video._max_video_bytes()
        if isinstance(fsize, int) and fsize > max_b:
            return (
                f"### Video dari pengguna ({fname})\n"
                f"Ukuran file ({fsize / (1024 * 1024):.1f} MB) melebihi batas download Telegram Bot API ({max_b // (1024 * 1024)} MB)."
            )
        try:
            await context.bot.send_chat_action(chat_id=message.chat.id, action="typing")
            raw = await content_fetcher.get_file_bytes(vobj.file_id, context)
            analysis = await asyncio.to_thread(
                video.analyze_video,
                raw,
                question=question,
                filename=fname,
                cache_key=getattr(vobj, "file_unique_id", None) or vobj.file_id,
            )
            return f"### Analisis video yang dikirim pengguna ({fname})\n{analysis}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed processing Telegram video: %s", exc)
            return f"### Video dari pengguna ({fname})\nGagal memproses video: {exc}"

    voice = getattr(message, "voice", None) or getattr(message, "audio", None)
    if voice is not None:
        try:
            tg_file = await context.bot.get_file(voice.file_id)
            raw = bytes(await tg_file.download_as_bytearray())
            fname = getattr(voice, "file_name", None) or "voice.ogg"
            transcript = await asyncio.to_thread(media.transcribe_audio, raw, fname)
            if transcript:
                return f"### Transkrip pesan suara pengguna ({fname})\n{transcript}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed processing Telegram audio: %s", exc)
        return None

    doc = getattr(message, "document", None)
    if doc is not None:
        fname = getattr(doc, "file_name", None) or "file.txt"
        mime = getattr(doc, "mime_type", None)
        kind = media.classify_attachment(fname, mime)
        if kind == "document":
            try:
                tg_file = await context.bot.get_file(doc.file_id)
                raw = bytes(await tg_file.download_as_bytearray())
                doc_text = await asyncio.to_thread(media.extract_document_text, raw, fname)
                if doc_text:
                    return f"### Isi dokumen yang dikirim pengguna ({fname})\n{doc_text}"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed processing Telegram document: %s", exc)
    return None


def _reply_context(message) -> str | None:
    reply = getattr(message, "reply_to_message", None)
    if not reply:
        return None
    text = (getattr(reply, "text", None) or getattr(reply, "caption", None) or "").strip()
    if not text:
        return None
    author = getattr(getattr(reply, "from_user", None), "first_name", None) or "Seseorang"
    return f"### Pesan yang dibalas pengguna\n{author}: {text}"


async def _learn(user_id, guild_id, text, channel_id):
    try:
        await asyncio.to_thread(brain.extract_facts, user_id, guild_id, text, channel_id=channel_id)
        await asyncio.to_thread(brain.maybe_compact, channel_id)
    except Exception as e:
        logger.error("Background learn failed: %s", e)


async def passive_learn(user_id, guild_id, text, channel_id):
    """Background compaction + optional gated fact extraction for non-engaged messages."""
    try:
        if PASSIVE_FACT_EXTRACTION:
            await asyncio.to_thread(brain.extract_facts, user_id, guild_id, text, channel_id=channel_id)
        if store.unsummarized_count(channel_id) >= config.SUMMARY_THRESHOLD:
            await asyncio.to_thread(brain.maybe_compact, channel_id)
    except Exception as e:
        logger.error("Passive learn failed: %s", e)


async def _reply(message, context, text):
    """Reply to ``message``; if it was deleted meanwhile, send a plain message instead.
    Returns the sent message."""
    try:
        return await message.reply_text(text)
    except BadRequest as e:
        logger.info("Reply failed (%s); sending without reply", e)
        return await context.bot.send_message(chat_id=message.chat.id, text=text)


async def _run_status(message, context, steps, status):
    """Consume step lines and streaming deltas from ``steps`` until ``None``;
    post the status message on the first event and edit it on later ones."""
    lines = []
    last_edit = 0.0
    last_rendered = ""
    while True:
        item = await steps.get()
        if item is None:
            return
        if isinstance(item, tuple) and len(item) == 2:
            kind, payload = item
        else:
            kind, payload = "step", item

        if kind == "step":
            lines.extend(payload)
            text = tools.status_text(lines)
            force = True
        elif kind == "delta":
            preview = strip_name_prefix(payload)
            if not preview or len(preview) < 12:
                continue
            text = (preview[: _CHUNK_WIDTH - 2] + " ▌") if len(preview) > _CHUNK_WIDTH - 2 else (preview + " ▌")
            force = False
        else:
            continue

        now = time.monotonic()
        if not force and (now - last_edit) < _STREAM_EDIT_INTERVAL:
            continue
        if text == last_rendered:
            continue

        try:
            if status["msg"] is None:
                status["msg"] = await _reply(message, context, text)
            else:
                await status["msg"].edit_text(text)
            last_edit = now
            last_rendered = text
            if force:
                # Sending a message clears Telegram's typing indicator; restore it.
                await context.bot.send_chat_action(chat_id=message.chat.id, action="typing")
        except TelegramError as e:
            logger.info("Status update failed: %s", e)


_SENT_BOT_MSGS: dict[str, deque[int]] = {}


def _track_sent_message(chat_id, sent_msg) -> None:
    mid = getattr(sent_msg, "message_id", None)
    if mid is None:
        return
    dq = _SENT_BOT_MSGS.setdefault(str(chat_id), deque(maxlen=25))
    if not dq or dq[-1] != mid:
        dq.append(int(mid))


async def _delete_own_messages(message, context, chat_id: str, *, count: int = 1, target: str = "auto") -> int:
    """Delete Safi's own replied message or last ``count`` tracked bot messages before ``message``."""
    bot_id = getattr(context.bot, "id", None)
    cur_mid = getattr(message, "message_id", None)

    if target in ("auto", "replied"):
        rep = getattr(message, "reply_to_message", None)
        rep_from = getattr(rep, "from_user", None)
        if rep is not None and rep_from is not None and (
            (bot_id is not None and rep_from.id == bot_id) or getattr(rep_from, "is_bot", False)
        ):
            try:
                await context.bot.delete_message(chat_id=message.chat.id, message_id=rep.message_id)
                dq = _SENT_BOT_MSGS.get(str(chat_id))
                if dq and rep.message_id in dq:
                    dq.remove(rep.message_id)
                return 1
            except TelegramError as exc:
                logger.warning("Failed deleting replied Telegram bot message: %s", exc)
                return 0
        if target == "replied":
            return 0

    dq = _SENT_BOT_MSGS.get(str(chat_id))
    if not dq:
        return 0
    limit = max(1, min(int(count), 5))
    candidates = [m for m in reversed(dq) if cur_mid is None or m < cur_mid][:limit]
    deleted = 0
    for mid in candidates:
        try:
            await context.bot.delete_message(chat_id=message.chat.id, message_id=mid)
            deleted += 1
        except TelegramError as exc:
            logger.warning("Failed deleting Telegram bot message %s: %s", mid, exc)
        try:
            dq.remove(mid)
        except ValueError:
            pass
    return deleted


async def _finish(message, context, status_msg, text):
    """Turn the status message into ``text``, or reply normally if there is none
    or the edit fails."""
    if status_msg is not None:
        try:
            await status_msg.edit_text(text)
            return status_msg
        except TelegramError as e:
            logger.info("Status edit failed (%s); sending a new message", e)
    return await _reply(message, context, text)


async def _execute_pending_actions(message, context, actions: list[dict], chat_id: str, guild_id) -> None:
    for act in actions:
        kind = act.get("type")
        try:
            if kind == "poll":
                sent = await context.bot.send_poll(
                    chat_id=message.chat.id,
                    question=act["question"],
                    options=act["options"],
                    is_anonymous=False,
                )
                _track_sent_message(chat_id, sent)
                store.store_message(
                    chat_id, "assistant",
                    f"*sending poll, question={act['question']}, options={act['options']}",
                    guild_id=guild_id,
                )
            elif kind == "image" and act.get("bytes"):
                caption = act.get("caption") or "berikut request gambarmu!😊"
                with io.BytesIO(act["bytes"]) as buf:
                    sent = await context.bot.send_photo(chat_id=message.chat.id, photo=buf, caption=caption[:1024])
                _track_sent_message(chat_id, sent)
                store.store_message(chat_id, "assistant", caption, guild_id=guild_id)
            elif kind == "file" and act.get("bytes"):
                fname = act.get("filename") or "output.txt"
                buf = io.BytesIO(act["bytes"])
                buf.name = fname
                sent = await context.bot.send_document(
                    chat_id=message.chat.id,
                    document=buf,
                    caption=f"📄 {fname}",
                )
                _track_sent_message(chat_id, sent)
                store.store_message(chat_id, "assistant", f"*sent file {fname}", guild_id=guild_id)
            elif kind == "delete_bot_messages":
                await _delete_own_messages(
                    message,
                    context,
                    chat_id,
                    count=int(act.get("count") or 1),
                    target=str(act.get("target") or "auto"),
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed executing pending action %s: %s", kind, exc)


async def main(update, context):
    message = update.message
    chat_id = str(message.chat.id)
    guild_id = None if message.chat.type == "private" else chat_id
    user_id = str(message.from_user.id)
    user_text = message.text or message.caption or ""

    extra_parts = []
    att_ctx = await _attachment_context(message, context, question=user_text or None)
    if att_ctx:
        extra_parts.append(att_ctx)
    rep_ctx = _reply_context(message)
    if rep_ctx:
        extra_parts.append(rep_ctx)
    extra_context = "\n\n".join(extra_parts) if extra_parts else None

    messages = brain.build_messages(
        channel_id=chat_id, guild_id=guild_id, user_id=user_id,
        current_text=user_text, extra_context=extra_context,
    )

    photo = await _photo_of(message)
    if photo is not None:
        b64 = await content_fetcher.get_image_base64(photo, context)
        messages[-1] = {"role": "user", "content": [
            {"type": "text", "text": messages[-1]["content"]},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}

    await context.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    # Each tool round is shown live in a status message that becomes the reply.
    loop = asyncio.get_running_loop()
    steps: asyncio.Queue = asyncio.Queue()
    status: dict = {"msg": None}
    pending_actions: list[dict] = []

    def on_step(reasoning, tool_calls):
        loop.call_soon_threadsafe(steps.put_nowait, ("step", tools.status_lines(reasoning, tool_calls)))

    def on_delta(accumulated_text):
        loop.call_soon_threadsafe(steps.put_nowait, ("delta", accumulated_text))

    def fetch_image_b64(file_id: str) -> str:
        fut = asyncio.run_coroutine_threadsafe(
            content_fetcher.get_file_base64(file_id, context), loop
        )
        return fut.result(timeout=15)

    def fetch_video_bytes(file_id: str) -> bytes:
        fut = asyncio.run_coroutine_threadsafe(
            content_fetcher.get_file_bytes(file_id, context), loop
        )
        return fut.result(timeout=45)

    caller_is_admin = str(user_id) in {str(i) for i in config.ADMIN_IDS}
    if not caller_is_admin and guild_id is not None:
        try:
            member = await context.bot.get_chat_member(message.chat.id, message.from_user.id)
            caller_is_admin = getattr(member, "status", "") in ("administrator", "creator")
        except Exception:  # noqa: BLE001
            caller_is_admin = False

    status_task = asyncio.create_task(_run_status(message, context, steps, status))
    try:
        result = await asyncio.to_thread(
            tools.generate_with_tools, messages,
            guild_id=guild_id, caller_user_id=user_id, channel_id=chat_id,
            author=message.from_user.first_name, on_step=on_step,
            on_delta=on_delta,
            pending_actions=pending_actions,
            fetch_image_b64=fetch_image_b64,
            fetch_video_bytes=fetch_video_bytes,
            is_admin=caller_is_admin,
        )
    finally:
        steps.put_nowait(None)
        await status_task
    if result is None and not pending_actions:
        await _finish(message, context, status["msg"], "Maaf yaa, aku lagi nggak bisa jawab sekarang 😔")
        return

    sent_reply_msgs = []
    if result:
        reply = strip_name_prefix(result)
        first, *rest = chunk_text(reply)
        sent_first = await _finish(message, context, status["msg"], first)
        if sent_first is not None:
            sent_reply_msgs.append(sent_first)
        for part in rest:
            sent_reply_msgs.append(await context.bot.send_message(chat_id=message.chat.id, text=part))
        store.store_message(chat_id, "assistant", reply, guild_id=guild_id)
    elif status["msg"] is not None:
        try:
            await status["msg"].delete()
        except TelegramError:
            pass

    await _execute_pending_actions(message, context, pending_actions, chat_id, guild_id)
    for sm in sent_reply_msgs:
        _track_sent_message(chat_id, sm)
    asyncio.create_task(_learn(user_id, guild_id, user_text, chat_id))
