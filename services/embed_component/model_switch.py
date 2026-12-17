"""/model command: admin-gated menu to switch the chat LLM (persisted in SQLite).

Presents an inline keyboard of curated models (see gemini.MODEL_CHOICES) plus a
reset-to-default button, and also supports ``/model <model_id>`` or
``/model reset``. The switch is process-global and persisted across restarts.
"""

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from services.chatbot import gemini
from services.embed_component import memory_cmds

# Prefix used to namespace this skill's callback_data.
CALLBACK_PREFIX = "setmodel:"
_RESET_TOKEN = "__reset__"


def _build_keyboard():
    """One button per model choice plus a reset button; current model is marked."""
    current = gemini.get_model()
    rows = []
    for label, model_id in gemini.MODEL_CHOICES:
        mark = "✅ " if model_id == current else ""
        rows.append([InlineKeyboardButton(f"{mark}{label}", callback_data=f"{CALLBACK_PREFIX}{model_id}")])
    rows.append([InlineKeyboardButton("↩️ Reset ke default", callback_data=f"{CALLBACK_PREFIX}{_RESET_TOKEN}")])
    return InlineKeyboardMarkup(rows)


async def main(update, context):
    """Handle the /model command: show picker, or set/reset via args (admin-gated)."""
    if not await memory_cmds._is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return

    args = getattr(context, "args", None) or []
    if args:
        arg = " ".join(args).strip()
        if arg.lower() == "reset":
            active = gemini.reset_model()
            await update.message.reply_text(
                f"Model dikembalikan ke default: *{gemini.get_model_label(active)}* ↩️",
                parse_mode="Markdown",
            )
            return
        known = gemini.set_model(arg)
        label = gemini.get_model_label(arg)
        if known:
            text = f"Oke! Sekarang aku pakai model *{label}* ya 😊"
        else:
            text = f"Model *{arg}* nggak ada di daftar, tapi tetap aku set kok."
        await update.message.reply_text(text, parse_mode="Markdown")
        return

    current_label = gemini.get_model_label()
    text = f"Model saat ini: *{current_label}*\n\nPilih model yang mau dipakai:"
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text=text,
        parse_mode="Markdown",
        reply_markup=_build_keyboard(),
    )


async def handle_callback(update, context):
    """Handle taps on the model picker inline keyboard (admin-gated)."""
    query = update.callback_query
    if not await memory_cmds._is_admin(update, context):
        await query.answer("Hanya admin yang bisa mengganti model 🔒", show_alert=True)
        return
    await query.answer()

    model_id = query.data[len(CALLBACK_PREFIX):]
    if model_id == _RESET_TOKEN:
        active = gemini.reset_model()
        text = f"Model dikembalikan ke default: *{gemini.get_model_label(active)}* ↩️"
    else:
        known = gemini.set_model(model_id)
        label = gemini.get_model_label(model_id)
        if known:
            text = f"Oke! Sekarang aku pakai model *{label}* ya 😊"
        else:
            text = f"Model *{model_id}* nggak ada di daftar, tapi tetap aku set kok."

    try:
        # Refresh the keyboard so the check mark moves to the new model.
        await query.edit_message_text(
            text=f"{text}\n\nMau ganti lagi? Pilih di bawah:",
            parse_mode="Markdown",
            reply_markup=_build_keyboard(),
        )
    except Exception:
        # Editing can fail (e.g. identical content); fall back to a new message.
        await context.bot.send_message(chat_id=query.message.chat.id, text=text, parse_mode="Markdown")
