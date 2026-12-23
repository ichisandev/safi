from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, CallbackQueryHandler, ContextTypes, filters
import datetime
import os
from dotenv import load_dotenv
from routers import main_router
from services.chatbot import embeddings, gemini, media
from services.embed_component import model_switch, memory_cmds
from memory import store

load_dotenv()

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

# Start command handler
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Haloo, aku Safi. Kamu bisa panggil aku dengan memanggil 'safi', 'saf', atau, 'fi'. Senang berkenalan denganmu! 😊")

# /model command handler: show the model picker menu
async def model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await model_switch.main(update, context)

# message handler
async def response(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await main_router.route(update, context)

async def _daily_maintenance(ctx):
    store.prune_messages()
    store.backup_db()
    if embeddings.is_enabled():
        embeddings.backfill_missing_embeddings()


async def _on_shutdown(app):
    gemini.close_client()
    embeddings.close_client()
    media.close_client()
    store.close()


def main():
    store.init()
    gemini.load_persisted_model()
    app = ApplicationBuilder().token(BOT_TOKEN).post_shutdown(_on_shutdown).build()
    for name in (
        "persona", "remember", "forget", "memory", "reminders", "cancel_reminder",
        "tldr", "channel", "nickname", "briefing", "birthday", "lore", "feedback", "stats", "tasks",
    ):
        app.add_handler(CommandHandler(name, getattr(memory_cmds, name)))
    app.add_handler(CommandHandler("timezone", memory_cmds.timezone_cmd))

    app.job_queue.run_repeating(memory_cmds.deliver_reminders, interval=30, first=10)
    app.job_queue.run_repeating(memory_cmds.deliver_schedules, interval=60, first=20)
    app.job_queue.run_daily(_daily_maintenance, time=datetime.time(3, 0))

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("model", model))
    app.add_handler(CallbackQueryHandler(model_switch.handle_callback, pattern=f"^{model_switch.CALLBACK_PREFIX}"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, response))
    app.add_handler(MessageHandler(filters.PHOTO, response))
    app.add_handler(
        MessageHandler(
            filters.VOICE | filters.AUDIO | filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION | filters.Document.ALL,
            response,
        )
    )

    app.run_polling()

if __name__ == '__main__':
    main()
