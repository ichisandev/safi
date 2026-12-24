"""Telegram commands: /persona, /remember, /forget, /memory, /reminders, /cancel_reminder,
/tldr, /timezone, /channel, /nickname, /briefing, /birthday, /lore, /feedback, /stats
+ reminder, briefing, and birthday delivery jobs.
"""

import asyncio
from datetime import datetime, timezone
import io
import json
from zoneinfo import ZoneInfo

from telegram.constants import ChatType

from memory import store
from utils import config, metrics
from utils.logger import logger
from services.chatbot import brain, chatbot, embeddings, scheduler, tools, utilities, websearch
from services.chatbot.tools import format_time


def _scope(update):
    chat = update.effective_chat
    return None if chat.type == ChatType.PRIVATE else str(chat.id)


async def _is_admin(update, context) -> bool:
    user, chat = update.effective_user, update.effective_chat
    if str(user.id) in config.ADMIN_IDS or chat.type == ChatType.PRIVATE:
        return True
    member = await context.bot.get_chat_member(chat.id, user.id)
    return member.status in ("administrator", "creator")


def parse_remember(text):
    """``"suka: sushi"`` -> ("suka", "sushi"); free text -> ("note", text); empty -> None."""
    text = (text or "").strip()
    if not text:
        return None
    predicate, sep, obj = text.partition(":")
    if sep and predicate.strip() and obj.strip():
        return predicate.strip(), obj.strip()
    return "note", text.replace(":", " ").strip() or text


def _fmt_uptime(seconds: int) -> str:
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    mins, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if mins:
        parts.append(f"{mins}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


async def persona(update, context):
    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return
    key = str(update.effective_chat.id)
    args = context.args
    sub = args[0].lower() if args else "show"
    if sub == "set":
        text = " ".join(args[1:]).strip()
        if not text:
            await update.message.reply_text("Pakai: /persona set <teks persona>")
            return
        store.set_persona(key, text, updated_by=update.effective_user.id)
        await update.message.reply_text("Persona chat ini sudah diperbarui ✨")
    elif sub == "reset":
        removed = store.clear_persona(key)
        await update.message.reply_text("Persona dikembalikan ke default." if removed else "Chat ini memang belum punya persona khusus.")
    else:
        await update.message.reply_text(brain.resolve_persona(key)[:4000])


async def remember(update, context):
    parsed = parse_remember(" ".join(context.args))
    if parsed is None:
        await update.message.reply_text("Pakai: /remember suka: sushi (atau teks bebas) 🙏")
        return
    predicate, obj = parsed
    fact_id = store.remember(f"user:{update.effective_user.id}", predicate, obj, guild_id=_scope(update))
    if embeddings.is_enabled():
        asyncio.create_task(asyncio.to_thread(embeddings.embed_fact_if_enabled, fact_id, predicate, obj))
    await update.message.reply_text(f"Oke, aku ingat: {predicate} → {obj} 📝")


async def forget(update, context):
    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return
    # Telegram bots can't resolve usernames to IDs; reply to a message to target another user.
    reply = update.message.reply_to_message
    target = reply.from_user.id if reply else update.effective_user.id
    n = store.forget_subject(f"user:{target}")
    await update.message.reply_text(f"Melupakan {n} fakta 🗑️")


async def memory(update, context):
    uid = update.effective_user.id
    sub = context.args[0].lower() if context.args else "show"
    if sub == "optout":
        store.set_optout(str(uid), True)
        await update.message.reply_text("Oke, aku berhenti menyimpan fakta tentang kamu 🤐")
    elif sub == "optin":
        store.set_optout(str(uid), False)
        await update.message.reply_text("Siap, aku mengingat lagi tentang kamu ✨")
    elif sub == "delete" and len(context.args) == 2 and context.args[1].isdigit():
        ok = store.delete_fact(int(context.args[1]), f"user:{uid}")
        await update.message.reply_text("Fakta dihapus 🗑️" if ok else "Fakta tidak ditemukan atau bukan milikmu.")
    elif sub == "export":
        payload = store.export_user_memory(str(uid))
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        buf = io.BytesIO(raw)
        buf.name = f"memory_{uid}.json"
        await update.message.reply_document(document=buf, caption="Ini salinan data memorimu 📦")
    else:
        facts = store.facts_for(f"user:{uid}")
        if not facts:
            await update.message.reply_text("Aku belum menyimpan fakta apa pun tentang kamu.")
            return
        lines = [f"• [#{f['id']}] {f['predicate']}: {f['object']}" for f in facts]
        await update.message.reply_text(("Yang aku ingat tentang kamu:\n" + "\n".join(lines))[:4000])


async def reminders(update, context):
    uid = str(update.effective_user.id)
    items = store.list_reminders(uid)
    if not items:
        await update.message.reply_text("Kamu tidak punya pengingat yang aktif.")
        return
    tz_name = store.get_timezone(uid)
    lines = []
    for r in items:
        rec = f" (🔁 {r['recurrence']})" if r.get("recurrence") else ""
        lines.append(f"• [#{r['id']}] {r['text']}{rec} — {format_time(r['remind_at'], tz_name)}")
    await update.message.reply_text(("Pengingat aktif:\n" + "\n".join(lines))[:4000])


async def cancel_reminder(update, context):
    if not (context.args and context.args[0].isdigit()):
        await update.message.reply_text("Pakai: /cancel_reminder <id>")
        return
    ok = store.delete_reminder(int(context.args[0]), str(update.effective_user.id))
    await update.message.reply_text("Pengingat dibatalkan 🗑️" if ok else "Pengingat tidak ditemukan atau bukan milikmu.")


async def tldr(update, context):
    limit = 50
    hours = None
    if context.args:
        arg = context.args[0].lower().strip()
        if arg.endswith("h") and arg[:-1].replace(".", "", 1).isdigit():
            hours = float(arg[:-1])
        elif arg.isdigit():
            limit = max(5, min(int(arg), 200))
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    summary = await asyncio.to_thread(
        brain.summarize_catchup, str(update.effective_chat.id), limit=limit, hours=hours
    )
    if not summary:
        await update.message.reply_text("Belum ada obrolan yang cukup untuk diringkas di chat ini.")
        return
    await update.message.reply_text(f"📋 TL;DR Chat\n{summary}"[:4000])


async def timezone_cmd(update, context):
    uid = str(update.effective_user.id)
    if not context.args:
        cur = store.get_timezone(uid)
        await update.message.reply_text(f"Zona waktu kamu: {cur} ({utilities.world_clock(cur)})")
        return
    tz_raw = " ".join(context.args).strip()
    resolved = utilities.resolve_timezone(tz_raw)
    if not resolved:
        await update.message.reply_text("Zona waktu tidak dikenal. Contoh: WIB, WITA, WIT, Asia/Jakarta, Tokyo, UTC.")
        return
    store.set_timezone(uid, resolved)
    await update.message.reply_text(f"Zona waktu kamu disetel ke {resolved} 🌍")


async def channel(update, context):
    chat_id = str(update.effective_chat.id)
    args = context.args or []
    sub = args[0].lower() if args else "status"

    if sub == "status":
        mode = store.get_channel_mode(chat_id)
        trigs = ", ".join(sorted(store.get_channel_triggers(chat_id)))
        await update.message.reply_text(
            f"Mode chat saat ini: {mode}\nPemicu panggilan aktif: {trigs}"
        )
        return

    if sub in ("triggers", "trigger"):
        rest = args[1:]
        if not rest or rest[0].lower() == "show":
            trigs = ", ".join(sorted(store.get_channel_triggers(chat_id)))
            await update.message.reply_text(
                f"Pemicu panggilan aktif di chat ini: {trigs}\n"
                "Pakai: /channel triggers <mention|reply|regex|all|reset> (boleh gabung, mis. /channel triggers mention reply)"
            )
            return
        if not await _is_admin(update, context):
            await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
            return
        raw_tokens = [
            tok.strip().lower()
            for part in rest
            for tok in part.split(",")
            if tok.strip()
        ]
        if any(t in ("all", "reset", "default") for t in raw_tokens):
            store.clear_channel_triggers(chat_id)
            trigs = ", ".join(sorted(store.DEFAULT_CHANNEL_TRIGGERS))
            await update.message.reply_text(f"Pemicu panggilan dikembalikan ke default: {trigs} ✅")
            return
        try:
            saved = store.set_channel_triggers(chat_id, raw_tokens, updated_by=update.effective_user.id)
        except ValueError:
            await update.message.reply_text(
                "Pemicu tidak valid. Pilih kombinasi dari: mention, reply, regex (atau 'all' / 'reset').\n"
                "Contoh: /channel triggers mention reply"
            )
            return
        await update.message.reply_text(f"Pemicu panggilan chat ini diubah ke: {', '.join(saved)} ✅")
        return

    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return
    if sub not in ("normal", "active", "muted"):
        await update.message.reply_text(
            "Pakai: /channel <normal|active|muted|status> atau /channel triggers <mention|reply|regex|all|reset>"
        )
        return
    store.set_channel_mode(chat_id, sub, updated_by=update.effective_user.id)
    await update.message.reply_text(f"Mode chat ini diubah ke {sub} ✅")


async def nickname(update, context):
    gid = str(update.effective_chat.id)
    args = context.args
    sub = args[0].lower() if args else "show"
    if sub == "show":
        custom = store.get_nicknames(gid)
        active = custom or config.NICKNAME_LIST
        tag = "(khusus chat)" if custom else "(default)"
        await update.message.reply_text(f"Nama panggilan aktif {tag}: {', '.join(active)}")
        return
    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return
    if sub == "reset":
        removed = store.clear_nicknames(gid)
        await update.message.reply_text("Nama panggilan dikembalikan ke default." if removed else "Belum ada nama panggilan khusus.")
        return
    if sub == "set":
        raw = " ".join(args[1:])
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            await update.message.reply_text("Pakai: /nickname set safi, bestie, fi")
            return
        saved = store.set_nicknames(gid, parts, updated_by=update.effective_user.id)
        await update.message.reply_text(f"Nama panggilan diperbarui: {', '.join(saved)} ✨")
        return
    await update.message.reply_text("Pakai: /nickname <show|set nama1, nama2|reset>")


async def briefing(update, context):
    args = context.args
    sub = args[0].lower() if args else "list"
    chat_id = str(update.effective_chat.id)
    gid = _scope(update)
    if sub == "list":
        items = store.list_briefings(channel_id=chat_id)
        if not items:
            await update.message.reply_text("Belum ada briefing terjadwal di chat ini.")
            return
        lines = [f"• [#{b['id']}] {b['hour']:02d}:{b['minute']:02d} ({b['timezone']}) — {b['topic']}" for b in items]
        await update.message.reply_text(("📰 Briefing terjadwal:\n" + "\n".join(lines))[:4000])
        return
    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
        return
    if sub == "add" and len(args) >= 3:
        parsed = utilities.parse_hhmm(args[1])
        if not parsed:
            await update.message.reply_text("Format jam harus HH:MM (mis. /briefing add 07:30 berita AI).")
            return
        hour, minute = parsed
        topic = " ".join(args[2:]).strip()
        bid = store.add_briefing(
            chat_id, topic, hour, minute, guild_id=gid,
            timezone=store.get_timezone(update.effective_user.id),
            created_by=update.effective_user.id,
        )
        await update.message.reply_text(f"Briefing [#{bid}] dijadwalkan pukul {hour:02d}:{minute:02d} — {topic} 📰")
        return
    if sub == "remove" and len(args) >= 2 and args[1].isdigit():
        ok = store.delete_briefing(int(args[1]), guild_id=gid)
        await update.message.reply_text("Briefing dihapus 🗑️" if ok else "Briefing tidak ditemukan.")
        return
    await update.message.reply_text("Pakai: /briefing <list|add HH:MM topik|remove id>")


async def birthday(update, context):
    args = context.args
    sub = args[0].lower() if args else "list"
    gid = _scope(update) or str(update.effective_chat.id)
    uid = str(update.effective_user.id)
    if sub == "set" and len(args) >= 2:
        parsed = utilities.parse_birthday_ddmm(args[1])
        if not parsed:
            await update.message.reply_text("Format tanggal harus DD-MM (mis. /birthday set 03-12).")
            return
        month, day = parsed
        label = update.effective_user.first_name
        store.set_birthday(gid, uid, month, day, label=label, channel_id=str(update.effective_chat.id))
        await update.message.reply_text(f"Ulang tahunmu disimpan: {day:02d}-{month:02d} 🎂")
        return
    if sub == "remove":
        ok = store.delete_birthday(gid, uid)
        await update.message.reply_text("Catatan ulang tahun dihapus 🗑️" if ok else "Kamu belum mencatat ulang tahun.")
        return
    items = store.list_birthdays(gid)
    if not items:
        await update.message.reply_text("Belum ada ulang tahun yang tercatat.")
        return
    lines = [f"• {b['day']:02d}-{b['month']:02d} — {b['label'] or b['user_id']}" for b in items]
    await update.message.reply_text(("🎂 Daftar ulang tahun:\n" + "\n".join(lines))[:4000])


async def lore(update, context):
    args = context.args
    sub = args[0].lower() if args else "list"
    gid = _scope(update) or str(update.effective_chat.id)
    if sub == "add":
        parsed = parse_remember(" ".join(args[1:]))
        if parsed is None:
            await update.message.reply_text("Pakai: /lore add topik: isi lore")
            return
        predicate, obj = parsed
        fact_id = store.remember(f"guild:{gid}", predicate, obj, guild_id=_scope(update))
        if embeddings.is_enabled():
            asyncio.create_task(asyncio.to_thread(embeddings.embed_fact_if_enabled, fact_id, predicate, obj))
        await update.message.reply_text(f"Lore dicatat ([#{fact_id}]): {predicate} → {obj} 📖")
        return
    if sub == "delete" and len(args) >= 2 and args[1].isdigit():
        if not await _is_admin(update, context):
            await update.message.reply_text("Perintah ini hanya untuk admin grup 🔒")
            return
        ok = store.delete_fact(int(args[1]), f"guild:{gid}")
        await update.message.reply_text("Lore dihapus 🗑️" if ok else "Lore tidak ditemukan.")
        return
    facts = store.facts_for(f"guild:{gid}", limit=50)
    if not facts:
        await update.message.reply_text("Belum ada lore yang tercatat di chat ini.")
        return
    lines = [f"• [#{f['id']}] {f['predicate']}: {f['object']}" for f in facts]
    await update.message.reply_text(("📖 Lore chat ini:\n" + "\n".join(lines))[:4000])


async def feedback(update, context):
    if not await _is_admin(update, context):
        await update.message.reply_text("Perintah ini hanya untuk admin 🔒")
        return
    args = context.args
    sub = args[0].lower() if args else "list"
    if sub == "clear":
        idx = int(args[1]) if len(args) >= 2 and args[1].isdigit() else None
        removed = tools.clear_feedback(index=idx)
        await update.message.reply_text(f"Menghapus {removed} entri feedback 🗑️" if removed else "Tidak ada entri yang dihapus.")
        return
    items = tools.read_feedback()
    if not items:
        await update.message.reply_text("Kotak masuk feedback kosong.")
        return
    lines = [
        f"#{i} [{it.get('category', 'feature')}] {it.get('author') or it.get('user_id')}: {it.get('suggestion', '')}"
        for i, it in enumerate(items, start=1)
    ]
    await update.message.reply_text(("📝 Feedback Inbox:\n" + "\n".join(lines))[:4000])


async def stats(update, context):
    from services.chatbot import gemini

    db = store.get_stats()
    rt = metrics.snapshot()
    llm_m = rt.get("llm") or {}
    size_kb = db["db_bytes"] / 1024.0
    size_str = f"{size_kb / 1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
    tools_summary = ", ".join(
        f"{k}: {v}" for k, v in sorted(rt["tools"].items(), key=lambda kv: -kv[1])
    ) or "belum ada"
    lines = [
        f"📊 Status {config.BOT_NAME}",
        f"• Model aktif: {gemini.get_model()} (fast: {gemini.get_fast_model()})",
        f"• Uptime: {_fmt_uptime(rt['uptime_seconds'])}",
        f"• DB size: {size_str}",
        f"• Pesan tersimpan: {db['messages']} | Ringkasan chat: {db['summaries']}",
        f"• Fakta aktif: {db['facts_live']} | Pengingat aktif: {db['reminders_active']}",
        f"• Briefing terjadwal: {db['briefings']} | Ulang tahun: {db['birthdays']}",
        f"• LLM calls: {llm_m.get('calls', 0)} (err: {llm_m.get('errors', 0)}) | avg: {llm_m.get('avg_latency_ms', 0)} ms | tokens: {llm_m.get('prompt_tokens', 0)}in/{llm_m.get('completion_tokens', 0)}out",
        f"• Pemakaian tool: {tools_summary}",
    ]
    await update.message.reply_text("\n".join(lines))


async def deliver_reminders(context):
    """JobQueue callback: send due reminders. Recurring ones reschedule; undeliverable ones stop."""
    for r in store.due_reminders():
        rec = r.get("recurrence")
        rec_badge = f" (🔁 {rec})" if rec else ""
        try:
            await context.bot.send_message(chat_id=int(r["channel_id"]), text=f"⏰ Pengingat{rec_badge}: {r['text']}")
            store.complete_reminder(r["id"])
        except Exception as e:
            logger.warning("Reminder %s undeliverable: %s", r["id"], e)
            store.mark_reminder_sent(r["id"])


async def deliver_schedules(context):
    """JobQueue callback (60s): deliver due daily briefings and birthday wishes."""
    for b in store.due_briefings():
        try:
            results = await asyncio.to_thread(websearch.search, b["topic"])
            post = await asyncio.to_thread(brain.generate_briefing, b["topic"], results)
            if post:
                await context.bot.send_message(
                    chat_id=int(b["channel_id"]),
                    text=f"📰 Briefing Harian — {b['topic']}\n{post}"[:4000],
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Briefing %s failed: %s", b["id"], exc)
        store.mark_briefing_ran(b["id"], b["run_date"])

    now_local = datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Jakarta"))
    for bd in store.due_birthdays(now_local.month, now_local.day, now_local.year):
        if not bd.get("channel_id"):
            continue
        try:
            who = bd.get("label") or bd["user_id"]
            await context.bot.send_message(
                chat_id=int(bd["channel_id"]),
                text=f"🎂 Selamat ulang tahun {who}! Semoga panjang umur, sehat selalu, dan semua harapannya tercapai! 🎉",
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Birthday wish for %s failed: %s", bd["user_id"], exc)
        store.mark_birthday_wished(bd["guild_id"], bd["user_id"], now_local.year)

    for t in store.due_scheduled_tasks():
        await _deliver_scheduled_task(context, t, advance_schedule=True)


async def _deliver_scheduled_task(context, t: dict, *, advance_schedule: bool = True) -> bool:
    """Execute and deliver one scheduled agentic task to its Telegram chat."""
    status = "ok"
    chat_id = int(t["channel_id"])
    try:
        reply, actions = await asyncio.to_thread(
            scheduler.run_scheduled_task, t, generate_fn=tools.generate_with_tools
        )
        header = f"🤖 Tugas Terjadwal [#{t['id']}] — {t['title']}"
        if reply:
            for part in chatbot.chunk_text(f"{header}\n{reply}"):
                await context.bot.send_message(chat_id=chat_id, text=part)
            store.store_message(t["channel_id"], "assistant", reply, guild_id=t.get("guild_id"))
        elif actions:
            await context.bot.send_message(chat_id=chat_id, text=header)
        else:
            status = "empty"
            await context.bot.send_message(chat_id=chat_id, text=f"{header}\n(Tidak ada output.)")

        for act in actions:
            kind = act.get("type")
            if kind == "poll":
                await context.bot.send_poll(
                    chat_id=chat_id,
                    question=act["question"],
                    options=act["options"],
                    is_anonymous=False,
                )
            elif kind == "image" and act.get("bytes"):
                cap = (act.get("caption") or f"🤖 {t['title']}")[:1024]
                with io.BytesIO(act["bytes"]) as buf:
                    await context.bot.send_photo(chat_id=chat_id, photo=buf, caption=cap)
            elif kind == "file" and act.get("bytes"):
                fname = act.get("filename") or "output.txt"
                buf = io.BytesIO(act["bytes"])
                buf.name = fname
                await context.bot.send_document(chat_id=chat_id, document=buf, caption=f"📄 {fname}")
    except Exception as exc:  # noqa: BLE001
        status = f"error: {exc}"
        logger.warning("Scheduled task %s failed: %s", t["id"], exc)

    if advance_schedule:
        nxt = scheduler.compute_next_run(t["schedule_spec"], t.get("tz") or "Asia/Jakarta")
        store.mark_scheduled_task_ran(t["id"], next_run_at=nxt, status=status)
    return status == "ok"


async def tasks(update, context):
    """Telegram /tasks command: list | pause <id> | resume <id> | delete <id> | run <id>."""
    uid = str(update.effective_user.id)
    args = context.args or []
    sub = args[0].lower() if args else "list"
    tz_name = store.get_timezone(uid)
    in_group = _scope(update) is not None
    is_adm = in_group and await _is_admin(update, context)
    owner = None if is_adm else uid
    scope_chan = str(update.effective_chat.id) if in_group else None

    if sub == "list":
        items = store.list_scheduled_tasks(owner, channel_id=scope_chan)
        if not items:
            await update.message.reply_text(
                "Belum ada tugas agentic terjadwal di grup ini."
                if scope_chan is not None
                else "Kamu belum punya tugas agentic terjadwal."
            )
            return
        lines = []
        for t in items:
            badge = "🟢 aktif" if t["enabled"] else "⏸️ nonaktif"
            desc = scheduler.describe_schedule(t["schedule_spec"])
            nxt = format_time(t["next_run_at"], t.get("tz") or tz_name) if t.get("next_run_at") else "selesai"
            owner_tag = f", oleh user:{t['user_id']}" if is_adm and str(t["user_id"]) != uid else ""
            lines.append(f"• [#{t['id']}] {t['title']} ({badge}, {desc}, jalan {t['run_count']}x{owner_tag}, berikutnya: {nxt})")
        await update.message.reply_text(("🤖 Tugas terjadwal:\n" + "\n".join(lines))[:4000])
        return

    if len(args) < 2 or not args[1].isdigit():
        await update.message.reply_text("Pakai: /tasks list | pause <id> | resume <id> | delete <id> | run <id>")
        return
    tid = int(args[1])

    if sub == "pause":
        t = store.get_scheduled_task(tid, owner, channel_id=scope_chan)
        ok = bool(t) and store.set_scheduled_task_enabled(tid, owner, False)
        await update.message.reply_text(f"Tugas [#{tid}] dijeda ⏸️" if ok else f"Tugas [#{tid}] tidak ditemukan.")
    elif sub == "resume":
        t = store.get_scheduled_task(tid, owner, channel_id=scope_chan)
        if not t:
            await update.message.reply_text(f"Tugas [#{tid}] tidak ditemukan.")
            return
        nxt = scheduler.compute_next_run(t["schedule_spec"], t.get("tz") or tz_name)
        if nxt is None:
            await update.message.reply_text(f"Tugas [#{tid}] bersifat sekali jalan dan sudah selesai.")
            return
        store.set_scheduled_task_enabled(tid, owner, True, next_run_at=nxt)
        await update.message.reply_text(f"Tugas [#{tid}] diaktifkan lagi ▶️ (berikutnya: {format_time(nxt, t.get('tz') or tz_name)}).")
    elif sub == "delete":
        t = store.get_scheduled_task(tid, owner, channel_id=scope_chan)
        ok = bool(t) and store.delete_scheduled_task(tid, owner)
        await update.message.reply_text(f"Tugas [#{tid}] dihapus 🗑️" if ok else f"Tugas [#{tid}] tidak ditemukan.")
    elif sub == "run":
        t = store.get_scheduled_task(tid, owner, channel_id=scope_chan)
        if not t:
            await update.message.reply_text(f"Tugas [#{tid}] tidak ditemukan.")
            return
        await update.message.reply_text(f"Menjalankan tugas [#{tid}] {t['title']}… 🚀")
        await _deliver_scheduled_task(context, t, advance_schedule=False)
    else:
        await update.message.reply_text("Pakai: /tasks list | pause <id> | resume <id> | delete <id> | run <id>")
