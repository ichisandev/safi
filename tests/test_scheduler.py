"""Unit tests for the agentic task scheduler (cron/interval/one-shot, store CRUD, tools, safety)."""

from datetime import datetime
import json
from zoneinfo import ZoneInfo

import pytest

from memory import store
from services.chatbot import gemini, scheduler, tools


def test_parse_schedule_variants_and_safety():
    tz = ZoneInfo("Asia/Jakarta")
    now_ts = int(datetime(2026, 12, 18, 7, 0, tzinfo=tz).timestamp())

    spec, nxt = scheduler.parse_schedule("daily 08:00", "Asia/Jakarta", now_ts=now_ts)
    assert spec == "cron:0 8 * * *"
    assert datetime.fromtimestamp(nxt, tz).hour == 8
    assert datetime.fromtimestamp(nxt, tz).day == 18

    spec_wd, nxt_wd = scheduler.parse_schedule("weekdays 09:00", "Asia/Jakarta", now_ts=now_ts)
    assert spec_wd == "cron:0 9 * * 1-5"
    assert datetime.fromtimestamp(nxt_wd, tz).weekday() < 5

    spec_wk, nxt_wk = scheduler.parse_schedule("weekly mon 10:30", "Asia/Jakarta", now_ts=now_ts)
    assert spec_wk == "cron:30 10 * * 1"
    dt_wk = datetime.fromtimestamp(nxt_wk, tz)
    assert dt_wk.weekday() == 0 and dt_wk.hour == 10 and dt_wk.minute == 30

    spec_iv, nxt_iv = scheduler.parse_schedule("every 6h", "Asia/Jakarta", now_ts=now_ts)
    assert spec_iv == "every:21600"
    assert nxt_iv == now_ts + 21600

    spec_cron, nxt_cron = scheduler.parse_schedule("*/15 * * * *", "Asia/Jakarta", now_ts=now_ts)
    assert spec_cron == "cron:*/15 * * * *"
    assert datetime.fromtimestamp(nxt_cron, tz).minute == 15

    spec_once, nxt_once = scheduler.parse_schedule("in 2 hours", "Asia/Jakarta", now_ts=now_ts)
    assert spec_once == "once"
    assert nxt_once == now_ts + 7200
    assert scheduler.compute_next_run("once") is None

    with pytest.raises(ValueError):
        scheduler.parse_schedule("every 5m", "Asia/Jakarta", now_ts=now_ts)
    with pytest.raises(ValueError):
        scheduler.parse_schedule("*/5 * * * *", "Asia/Jakarta", now_ts=now_ts)


def test_scheduled_tasks_store_and_tools_end_to_end(tmp_path, monkeypatch):
    store.init(str(tmp_path / "sched.db"))
    try:
        res = tools._execute_tool(
            "schedule_task",
            json.dumps({
                "title": "Berita Docker",
                "instruction": "Cari 3 berita Docker terbaru hari ini.",
                "schedule": "every 1h",
                "max_runs": 2,
            }),
            guild_id="g1",
            caller_user_id="u1",
            channel_id="c1",
        )
        assert "Berita Docker" in res
        tasks = store.list_scheduled_tasks("u1")
        assert len(tasks) == 1
        tid = tasks[0]["id"]

        listed = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "list"}),
            caller_user_id="u1",
        )
        assert f"[#{tid}]" in listed and "Berita Docker" in listed

        paused = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "pause", "task_id": tid}),
            caller_user_id="u1",
        )
        assert "dijeda" in paused
        assert store.get_scheduled_task(tid)["enabled"] == 0

        resumed = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "resume", "task_id": tid}),
            caller_user_id="u1",
        )
        assert "diaktifkan" in resumed
        assert store.get_scheduled_task(tid)["enabled"] == 1

        offered_tool_names = []

        def _fake_chat(convo, tools=None, **kwargs):
            offered_tool_names.append([t["function"]["name"] for t in (tools or [])])
            return {"role": "assistant", "content": "Ringkasan berita Docker siap!"}

        monkeypatch.setattr(gemini, "chat_message", _fake_chat)
        reply, actions = scheduler.run_scheduled_task(
            store.get_scheduled_task(tid),
            generate_fn=tools.generate_with_tools,
        )
        assert reply == "Ringkasan berita Docker siap!"
        assert "schedule_task" not in offered_tool_names[0]
        assert "manage_scheduled_tasks" not in offered_tool_names[0]
        assert "web_search" in offered_tool_names[0]

        store.mark_scheduled_task_ran(tid, next_run_at=9999999999, status="ok")
        assert store.get_scheduled_task(tid)["enabled"] == 1
        store.mark_scheduled_task_ran(tid, next_run_at=9999999999, status="ok")
        assert store.get_scheduled_task(tid)["enabled"] == 0
        assert store.get_scheduled_task(tid)["next_run_at"] is None

        deleted = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "delete", "task_id": tid}),
            caller_user_id="u1",
        )
        assert "dihapus" in deleted
        assert store.list_scheduled_tasks("u1") == []
    finally:
        store.close()


def test_scheduler_retains_recent_runs_only_for_scheduler_jobs(tmp_path, monkeypatch):
    from services.chatbot import brain

    store.init(str(tmp_path / "sched_runs.db"))
    try:
        tid = store.add_scheduled_task(
            "u1", "c1", "Harga Emas", "Cek harga emas", "every:3600", 9999999999, guild_id="g1"
        )
        for i in range(1, 6):
            store.record_scheduled_task_run(tid, f"Laporan emas hari ke-{i}", keep=3, now=1000 + i * 10)
        kept = store.recent_scheduled_task_runs(tid, limit=5)
        assert [r["output"] for r in kept] == [
            "Laporan emas hari ke-3",
            "Laporan emas hari ke-4",
            "Laporan emas hari ke-5",
        ]

        # Normal chat build_messages() does NOT inject scheduled_task_runs
        normal_msgs = brain.build_messages(
            channel_id="c1", guild_id="g1", user_id="u1", current_text="harga emas?"
        )
        assert "Laporan emas hari ke-5" not in normal_msgs[0]["content"]

        # Running the scheduled job DOES inject the recent runs and records the new output
        captured_sys = []

        def _fake_chat(convo, tools=None, **kwargs):
            captured_sys.append(convo[0]["content"])
            return {"role": "assistant", "content": "Laporan emas hari ke-6 (naik 10rb)"}

        monkeypatch.setattr(gemini, "chat_message", _fake_chat)
        reply, _ = scheduler.run_scheduled_task(
            store.get_scheduled_task(tid),
            generate_fn=tools.generate_with_tools,
        )
        assert reply == "Laporan emas hari ke-6 (naik 10rb)"
        assert "Riwayat hasil eksekusi tugas sebelumnya" in captured_sys[0]
        assert "Laporan emas hari ke-5" in captured_sys[0]

        hist = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "history", "task_id": tid}),
            caller_user_id="u1",
        )
        assert "Laporan emas hari ke-6" in hist
    finally:
        store.close()


def test_scheduled_tasks_channel_privacy_scoping(tmp_path):
    store.init(str(tmp_path / "sched_scope.db"))
    try:
        dm_tid = store.add_scheduled_task(
            "u1", "dm1", "Rahasia DM", "Cek saldo pribadi", "every:3600", 9999999999, guild_id=None
        )
        ops_tid = store.add_scheduled_task(
            "u1", "c_ops", "Alert Ops", "Cek server", "every:3600", 9999999999, guild_id="g1"
        )
        gen_tid = store.add_scheduled_task(
            "u1", "c_general", "Berita Umum", "Cek berita", "every:3600", 9999999999, guild_id="g1"
        )

        gen_list = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "list"}),
            guild_id="g1",
            caller_user_id="u1",
            channel_id="c_general",
        )
        assert "Berita Umum" in gen_list
        assert "Rahasia DM" not in gen_list
        assert "Alert Ops" not in gen_list

        denied = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "history", "task_id": dm_tid}),
            guild_id="g1",
            caller_user_id="u1",
            channel_id="c_general",
        )
        assert "tidak ditemukan" in denied

        dm_list = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "list"}),
            guild_id=None,
            caller_user_id="u1",
            channel_id="dm1",
        )
        assert f"[#{dm_tid}]" in dm_list
        assert f"[#{ops_tid}]" in dm_list
        assert f"[#{gen_tid}]" in dm_list
    finally:
        store.close()


def test_admin_can_stop_other_users_channel_task(tmp_path):
    store.init(str(tmp_path / "sched_admin.db"))
    try:
        spam_tid = store.add_scheduled_task(
            "u_spammer", "c_group", "Spam Task", "Spam terus", "every:900", 9999999999, guild_id="g1"
        )
        denied = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "pause", "task_id": spam_tid}),
            guild_id="g1",
            caller_user_id="u_other",
            channel_id="c_group",
            is_admin=False,
        )
        assert "tidak ditemukan" in denied
        assert store.get_scheduled_task(spam_tid)["enabled"] == 1

        listed = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "list"}),
            guild_id="g1",
            caller_user_id="u_admin",
            channel_id="c_group",
            is_admin=True,
        )
        assert "Spam Task" in listed

        paused = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "pause", "task_id": spam_tid}),
            guild_id="g1",
            caller_user_id="u_admin",
            channel_id="c_group",
            is_admin=True,
        )
        assert "dijeda" in paused
        assert store.get_scheduled_task(spam_tid)["enabled"] == 0

        deleted = tools._execute_tool(
            "manage_scheduled_tasks",
            json.dumps({"action": "delete", "task_id": spam_tid}),
            guild_id="g1",
            caller_user_id="u_admin",
            channel_id="c_group",
            is_admin=True,
        )
        assert "dihapus" in deleted
        assert store.get_scheduled_task(spam_tid) is None
    finally:
        store.close()
