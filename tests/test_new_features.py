"""Tests for the new features in Safi.

Deterministic, offline (no network, no Telegram connection, no real LLM calls).
"""

from datetime import datetime, timezone
import json

import pytest

from memory import store
from routers import message_router
from services.chatbot import brain, embeddings, media, regex, tools, utilities
from utils import metrics


@pytest.fixture
def tmp_db(tmp_path):
    db_file = str(tmp_path / "test_safi.db")
    store.init(db_file)
    yield db_file
    store.close()


def test_should_engage_modes_and_triggers():
    assert message_router.should_engage("halo biasa") is False
    assert message_router.should_engage("hai safi") is True
    assert message_router.should_engage("halo biasa", is_private=True) is True
    assert message_router.should_engage("halo biasa", is_mentioned=True) is True
    assert message_router.should_engage("halo biasa", is_reply_to_bot=True) is True
    assert message_router.should_engage("halo biasa", channel_mode="active") is True
    assert message_router.should_engage("hai safi", is_mentioned=True, channel_mode="muted") is False
    assert message_router.should_engage("halo bestie", nicknames=["bestie"]) is True
    assert message_router.should_engage("hai safi", nicknames=["bestie"]) is False


def test_channel_mode_and_custom_nicknames_store(tmp_db):
    assert store.get_channel_mode("ch1") == "normal"
    store.set_channel_mode("ch1", "active", updated_by="admin1")
    assert store.get_channel_mode("ch1") == "active"
    store.set_channel_mode("ch1", "muted")
    assert store.get_channel_mode("ch1") == "muted"
    with pytest.raises(ValueError):
        store.set_channel_mode("ch1", "invalid")

    assert store.get_nicknames("g1") is None
    saved = store.set_nicknames("g1", ["Bestie", " Saphy "], updated_by="admin1")
    assert saved == ["bestie", "saphy"]
    assert store.get_nicknames("g1") == ["bestie", "saphy"]
    assert store.clear_nicknames("g1") is True
    assert store.get_nicknames("g1") is None


def test_regex_word_boundaries_and_channel_triggers(tmp_db):
    import re
    from types import SimpleNamespace
    from services.chatbot import regex

    pat = regex.get_regex()  # default includes 'safi', 'fi', 'sap', etc.
    for bad in ("fitur baru", "film bagus", "final fantasy", "wifi rumah", "sapi perah", "sapu lidi", "@safi", "@fitur", "a@fi.com"):
        assert not re.search(pat, bad), f"Unexpected regex match on {bad!r}"
    for good in ("fi", "fi?", "fi, tolong dong", "halo safi!", "(saphy)", "safi bantu"):
        assert re.search(pat, good), f"Expected regex match on {good!r}"

    # Mention boundary check
    assert message_router._is_bot_mentioned(SimpleNamespace(text="halo @saphy_bot!", caption=None), "saphy_bot") is True
    assert message_router._is_bot_mentioned(SimpleNamespace(text="halo @saphy_bot_2", caption=None), "saphy_bot") is False

    # Per-chat trigger settings
    assert store.get_channel_triggers("c1") == {"mention", "reply", "regex"}
    saved = store.set_channel_triggers("c1", ["mention"], updated_by="admin1")
    assert saved == ["mention"]
    assert store.get_channel_triggers("c1") == {"mention"}

    assert message_router.should_engage("hai safi", triggers={"mention"}) is False
    assert message_router.should_engage("halo", is_reply_to_bot=True, triggers={"mention"}) is False
    assert message_router.should_engage("halo", is_mentioned=True, triggers={"mention"}) is True
    assert message_router.should_engage("halo", is_private=True, triggers={"mention"}) is True

    with pytest.raises(ValueError):
        store.set_channel_triggers("c1", ["invalid"])
    assert store.clear_channel_triggers("c1") is True
    assert store.get_channel_triggers("c1") == {"mention", "reply", "regex"}


def test_messages_since_and_search_history(tmp_db, monkeypatch):
    store.store_message("ch1", "user", "Budi main Elden Ring seru banget", guild_id="g1", user_id="u1", author="Budi")
    store.store_message("ch1", "user", "Siti lagi bikin kopi susu", guild_id="g1", user_id="u2", author="Siti")
    store.store_message("dm1", "user", "Rahasia DM soal Elden Ring", guild_id=None, user_id="u1", author="Budi")

    recent = store.messages_since("ch1", limit=10)
    assert len(recent) == 2

    out = brain.search_history_tool(query="Elden Ring", channel_id="ch1", guild_id="g1")
    assert "Budi main Elden Ring" in out
    assert "Rahasia DM" not in out

    monkeypatch.setattr(brain.gemini, "chat", lambda msgs, timeout=90: "- Budi main Elden Ring\n- Siti bikin kopi")
    tldr = brain.summarize_catchup("ch1", limit=10)
    assert "Elden Ring" in tldr


def test_recurring_reminder_natural_when_and_timezone(tmp_db):
    store.set_timezone("u1", "Asia/Jakarta")
    res = tools._execute_tool(
        "set_reminder",
        json.dumps({"text": "Olahraga pagi", "when": "besok jam 8 pagi", "recurrence": "daily"}),
        guild_id="g1",
        caller_user_id="u1",
        channel_id="ch1",
    )
    assert "berulang daily" in res
    items = store.list_reminders("u1")
    assert len(items) == 1 and items[0]["recurrence"] == "daily"

    nxt = store.complete_reminder(items[0]["id"], now=items[0]["remind_at"] + 10)
    assert nxt == items[0]["remind_at"] + 86400


def test_briefings_and_birthdays(tmp_db):
    bid = store.add_briefing("ch1", "berita AI", 7, 30, guild_id="g1", timezone="Asia/Jakarta")
    due = store.due_briefings(datetime(2026, 12, 3, 0, 45, tzinfo=timezone.utc))
    assert len(due) == 1 and due[0]["id"] == bid
    store.mark_briefing_ran(bid, due[0]["run_date"])
    assert store.due_briefings(datetime(2026, 12, 3, 1, 0, tzinfo=timezone.utc)) == []
    assert store.delete_briefing(bid, guild_id="g1") is True

    store.set_birthday("g1", "u1", 12, 3, label="Safi", channel_id="ch1")
    assert len(store.due_birthdays(12, 3, 2026)) == 1
    store.mark_birthday_wished("g1", "u1", 2026)
    assert store.due_birthdays(12, 3, 2026) == []


def test_hybrid_embeddings_recall(tmp_db, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "nomic-embed-text")
    vectors = {
        "suka ramen": [1.0, 0.0],
        "hobi berenang": [0.0, 1.0],
        "pengen makan mie": [0.95, 0.05],
    }
    monkeypatch.setattr(embeddings, "embed_text", lambda text: vectors.get(text, [0.0, 0.0]))

    f1 = store.add_fact("user:u1", "suka", "ramen", guild_id="g1")
    f2 = store.add_fact("user:u2", "hobi", "berenang", guild_id="g1")
    embeddings.embed_fact_if_enabled(f1, "suka", "ramen")
    embeddings.embed_fact_if_enabled(f2, "hobi", "berenang")

    hits = embeddings.semantic_search_facts("pengen makan mie", guild_id="g1")
    assert len(hits) == 1 and hits[0]["object"] == "ramen"


def test_poll_and_image_tools_queue_pending_actions(monkeypatch):
    actions = []
    res = tools._execute_tool(
        "create_poll",
        json.dumps({"question": "Makan apa?", "options": ["Ramen", "Sushi"]}),
        pending_actions=actions,
    )
    assert "siap dikirim" in res
    assert len(actions) == 1 and actions[0]["type"] == "poll"
    assert actions[0]["options"] == ["Ramen", "Sushi"]

    monkeypatch.setattr(tools.generate_image, "generate_image_bytes", lambda prompt: (b"PNGDATA", "ok"))
    res_img = tools._execute_tool(
        "generate_image",
        json.dumps({"prompt": "a cute cat"}),
        pending_actions=actions,
    )
    assert "berhasil dibuat" in res_img
    assert len(actions) == 2 and actions[1]["type"] == "image" and actions[1]["bytes"] == b"PNGDATA"


def test_utilities_media_feedback_and_stats(tmp_db, tmp_path, monkeypatch):
    assert "= 14" in utilities.calculate("2 + 3 * 4")
    assert "100 C = 212 F" in utilities.convert_units(100, "c", "f")
    assert "Asia/Tokyo" in utilities.world_clock("tokyo", now_utc=datetime(2026, 12, 3, 0, 0, tzinfo=timezone.utc))
    assert media.classify_attachment("voice.ogg", "audio/ogg") == "audio"
    assert media.extract_document_text(b"hello safi", "note.txt") == "hello safi"

    fb_path = tmp_path / "feedback.json"
    monkeypatch.setenv("FEEDBACK_PATH", str(fb_path))
    tools._execute_tool("log_feedback", json.dumps({"suggestion": "Saran 1"}), author="A")
    tools._execute_tool("log_feedback", json.dumps({"suggestion": "Saran 2"}), author="B")
    assert len(tools.read_feedback()) == 2
    assert tools.clear_feedback(index=1) == 1
    assert tools.clear_feedback() == 1

    metrics.reset()
    metrics.record_tool("world_clock")
    assert metrics.snapshot()["tools"]["world_clock"] == 1

    store.remember("user:u1", "suka", "teh", guild_id="g1")
    exp = store.export_user_memory("u1")
    assert exp["user_id"] == "u1" and len(exp["facts"]) == 1
    assert store.get_stats()["facts_live"] >= 1


def test_inspect_image_tool_telegram_file_id_and_privacy(tmp_db, monkeypatch):
    id1 = store.store_image(
        "g1", "FILE_ID_BUDI",
        guild_id="g1", message_id="10", user_id="u1", author="Budi",
        filename="photo.jpg", caption="menu ramen",
    )
    id2 = store.store_image(
        "g1", "FILE_ID_SITI",
        guild_id="g1", message_id="11", user_id="u2", author="Siti",
        filename="photo.jpg", caption="kucing lucu",
    )
    dm_id = store.store_image(
        "dm1", "FILE_ID_SECRET",
        guild_id=None, message_id="12", user_id="u1", author="Budi",
        filename="secret.jpg", caption="foto pribadi",
    )

    monkeypatch.setattr(
        tools.content_fetcher,
        "describe_image_base64",
        lambda b64, question: f"Vision({b64}): {question}",
    )

    res = tools._execute_tool(
        "inspect_image",
        json.dumps({"question": "kucing warna apa?"}),
        guild_id="g1",
        channel_id="g1",
        fetch_image_b64=lambda fid: f"B64_{fid}",
    )
    assert f"Gambar #{id2}" in res
    assert "Vision(B64_FILE_ID_SITI)" in res

    res_budi = tools._execute_tool(
        "inspect_image",
        json.dumps({"question": "harga ramen?", "author": "Budi"}),
        guild_id="g1",
        channel_id="g1",
        fetch_image_b64=lambda fid: f"B64_{fid}",
    )
    assert f"Gambar #{id1}" in res_budi
    assert "B64_FILE_ID_BUDI" in res_budi

    # Privacy guard: group cannot inspect a private chat image
    res_leak = tools._execute_tool(
        "inspect_image",
        json.dumps({"question": "apa ini?", "image_id": dm_id}),
        guild_id="g1",
        channel_id="g1",
        fetch_image_b64=lambda fid: f"B64_{fid}",
    )
    assert "Tidak ditemukan" in res_leak

