"""Unit tests for fine-grained memory deletion/listing and reminders store."""

import pytest

from memory import store


@pytest.fixture
def isolated_db(tmp_path):
    db_file = str(tmp_path / "test_memory_reminders.db")
    store.init(db_file)
    yield db_file
    store.close()


# --------------------------------------------------------------------------- #
# Fine-grained facts (facts_for + delete_fact)
# --------------------------------------------------------------------------- #

def test_facts_for_includes_id_and_guild_id(isolated_db):
    dm_id = store.add_fact("user:1", "likes", "ramen", guild_id=None)
    guild_id = store.add_fact("user:1", "lives_in", "Jakarta", guild_id="999")

    facts = store.facts_for("user:1")
    by_id = {f["id"]: f for f in facts}

    assert dm_id in by_id
    assert by_id[dm_id]["guild_id"] is None
    assert by_id[dm_id]["predicate"] == "likes"
    assert by_id[dm_id]["object"] == "ramen"

    assert guild_id in by_id
    assert by_id[guild_id]["guild_id"] == "999"
    assert by_id[guild_id]["predicate"] == "lives_in"
    assert by_id[guild_id]["object"] == "Jakarta"


def test_delete_fact_respects_subject_ownership(isolated_db):
    f1 = store.add_fact("user:alice", "likes", "tea", guild_id="100")
    f2 = store.add_fact("user:bob", "likes", "coffee", guild_id="100")

    # Bob cannot delete Alice's fact.
    assert store.delete_fact(f1, "user:bob") is False
    assert [f["id"] for f in store.facts_for("user:alice")] == [f1]

    # Alice can delete her own fact.
    assert store.delete_fact(f1, "user:alice") is True
    assert store.facts_for("user:alice") == []

    # Deleting again returns False; Bob's fact is untouched.
    assert store.delete_fact(f1, "user:alice") is False
    assert [f["id"] for f in store.facts_for("user:bob")] == [f2]


# --------------------------------------------------------------------------- #
# Reminders store
# --------------------------------------------------------------------------- #

def test_reminders_lifecycle(isolated_db):
    r_later = store.add_reminder("user:1", "chan:10", "stretch", 2000, guild_id="guild:1")
    r_soon = store.add_reminder("user:1", "chan:10", "drink water", 1000, guild_id=None)
    r_other = store.add_reminder("user:2", "chan:20", "sleep", 1500, guild_id="guild:1")

    assert isinstance(r_later, int)
    assert isinstance(r_soon, int)

    # due_reminders filters by remind_at <= now and orders ASC by remind_at.
    due_at_1500 = store.due_reminders(now=1500)
    assert [r["id"] for r in due_at_1500] == [r_soon, r_other]
    assert due_at_1500[0]["text"] == "drink water"
    assert due_at_1500[0]["guild_id"] is None
    assert due_at_1500[1]["guild_id"] == "guild:1"

    # list_reminders returns only that user's unsent reminders, ordered ASC.
    u1_list = store.list_reminders("user:1")
    assert [r["id"] for r in u1_list] == [r_soon, r_later]
    assert [r["id"] for r in store.list_reminders("user:2")] == [r_other]

    # mark_reminder_sent removes it from due_reminders and list_reminders.
    store.mark_reminder_sent(r_soon)
    assert [r["id"] for r in store.due_reminders(now=1500)] == [r_other]
    assert [r["id"] for r in store.list_reminders("user:1")] == [r_later]


def test_delete_reminder_enforces_user_ownership(isolated_db):
    rid = store.add_reminder("user:alice", "chan:1", "call mom", 5000, guild_id="g1")

    # Another user cannot cancel Alice's reminder.
    assert store.delete_reminder(rid, "user:bob") is False
    assert [r["id"] for r in store.list_reminders("user:alice")] == [rid]

    # Alice can cancel her own reminder.
    assert store.delete_reminder(rid, "user:alice") is True
    assert store.list_reminders("user:alice") == []
    assert store.due_reminders(now=999999) == []

    # Deleting a non-existent or already-deleted reminder returns False.
    assert store.delete_reminder(rid, "user:alice") is False
