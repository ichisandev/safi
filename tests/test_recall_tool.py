"""Unit tests for the server-scoped / DM-isolated ``recall_memory`` tool."""

import json
import os
import tempfile

import pytest

from memory import store
from services.chatbot import brain
from services.chatbot import tools as chat_mod


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    store.init(path)
    yield path
    store.close()
    for p in (path, path + "-wal", path + "-shm"):
        if os.path.exists(p):
            os.remove(p)


def test_server_recall_by_person_and_isolation(temp_db):
    # Alice chats in Server A, Server B, and DM
    store.store_message("cA1", "user", "halo", guild_id="guildA", user_id="101", author="alice")
    store.add_fact("user:101", "suka", "ramen", guild_id="guildA", confidence=0.9)
    store.add_fact("user:101", "rahasia", "suka seseorang di kantor", guild_id=None, confidence=0.9)
    store.add_fact("user:101", "main", "valorant", guild_id="guildB", confidence=0.9)

    # Bob asks about Alice in Server A (even from another channel in Server A)
    res = brain.recall_memory_tool(person="alice", guild_id="guildA", caller_user_id="202")
    assert "ramen" in res
    assert "rahasia" not in res
    assert "valorant" not in res

    # Mention syntax <@101> also resolves within Server A
    res_mention = brain.recall_memory_tool(person="<@101>", guild_id="guildA", caller_user_id="202")
    assert "ramen" in res_mention
    assert "rahasia" not in res_mention

    # Query-only search in Server A never leaks DM or Server B facts
    res_query = brain.recall_memory_tool(query="rahasia kantor", guild_id="guildA", caller_user_id="202")
    assert "suka seseorang" not in res_query

    # Server A's prompt context (_recall_block) also never leaks Alice's DM or Server B facts
    ctx = brain._recall_block("101", "cerita rahasia", guild_id="guildA")
    assert "ramen" in ctx
    assert "rahasia" not in ctx
    assert "valorant" not in ctx


def test_dm_is_global_for_self_only(temp_db):
    store.store_message("cA1", "user", "hi", guild_id="guildA", user_id="101", author="alice")
    store.store_message("cB1", "user", "hi", guild_id="guildB", user_id="202", author="bob")

    store.add_fact("user:101", "suka", "ramen", guild_id="guildA", confidence=0.9)
    store.add_fact("user:101", "tinggal di", "Jakarta", guild_id="guildB", confidence=0.9)
    store.add_fact("user:101", "rahasia", "takut kecoa", guild_id=None, confidence=0.9)
    store.add_fact("user:202", "rahasia", "punya 5 kucing", guild_id=None, confidence=0.9)
    store.add_fact("user:202", "suka", "kopi", guild_id="guildA", confidence=0.9)

    # In DM, Alice can recall ALL of her own facts (DM + guildA + guildB)
    res_self = brain.recall_memory_tool(person="alice", guild_id=None, caller_user_id="101")
    assert "ramen" in res_self
    assert "Jakarta" in res_self
    assert "takut kecoa" in res_self
    assert "kucing" not in res_self
    assert "kopi" not in res_self

    # In DM, Alice's _recall_block includes her own cross-server + DM facts, never Bob's
    dm_ctx = brain._recall_block("101", "kopi kucing", guild_id=None)
    assert "ramen" in dm_ctx
    assert "Jakarta" in dm_ctx
    assert "takut kecoa" in dm_ctx
    assert "kucing" not in dm_ctx
    assert "kopi" not in dm_ctx

    # In DM, Alice CANNOT recall Bob's facts
    res_other = brain.recall_memory_tool(person="bob", guild_id=None, caller_user_id="101")
    assert "kucing" not in res_other
    assert "kopi" not in res_other
    assert "privasi" in res_other.lower()


def test_optout_respected_by_recall_tool(temp_db):
    store.store_message("cA1", "user", "hi", guild_id="guildA", user_id="101", author="alice")
    store.add_fact("user:101", "suka", "sushi", guild_id="guildA", confidence=0.9)
    store.set_optout("101", True)

    res_person = brain.recall_memory_tool(person="alice", guild_id="guildA", caller_user_id="202")
    assert "sushi" not in res_person

    res_query = brain.recall_memory_tool(query="sushi", guild_id="guildA", caller_user_id="202")
    assert "alice" not in res_query
    assert "Tidak ada ingatan" in res_query


def testgenerate_with_tools_dispatches_recall_memory(temp_db, monkeypatch):
    store.store_message("cA1", "user", "hi", guild_id="guildA", user_id="101", author="alice")
    store.add_fact("user:101", "suka", "matcha", guild_id="guildA", confidence=0.9)

    calls = []

    def fake_chat_message(messages, tools=None, **kw):
        calls.append((list(messages), tools))
        if len(calls) == 1:
            assert any(t["function"]["name"] == "recall_memory" for t in (tools or []))
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "recall_memory",
                        "arguments": json.dumps({"person": "alice"}),
                    },
                }],
            }
        # Second round receives the tool output containing "matcha"
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "matcha" in tool_msgs[0]["content"]
        return {"role": "assistant", "content": "Alice suka matcha!", "tool_calls": None}

    monkeypatch.setattr(chat_mod.gemini, "chat_message", fake_chat_message)

    reply = chat_mod.generate_with_tools(
        [{"role": "user", "content": "Bob: mei-chan kamu ingat apa tentang alice?"}],
        guild_id="guildA",
        caller_user_id="202",
    )
    assert reply == "Alice suka matcha!"
    assert len(calls) == 2
