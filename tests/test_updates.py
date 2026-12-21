"""Unit tests for the Safi performance, streaming, and memory updates."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

from memory import store
from services.chatbot import brain, chatbot, gemini, tools


def test_parallel_tool_execution_preserves_order(monkeypatch):
    barrier = threading.Barrier(2, timeout=2.0)

    def fake_execute(name, raw_args, **kw):
        args = json.loads(raw_args)
        barrier.wait()
        return f"res-{args['n']}"

    monkeypatch.setattr(tools, "_execute_tool", fake_execute)

    seen_convos = []
    round_num = {"i": 0}

    def fake_chat_message(convo, **kw):
        seen_convos.append(list(convo))
        if round_num["i"] == 0:
            round_num["i"] += 1
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "function": {"name": "calculate", "arguments": json.dumps({"n": 1})}},
                    {"id": "c2", "function": {"name": "calculate", "arguments": json.dumps({"n": 2})}},
                ],
            }
        return {"role": "assistant", "content": "done"}

    monkeypatch.setattr(gemini, "chat_message", fake_chat_message)

    reply = tools.generate_with_tools([{"role": "user", "content": "hi"}])
    assert reply == "done"
    tool_msgs = [m for m in seen_convos[-1] if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in tool_msgs] == [
        ("c1", "res-1"),
        ("c2", "res-2"),
    ]


def test_generate_with_tools_uses_stream_when_on_delta(monkeypatch):
    deltas = []

    def fake_stream(convo, **kw):
        if kw.get("on_delta"):
            kw["on_delta"]("Halo ")
            kw["on_delta"]("Halo Safi")
        return {"role": "assistant", "content": "Halo Safi"}

    monkeypatch.setattr(gemini, "STREAM_ENABLED", True)
    monkeypatch.setattr(gemini, "chat_stream", fake_stream)

    reply = tools.generate_with_tools(
        [{"role": "user", "content": "hi"}],
        on_delta=lambda t: deltas.append(t),
    )
    assert reply == "Halo Safi"
    assert deltas == ["Halo ", "Halo Safi"]


def test_extract_facts_includes_context_predicates_and_fast_model(tmp_path, monkeypatch):
    store.init(str(tmp_path / "mem.db"))
    try:
        store.store_message("ch1", "user", "kamu tinggal di mana?", guild_id="g1", user_id="u2", author="Budi")
        store.store_message("ch1", "user", "aku sekarang di Bandung", guild_id="g1", user_id="u1", author="Ichi")
        store.add_fact("user:u1", "tinggal di", "Jakarta", guild_id="g1")

        captured = {}

        def fake_chat(messages, **kw):
            captured["messages"] = messages
            captured["model"] = kw.get("model")
            return '[{"predicate": "tinggal di", "object": "Bandung"}]'

        monkeypatch.setattr(gemini, "FAST_MODEL", "fast-safi-model")
        monkeypatch.setattr(gemini, "chat", fake_chat)

        n = brain.extract_facts("u1", "g1", "aku sekarang di Bandung", channel_id="ch1")
        assert n == 1
        assert captured["model"] == "fast-safi-model"
        user_msg = captured["messages"][1]["content"]
        assert "kamu tinggal di mana?" in user_msg
        assert "tinggal di" in user_msg
        facts = store.facts_for("user:u1")
        assert [f["object"] for f in facts if f["predicate"] == "tinggal di"] == ["Bandung"]
    finally:
        store.close()


def test_maybe_compact_serializes_per_channel(tmp_path, monkeypatch):
    store.init(str(tmp_path / "compact.db"))
    try:
        from utils import config
        monkeypatch.setattr(config, "SUMMARY_THRESHOLD", 4)
        monkeypatch.setattr(config, "SUMMARY_BATCH", 3)

        for i in range(4):
            store.store_message("ch_lock", "user", f"pesan nomor {i}", guild_id="g1", user_id="u1", author="A")

        llm_calls = []

        def slow_chat(messages, **kw):
            llm_calls.append(kw.get("model"))
            time.sleep(0.05)
            return "Ringkasan padat"

        monkeypatch.setattr(gemini, "FAST_MODEL", "fast-compact")
        monkeypatch.setattr(gemini, "chat", slow_chat)

        t1 = threading.Thread(target=brain.maybe_compact, args=("ch_lock",))
        t2 = threading.Thread(target=brain.maybe_compact, args=("ch_lock",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert llm_calls == ["fast-compact"]
        assert store.get_summary("ch_lock") == "Ringkasan padat"
    finally:
        store.close()


def test_photo_of_supports_image_document():
    doc = SimpleNamespace(file_id="f1", file_name="screenshot.png", mime_type="image/png")
    msg = SimpleNamespace(photo=[], document=doc, reply_to_message=None)
    assert asyncio.run(chatbot._photo_of(msg)) is doc


def test_urlreader_and_websearch_ttl_cache(monkeypatch):
    from services.chatbot import urlreader, websearch

    urlreader.clear_cache()
    page_calls = []
    monkeypatch.setattr(urlreader, "_read_page", lambda u: page_calls.append(u) or "isi halaman")
    assert urlreader.fetch_one("https://example.com/cached") == "isi halaman"
    assert urlreader.fetch_one("https://example.com/cached") == "isi halaman"
    assert len(page_calls) == 1

    websearch.clear_cache()
    search_calls = []
    monkeypatch.setattr(
        websearch, "_search_searxng",
        lambda q, n: search_calls.append(q) or [{"title": "T", "url": "https://a.example", "body": "B"}],
    )
    monkeypatch.setattr(websearch, "_fetch_pages", lambda res, n: {})
    assert "B" in websearch.search("cuaca jakarta")
    assert "B" in websearch.search("  CUACA  jakarta ")
    assert len(search_calls) == 1


def test_persisted_model_backup_and_cooldown(tmp_path):
    from routers import message_router
    from utils import metrics

    db_file = str(tmp_path / "safi.db")
    store.init(db_file)
    try:
        gemini.set_model("openai/gpt-4o-mini")
        assert store.get_setting("llm_model") == "openai/gpt-4o-mini"
        gemini._current_model = gemini.MODEL
        assert gemini.load_persisted_model() == "openai/gpt-4o-mini"
        gemini.reset_model()
        assert store.get_setting("llm_model") is None

        bdir = str(tmp_path / "backups")
        store.backup_db(bdir, keep=2)
        store.backup_db(bdir, keep=2)
        store.backup_db(bdir, keep=2)
        assert len(list((tmp_path / "backups").glob("safi_*.db"))) == 2
    finally:
        store.close()

    assert message_router.should_respond(None, 10.0) is True
    assert message_router.should_respond(10.0, 11.5) is False
    assert message_router.should_respond(10.0, 13.0) is True

    metrics.reset()
    metrics.record_llm(150.0, prompt_tokens=80, completion_tokens=40, ok=True)
    snap = metrics.snapshot()["llm"]
    assert snap["calls"] == 1
    assert snap["prompt_tokens"] == 80
    assert snap["completion_tokens"] == 40
    assert snap["avg_latency_ms"] == 150.0


def test_urlreader_blocks_ssrf_redirect(monkeypatch):
    import httpx
    from services.chatbot import urlreader

    monkeypatch.setattr(
        urlreader,
        "_is_public_host",
        lambda host: host == "public.example",
    )

    class _FakeResp:
        def __init__(self, status_code, headers=None, content=b""):
            self.status_code = status_code
            self.headers = headers or {}
            self.content = content
            self.encoding = "utf-8"

        @property
        def is_redirect(self):
            return 300 <= self.status_code < 400

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)

    requested = []

    class _FakeClient:
        def __init__(self, **kwargs):
            assert kwargs.get("follow_redirects") is False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            requested.append(url)
            return _FakeResp(302, headers={"location": "http://127.0.0.1:8080/internal"})

    monkeypatch.setattr(urlreader.httpx, "Client", _FakeClient)
    assert urlreader._read_page("https://public.example/start") is None
    assert requested == ["https://public.example/start"]


def test_gemini_fallback_and_non_retryable_4xx(monkeypatch):
    import httpx
    from utils import metrics

    monkeypatch.setattr(gemini, "FALLBACK_MODELS", ["fallback-model"])
    monkeypatch.setattr(gemini, "_MAX_RETRIES", 3)
    monkeypatch.setattr(gemini.time, "sleep", lambda _: None)

    seen_models = []

    class _FakeClient:
        def post(self, url, json=None, headers=None, timeout=None):
            seen_models.append(json["model"])
            req = httpx.Request("POST", url)
            if json["model"] == "primary-model":
                return httpx.Response(404, request=req)
            return httpx.Response(
                200,
                request=req,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "ok from fallback"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                },
            )

    monkeypatch.setattr(gemini, "_get_client", lambda: _FakeClient())
    metrics.reset()
    msg = gemini.chat_message([{"role": "user", "content": "hi"}], model="primary-model")
    assert msg == {"role": "assistant", "content": "ok from fallback"}
    assert seen_models == ["primary-model", "fallback-model"]
    snap = metrics.snapshot()["llm"]
    assert snap["prompt_tokens"] == 12
    assert snap["completion_tokens"] == 6


def test_model_switch_admin_gate_and_reset(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from services.embed_component import memory_cmds, model_switch

    store.init(str(tmp_path / "safi_model.db"))
    try:
        replies = []

        class _FakeMsg:
            async def reply_text(self, text, **kwargs):
                replies.append(text)

        async def _deny(*args, **kwargs):
            return False

        async def _allow(*args, **kwargs):
            return True

        upd = SimpleNamespace(message=_FakeMsg(), effective_chat=SimpleNamespace(id=1))
        ctx = SimpleNamespace(args=["openai/gpt-4o-mini"], bot=None)

        monkeypatch.setattr(memory_cmds, "_is_admin", _deny)
        asyncio.run(model_switch.main(upd, ctx))
        assert "admin" in replies[-1].lower()
        assert store.get_setting("llm_model") is None

        monkeypatch.setattr(memory_cmds, "_is_admin", _allow)
        asyncio.run(model_switch.main(upd, ctx))
        assert gemini.get_model() == "openai/gpt-4o-mini"

        ctx_reset = SimpleNamespace(args=["reset"], bot=None)
        asyncio.run(model_switch.main(upd, ctx_reset))
        assert gemini.get_model() == gemini.MODEL
        assert store.get_setting("llm_model") is None
    finally:
        store.close()


def test_embeddings_backfill_missing(tmp_path, monkeypatch):
    from services.chatbot import embeddings

    store.init(str(tmp_path / "emb.db"))
    try:
        f1 = store.remember("user:1", "likes", "ramen", guild_id="g1")
        f2 = store.remember("user:1", "lives_in", "jakarta", guild_id="g1")
        store.set_fact_embedding(f1, [1.0, 0.0])

        missing = store.facts_without_embeddings(limit=10)
        assert [m["id"] for m in missing] == [f2]

        monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-test")
        monkeypatch.setattr(embeddings, "embed_text", lambda text: [0.5, 0.5])
        count = embeddings.backfill_missing_embeddings(limit=10)
        assert count == 1
        assert store.facts_without_embeddings(limit=10) == []
    finally:
        store.close()


def test_chunk_text_preserves_code_fences():
    from services.chatbot.chatbot import chunk_text

    body = "Intro\n\n```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```\nOutro"
    parts = chunk_text(body, width=120)
    assert len(parts) >= 3
    assert all(len(p) <= 120 for p in parts)
    for p in parts:
        assert p.count("```") % 2 == 0
    assert parts[1].startswith("```python\n")


def test_tool_timeout_and_output_cap(monkeypatch):
    import time
    from services.chatbot import tools

    monkeypatch.setattr(tools, "_TOOL_TIMEOUT_S", 0.15)
    monkeypatch.setattr(tools, "_MAX_TOOL_RESULT_CHARS", 50)

    def _fake_exec(name, args_json, **kwargs):
        if name == "slow_tool":
            time.sleep(0.5)
            return "too late"
        return "x" * 200

    monkeypatch.setattr(tools, "_execute_tool", _fake_exec)

    captured_tool_msgs = []
    calls = {"n": 0}

    def _fake_chat(messages, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "slow_tool", "arguments": "{}"}},
                    {"id": "t2", "type": "function", "function": {"name": "big_tool", "arguments": "{}"}},
                ],
            }
        captured_tool_msgs.extend(m for m in messages if m.get("role") == "tool")
        return {"role": "assistant", "content": "selesai"}

    monkeypatch.setattr(gemini, "chat_message", _fake_chat)
    out = tools.generate_with_tools([{"role": "user", "content": "hi"}])
    assert out == "selesai"
    assert len(captured_tool_msgs) == 2
    assert "batas waktu" in captured_tool_msgs[0]["content"]
    assert "dipotong" in captured_tool_msgs[1]["content"]
    assert len(captured_tool_msgs[1]["content"]) < 100


def test_prompt_budget_trims_oldest_history_and_extra():
    from services.chatbot import brain

    sys_parts = ["persona", "extra " + "E" * 2000]
    history = [
        {"role": "user", "content": "old1 " + "A" * 600},
        {"role": "assistant", "content": "old2 " + "B" * 600},
        {"role": "user", "content": "latest question"},
    ]
    sp, hist = brain._apply_prompt_budget(sys_parts, history, extra_idx=1, budget=1000)
    assert len(hist) == 1
    assert hist[0]["content"] == "latest question"
    assert "konteks dipotong" in sp[1]


def test_logger_redacts_secrets(monkeypatch):
    from utils.logger import redact_secrets

    monkeypatch.setenv("LLM_API_KEY", "my-super-secret-api-key-999")
    raw = (
        "Authorization: Bearer abcdef1234567890 "
        "key=sk-or-v1-abcdef1234567890 "
        "url=https://api.telegram.org/bot12345678:AAH1234567890abcdefghij/sendMessage "
        "env=my-super-secret-api-key-999"
    )
    cleaned = redact_secrets(raw)
    assert "abcdef1234567890" not in cleaned
    assert "AAH1234567890abcdefghij" not in cleaned
    assert "my-super-secret-api-key-999" not in cleaned
    assert "[REDACTED]" in cleaned


def test_manage_persona_overlay_and_prompt(tmp_path):
    import json
    from memory import store
    from services.chatbot import brain, tools

    store.init(str(tmp_path / "persona_overlay.db"))
    try:
        # 1. DM user (guild_id=None) can set, show, and reset without admin
        res_set = tools._execute_tool(
            "manage_persona",
            json.dumps({"persona": "Berbicaralah seperti bajak laut yang ceria."}),
            guild_id=None,
            channel_id="dm-1",
            caller_user_id="u1",
            is_admin=False,
        )
        assert "berhasil disimpan" in res_set
        assert store.get_persona_overlay("dm-1") == "Berbicaralah seperti bajak laut yang ceria."
        assert store.get_persona_overlay("dm-2") is None

        # 2. build_messages injects overlay into system prompt for dm-1, not dm-2
        msgs_dm1 = brain.build_messages(
            channel_id="dm-1", guild_id=None, user_id="u1", current_text="halo"
        )
        assert "bajak laut yang ceria" in msgs_dm1[0]["content"]
        msgs_dm2 = brain.build_messages(
            channel_id="dm-2", guild_id=None, user_id="u2", current_text="halo"
        )
        assert "bajak laut yang ceria" not in msgs_dm2[0]["content"]

        # 3. Reset removes overlay
        res_reset = tools._execute_tool(
            "manage_persona",
            json.dumps({"reset": True}),
            guild_id=None,
            channel_id="dm-1",
            caller_user_id="u1",
            is_admin=False,
        )
        assert "direset" in res_reset
        assert store.get_persona_overlay("dm-1") is None

        # 4. In a group chat, non-admin is blocked from set/reset, admin is allowed
        res_denied = tools._execute_tool(
            "manage_persona",
            json.dumps({"persona": "tsundere"}),
            guild_id="g1",
            channel_id="c1",
            caller_user_id="u2",
            is_admin=False,
        )
        assert "admin" in res_denied.lower()
        assert store.get_persona_overlay("c1") is None

        res_admin = tools._execute_tool(
            "manage_persona",
            json.dumps({"persona": "tsundere"}),
            guild_id="g1",
            channel_id="c1",
            caller_user_id="u1",
            is_admin=True,
        )
        assert "berhasil disimpan" in res_admin
        assert store.get_persona_overlay("c1") == "tsundere"

        # Non-admin can still show
        res_show = tools._execute_tool(
            "manage_persona",
            json.dumps({"show": True}),
            guild_id="g1",
            channel_id="c1",
            caller_user_id="u2",
            is_admin=False,
        )
        assert "tsundere" in res_show
    finally:
        store.close()
