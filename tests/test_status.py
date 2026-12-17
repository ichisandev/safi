"""Tests for the live status message (reasoning + tool calls) shown while Safi works."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from telegram.error import BadRequest

from services.chatbot import chatbot
from services.chatbot import tools


def _call(name, args):
    return {"id": "c1", "function": {"name": name, "arguments": args}}


def test_describe_tool_call_lines():
    assert tools.describe_tool_call(_call("web_search", '{"query": "emas"}')) == "🔎 Mencari: emas"
    assert tools.describe_tool_call(_call("fetch_url", '{"url": "https://a.id"}')) == "📖 Membaca: https://a.id"
    assert tools.describe_tool_call(_call("recall_memory", "{}")) == "🧠 Mengingat…"
    assert tools.describe_tool_call(_call("web_search", "not json")) == "🔎 Mencari:"


def test_status_lines_include_reasoning_first():
    lines = tools.status_lines("Need web search.", [_call("web_search", '{"query": "emas"}')])
    assert lines == ["💭 Need web search.", "🔎 Mencari: emas"]
    assert tools.status_lines(None, [_call("log_feedback", "{}")]) == ["📝 Mencatat feedback"]


def test_generate_with_tools_reports_steps(monkeypatch):
    calls = []

    def fake_chat_message(convo, tools=None):
        calls.append(1)
        if len(calls) == 1:
            return {"content": "", "reasoning": "Need web search.",
                    "tool_calls": [_call("web_search", '{"query": "emas"}')]}
        return {"content": "Harganya naik.", "reasoning": "Answer now."}

    monkeypatch.setattr(tools.gemini, "chat_message", fake_chat_message)
    monkeypatch.setattr(tools.websearch, "search", lambda query, max_results=3: "hasil")

    steps = []
    reply = tools.generate_with_tools(
        [{"role": "user", "content": "emas?"}],
        on_step=lambda reasoning, calls_: steps.append(
            (reasoning, [c["function"]["name"] for c in calls_])),
    )
    assert reply == "Harganya naik."
    # Only tool rounds are reported; the final answer's reasoning is not.
    assert steps == [("Need web search.", ["web_search"])]


def _telegram_mocks():
    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()
    message = MagicMock()
    message.chat.id = 42
    message.reply_text = AsyncMock(return_value=status_msg)
    context = MagicMock()
    context.bot.send_message = AsyncMock()
    context.bot.send_chat_action = AsyncMock()
    return status_msg, message, context


def test_status_message_posted_then_edited_into_reply():
    status_msg, message, context = _telegram_mocks()

    async def run():
        steps, status = asyncio.Queue(), {"msg": None}
        task = asyncio.create_task(chatbot._run_status(message, context, steps, status))
        steps.put_nowait(["💭 need search", "🔎 Mencari: emas"])
        steps.put_nowait(["📖 Membaca: https://x.id"])
        steps.put_nowait(None)
        await task
        await chatbot._finish(message, context, status["msg"], "jawaban")

    asyncio.run(run())
    message.reply_text.assert_awaited_once_with("💭 need search\n🔎 Mencari: emas")
    assert [c.args[0] for c in status_msg.edit_text.await_args_list] == [
        "💭 need search\n🔎 Mencari: emas\n📖 Membaca: https://x.id",
        "jawaban",
    ]
    context.bot.send_message.assert_not_awaited()


def test_finish_without_status_falls_back_when_original_deleted():
    _, message, context = _telegram_mocks()
    message.reply_text = AsyncMock(side_effect=BadRequest("Message to be replied not found"))

    asyncio.run(chatbot._finish(message, context, None, "halo"))
    context.bot.send_message.assert_awaited_once_with(chat_id=42, text="halo")
