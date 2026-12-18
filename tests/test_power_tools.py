"""Unit tests for Category A power tools (analyze_youtube, deep_research, run_python_sandbox, export_file)."""

import json

from services.chatbot import power_tools, tools


def test_analyze_youtube_short_and_long(monkeypatch):
    power_tools.clear_caches()
    assert "bukan tautan YouTube" in power_tools.analyze_youtube("https://example.com/nope")

    short_segs = [
        {"start": 0.0, "text": "Halo semua selamat datang"},
        {"start": 65.0, "text": "Di menit pertama kita bahas Docker"},
    ]
    monkeypatch.setattr(power_tools, "_fetch_youtube_segments", lambda vid: short_segs)
    res = power_tools.analyze_youtube("https://youtu.be/abc12345")
    assert "[00:00]" in res
    assert "[01:05]" in res
    assert "Docker" in res

    power_tools.clear_caches()
    long_segs = [{"start": i * 35.0, "text": f"Topik ke-{i} " + ("kata " * 40)} for i in range(60)]
    monkeypatch.setattr(power_tools, "_fetch_youtube_segments", lambda vid: long_segs)

    llm_calls = []

    def _fake_chat(messages, **kwargs):
        llm_calls.append(kwargs.get("model"))
        return "- [01:10] Poin penting dari bagian ini"

    res_long = power_tools.analyze_youtube(
        "https://www.youtube.com/watch?v=longvid99",
        question="bahas apa?",
        llm_chat_fn=_fake_chat,
        fast_model="fast-test-model",
    )
    assert len(llm_calls) >= 2
    assert all(m == "fast-test-model" for m in llm_calls)
    assert "Bagian 1" in res_long


def test_deep_research_dedups_and_fetches(monkeypatch):
    def _fake_raw(q, max_results=5):
        if "a" in q.lower():
            return [
                {"title": "Doc A", "url": "https://a.example/1", "body": "snip A"},
                {"title": "Shared", "url": "https://shared.example/x", "body": "snip S"},
            ]
        return [
            {"title": "Shared Dup", "url": "https://shared.example/x", "body": "dup"},
            {"title": "Doc B", "url": "https://b.example/2", "body": "snip B"},
        ]

    fetched = []

    def _fake_fetch(url):
        fetched.append(url)
        return f"Full content for {url}"

    monkeypatch.setattr(power_tools, "_raw_search_hits", _fake_raw)
    monkeypatch.setattr(power_tools.urlreader, "fetch_one", _fake_fetch)

    out = power_tools.deep_research("Perbandingan A vs B", queries=["query A", "query B"], max_sources=5)
    assert len(fetched) == 3
    assert "[1] Doc A" in out
    assert "[2] Shared" in out
    assert "[3] Doc B" in out
    assert "Full content for https://a.example/1" in out


def test_run_python_sandbox_math_security_and_image(monkeypatch):
    out, img = power_tools.run_python_sandbox("import math, json\nprint(json.dumps({'v': math.factorial(6)}))")
    assert '{"v": 720}' in out
    assert img is None

    monkeypatch.setenv("LLM_API_KEY", "super-secret-token-xyz")
    out_sec, _ = power_tools.run_python_sandbox(
        "import os\nprint('KEY=', os.environ.get('LLM_API_KEY'))\nimport socket"
    )
    assert "super-secret-token-xyz" not in out_sec
    assert "KEY= None" in out_sec
    assert "diblokir" in out_sec

    pending = []
    code = (
        "with open('output.png', 'wb') as f:\n"
        "    f.write(b'\\x89PNG\\r\\n\\x1a\\nfake-png-bytes')\n"
        "print('chart ok')\n"
    )
    res = tools._execute_tool(
        "run_python_sandbox",
        json.dumps({"code": code}),
        pending_actions=pending,
    )
    assert "chart ok" in res
    assert len(pending) == 1
    assert pending[0]["type"] == "image"
    assert pending[0]["bytes"].startswith(b"\x89PNG")


def test_export_file_sanitization_and_dispatch():
    pending = []
    res = tools._execute_tool(
        "export_file",
        json.dumps({"filename": "../../laporan_2026.md", "content": "# Laporan\nIsi riset."}),
        pending_actions=pending,
    )
    assert "laporan_2026.md" in res
    assert len(pending) == 1
    assert pending[0]["type"] == "file"
    assert pending[0]["filename"] == "laporan_2026.md"
    assert pending[0]["bytes"] == b"# Laporan\nIsi riset."

    msg, act = power_tools.export_file("script.sh", "echo hi")
    assert act["filename"] == "script.txt"


def test_generate_image_env_fallback_multiformat_and_strip_names(monkeypatch):
    import base64
    import httpx
    from services.embed_component import generate_image

    # Word-boundary name stripping preserves coffee/profile/scifi
    assert generate_image._strip_names("Safi gambarin coffee profile scifi") == "gambarin coffee profile scifi"

    png_bytes = b"\x89PNG\r\n\x1a\nfake-image"
    b64_png = base64.b64encode(png_bytes).decode()

    monkeypatch.setenv("IMAGE_BASE_URL", "")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example/v1/")
    monkeypatch.setenv("IMAGE_API_KEY", "")
    monkeypatch.setenv("LLM_API_KEY", "k-fallback")
    monkeypatch.setenv("IMAGE_MODEL", "test-img-model")
    base_url, api_key, model = generate_image._resolve_config()
    assert base_url == "https://api.example/v1"
    assert api_key == "k-fallback"
    assert model == "test-img-model"

    # 1. Non-OpenRouter gateway tries /images/generations first (avoids LiteLLM 404 cooldown)
    generate_image._endpoint_preference.clear()
    seen_images_first = []

    def _post_images_first(url, **kwargs):
        seen_images_first.append(url)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"data": [{"b64_json": b64_png, "revised_prompt": "a cute cat"}]},
        )

    monkeypatch.setattr(generate_image.httpx, "post", _post_images_first)
    img0, cap0 = generate_image.generate_image_bytes("cat")
    assert img0 == png_bytes
    assert cap0 == "a cute cat"
    assert seen_images_first == ["https://api.example/v1/images/generations"]

    # 2. Gemini / OpenRouter model tries /chat/completions first & parses multimodal list
    generate_image._endpoint_preference.clear()
    monkeypatch.setenv("IMAGE_MODEL", "google/gemini-2.5-flash-image")

    def _post_multimodal(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{
                    "message": {
                        "content": [
                            {"type": "text", "text": "Ini gambarnya"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                        ]
                    }
                }]
            },
        )

    monkeypatch.setattr(generate_image.httpx, "post", _post_multimodal)
    img, cap = generate_image.generate_image_bytes("cat")
    assert img == png_bytes
    assert cap == "Ini gambarnya"

    # 3. HTTP 400 on chat/completions falls back to /images/generations + 429 retries once
    generate_image._endpoint_preference.clear()
    monkeypatch.setattr(generate_image.time, "sleep", lambda _: None)
    seen_urls = []

    def _post_fallback(url, **kwargs):
        seen_urls.append(url)
        req = httpx.Request("POST", url)
        if url.endswith("/chat/completions"):
            return httpx.Response(400, request=req, json={"error": "modalities not supported"})
        if seen_urls.count(url) == 1:
            return httpx.Response(429, request=req, json={"error": {"message": "Try again in 5 seconds"}})
        return httpx.Response(
            200,
            request=req,
            json={"data": [{"b64_json": b64_png, "revised_prompt": "a cute cat"}]},
        )

    monkeypatch.setattr(generate_image.httpx, "post", _post_fallback)
    img2, cap2 = generate_image.generate_image_bytes("cat")
    assert img2 == png_bytes
    assert cap2 == "a cute cat"
    assert seen_urls == [
        "https://api.example/v1/chat/completions",
        "https://api.example/v1/images/generations",
        "https://api.example/v1/images/generations",
    ]

    # 3. Private URL in image ref is refused (SSRF guard)
    monkeypatch.setattr(generate_image.urlreader, "_is_public_host", lambda h: False)
    assert generate_image._decode_image_ref("http://127.0.0.1:8080/secret.png") is None


def test_delete_my_message_tool_and_handler():
    import asyncio
    from types import SimpleNamespace
    from services.chatbot import chatbot

    pending = []
    out = tools._execute_tool(
        "delete_my_message",
        json.dumps({"count": 99, "target": "recent"}),
        pending_actions=pending,
    )
    assert "Siap menghapus 5" in out
    assert pending == [{"type": "delete_bot_messages", "count": 5, "target": "recent"}]

    chatbot._SENT_BOT_MSGS.clear()
    chatbot._track_sent_message("chat1", SimpleNamespace(message_id=101))
    chatbot._track_sent_message("chat1", SimpleNamespace(message_id=102))

    deleted = []

    class _FakeBot:
        id = 777

        async def delete_message(self, chat_id, message_id):
            deleted.append((chat_id, message_id))

    msg = SimpleNamespace(
        message_id=105,
        chat=SimpleNamespace(id="chat1"),
        reply_to_message=None,
    )
    ctx = SimpleNamespace(bot=_FakeBot())
    n = asyncio.run(chatbot._delete_own_messages(msg, ctx, "chat1", count=1, target="recent"))
    assert n == 1
    assert deleted == [("chat1", 102)]
