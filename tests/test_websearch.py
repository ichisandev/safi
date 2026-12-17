"""Tests for services.chatbot.websearch (browser primary, ddgs fallback)."""

from services.chatbot import websearch
import pytest


@pytest.fixture(autouse=True)
def _no_searxng(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)

import base64

_ENC = "a1" + base64.urlsafe_b64encode(b"https://example.com/a").decode().rstrip("=")

SAMPLE = f"""
<html><body><ol id="b_results">
<li class="b_ad"><h2><a href="https://ad.example">Ad</a></h2><p>buy now</p></li>
<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u={_ENC}&amp;ntb=1">First</a></h2>
  <div class="b_caption"><p class="b_lineclamp2">First snippet</p></div></li>
<li class="b_algo"><h2><a href="https://example.org/b">Second</a></h2>
  <div class="b_caption"><p>Second snippet</p></div></li>
<li class="b_algo"><h2><a href="https://example.net/c">Third</a></h2>
  <p class="b_lineclamp3">Third snippet</p></li>
</ol></body></html>
"""


def test_parse_skips_ads_decodes_url_and_caps():
    res = websearch._parse_bing_html(SAMPLE, max_results=2)
    assert [r["title"] for r in res] == ["First", "Second"]
    assert res[0]["url"] == "https://example.com/a"
    assert res[0]["body"] == "First snippet"
    assert res[1]["body"] == "Second snippet"


def test_parse_snippet_without_caption_div():
    res = websearch._parse_bing_html(SAMPLE, max_results=3)
    assert res[2]["body"] == "Third snippet"


def test_parse_empty_page():
    assert websearch._parse_bing_html("<html><body>captcha</body></html>") == []
    assert websearch._parse_bing_html("") == []


def _boom(*a, **k):
    raise AssertionError("ddgs should not be called")


def test_browser_result_used_without_ddgs(monkeypatch):
    monkeypatch.setattr(websearch, "_search_browser", lambda q, n=3: [{"title": "T", "body": "B"}])
    monkeypatch.setattr(websearch, "_search_ddgs", _boom)
    assert websearch.search("x") == "[T]\nB"


def test_falls_back_when_browser_returns_none(monkeypatch):
    monkeypatch.setattr(websearch, "_search_browser", lambda q, n=3: None)
    monkeypatch.setattr(websearch, "_search_ddgs", lambda q, n=3: [{"title": "D", "body": "E"}])
    assert websearch.search("x") == "[D]\nE"


def test_falls_back_when_browser_raises(monkeypatch):
    def raiser(q, n=3):
        raise RuntimeError("down")

    monkeypatch.setattr(websearch, "_search_browser", raiser)
    monkeypatch.setattr(websearch, "_search_ddgs", lambda q, n=3: [{"title": "D", "body": "E"}])
    assert websearch.search("x") == "[D]\nE"


def test_none_when_all_fail(monkeypatch):
    monkeypatch.setattr(websearch, "_search_browser", lambda q, n=3: None)
    monkeypatch.setattr(websearch, "_search_ddgs", lambda q, n=3: None)
    assert websearch.search("x") is None


def test_browser_disabled_skips_browser(monkeypatch):
    monkeypatch.setenv("ENABLE_BROWSER", "0")
    assert websearch._search_browser("x") is None


def test_browser_search_with_mocked_playwright(monkeypatch):
    import sys
    import types

    closed = []

    class Page:
        def goto(self, url, **kw):
            assert url.startswith("https://www.bing.com/search?q=hello+world")

        def content(self):
            return SAMPLE

    class Ctx:
        def new_page(self):
            return Page()

        def close(self):
            closed.append("ctx")

    class Browser:
        def new_context(self, **kw):
            return Ctx()

        def close(self):
            closed.append("browser")

    class PW:
        chromium = types.SimpleNamespace(connect_over_cdp=lambda *a, **k: Browser())

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    mod = types.ModuleType("playwright.sync_api")
    mod.sync_playwright = lambda: PW()
    monkeypatch.setitem(sys.modules, "playwright", types.ModuleType("playwright"))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", mod)
    monkeypatch.setenv("ENABLE_BROWSER", "1")
    res = websearch._search_browser("hello world", 3)
    assert [r["title"] for r in res] == ["First", "Second", "Third"]
    assert closed == ["ctx", "browser"]


def test_search_attaches_top_page_content(monkeypatch):
    from services.chatbot import urlreader

    results = [
        {"title": "A", "body": "a snip", "url": "https://a.example"},
        {"title": "B", "body": "b snip", "url": "https://b.example"},
        {"title": "C", "body": "c snip", "url": "https://c.example"},
    ]
    fetched = []

    def fake_fetch(url):
        fetched.append(url)
        if url == "https://b.example":
            return "Tidak bisa membaca https://b.example (gagal)."
        return "x" * 5000

    monkeypatch.setattr(websearch, "_search_browser", lambda q, n=3: results)
    monkeypatch.setattr(urlreader, "fetch_one", fake_fetch)
    out = websearch.search("q")
    assert sorted(fetched) == ["https://a.example", "https://b.example"]  # top 2 only
    blocks = out.split("\n\n")
    assert blocks[0].startswith("[A]\nhttps://a.example\na snip\nIsi halaman:\n")
    assert blocks[0].endswith("Isi halaman:\n" + "x" * websearch._PAGE_CHARS)
    assert "Isi halaman" not in blocks[1]  # failed fetch skipped
    assert blocks[2] == "[C]\nhttps://c.example\nc snip"


def test_search_uses_ddgs_href_and_survives_fetch_errors(monkeypatch):
    from services.chatbot import urlreader

    def boom(url):
        raise RuntimeError("down")

    monkeypatch.setattr(websearch, "_search_browser", lambda q, n=3: None)
    monkeypatch.setattr(websearch, "_search_ddgs",
                        lambda q, n=3: [{"title": "D", "body": "E", "href": "https://d.example"}])
    monkeypatch.setattr(urlreader, "fetch_one", boom)
    assert websearch.search("x") == "[D]\nhttps://d.example\nE"


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


def test_searxng_unset_returns_none():
    assert websearch._search_searxng("x") is None


def test_searxng_maps_results(monkeypatch):
    import httpx

    seen = {}

    def fake_get(url, params=None, timeout=None):
        seen.update(url=url, params=params)
        return _Resp({"results": [
            {"title": "No URL", "content": "skip"},
            {"title": "A", "content": " a body ", "url": "https://a.example"},
            {"title": "B", "url": "https://b.example"},
            {"title": "C", "content": "c", "url": "https://c.example"},
        ]})

    monkeypatch.setenv("SEARXNG_URL", "http://searxng:8080/")
    monkeypatch.setattr(httpx, "get", fake_get)
    res = websearch._search_searxng("hello", 2)
    assert seen == {"url": "http://searxng:8080/search", "params": {"q": "hello", "format": "json"}}
    assert res == [{"title": "A", "body": "a body", "url": "https://a.example"},
                   {"title": "B", "body": "", "url": "https://b.example"}]


def test_searxng_errors_and_empty_return_none(monkeypatch):
    import httpx

    monkeypatch.setenv("SEARXNG_URL", "http://searxng:8080")
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp({}, 502))
    assert websearch._search_searxng("x") is None
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Resp({"results": []}))
    assert websearch._search_searxng("x") is None


def test_searxng_first_then_fallbacks(monkeypatch):
    calls = []

    def backend(name, out):
        def f(q, n=3):
            calls.append(name)
            return out
        return f

    monkeypatch.setattr(websearch, "_search_searxng", backend("sx", [{"title": "S", "body": "s"}]))
    monkeypatch.setattr(websearch, "_search_browser", backend("lp", [{"title": "L", "body": "l"}]))
    monkeypatch.setattr(websearch, "_search_ddgs", backend("dd", None))
    assert websearch.search("x") == "[S]\ns"
    assert calls == ["sx"]

    calls.clear()
    monkeypatch.setattr(websearch, "_search_searxng", backend("sx", None))
    assert websearch.search("x") == "[L]\nl"
    assert calls == ["sx", "lp"]
