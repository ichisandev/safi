"""Tests for the pure URL-reading logic (no network, no LLM).

Covers URL extraction (dedup, trailing punctuation, cap), the SSRF host guard
(private/loopback refused, public allowed), and YouTube ID parsing across URL
shapes. Network fetch/transcript paths are not exercised here.
"""

import socket

import pytest

from services.chatbot import urlreader


# --------------------------------------------------------------------------- #
# extract_urls
# --------------------------------------------------------------------------- #

def test_extract_basic():
    assert urlreader.extract_urls("lihat https://example.com ya") == ["https://example.com"]


def test_extract_strips_trailing_punctuation():
    # A link at the end of a sentence must not keep the period.
    assert urlreader.extract_urls("cek https://example.com/page.") == ["https://example.com/page"]


def test_extract_dedup_and_order():
    text = "https://a.com dan https://b.com lalu https://a.com lagi"
    assert urlreader.extract_urls(text) == ["https://a.com", "https://b.com"]


def test_extract_caps_at_max():
    text = " ".join(f"https://s{i}.com" for i in range(10))
    assert len(urlreader.extract_urls(text)) == urlreader._MAX_URLS


def test_extract_ignores_non_http():
    assert urlreader.extract_urls("ftp://x.com and mailto:a@b.com") == []


# --------------------------------------------------------------------------- #
# SSRF host guard
# --------------------------------------------------------------------------- #

def _fake_getaddrinfo(addr):
    """Build a getaddrinfo stub that always resolves to ``addr``."""
    return lambda host, *a, **k: [(socket.AF_INET, None, None, "", (addr, 0))]


def test_guard_refuses_loopback(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    assert urlreader._is_public_host("evil.local") is False


def test_guard_refuses_private(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("192.168.1.10"))
    assert urlreader._is_public_host("intranet") is False


def test_guard_refuses_link_local_metadata(monkeypatch):
    # 169.254.169.254 is the classic cloud metadata SSRF target.
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("169.254.169.254"))
    assert urlreader._is_public_host("metadata") is False


def test_guard_allows_public(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
    assert urlreader._is_public_host("example.com") is True


def test_guard_refuses_unresolvable(monkeypatch):
    def boom(*a, **k):
        raise socket.gaierror("no such host")
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    assert urlreader._is_public_host("nope.invalid") is False


# --------------------------------------------------------------------------- #
# YouTube ID parsing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("url,expected", [
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/shorts/abc123XYZ_-", "abc123XYZ_-"),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=30s", "dQw4w9WgXcQ"),
    ("https://example.com/watch?v=notyoutube", None),
    ("https://youtube.com/", None),
])
def test_youtube_id(url, expected):
    assert urlreader._youtube_id(url) == expected


# --------------------------------------------------------------------------- #
# fetch_one input validation (no network for the invalid cases)
# --------------------------------------------------------------------------- #

def test_fetch_one_rejects_non_url():
    msg = urlreader.fetch_one("not a url")
    assert "bukan URL" in msg


def test_fetch_one_rejects_empty():
    assert "bukan URL" in urlreader.fetch_one("")


def test_fetch_one_refuses_private_host(monkeypatch):
    # Must not fetch an internal address even if syntactically a URL.
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    msg = urlreader.fetch_one("http://internal.local/admin")
    assert "Tidak bisa membaca" in msg


# --------------------------------------------------------------------------- #
# Open Graph / meta fallback (JS-rendered pages like Threads/IG/X)
# --------------------------------------------------------------------------- #

def test_og_meta_title_and_description():
    html = (
        '<meta property="og:title" content="@user on Threads">'
        '<meta property="og:description" content="hello &amp; welcome">'
    )
    out = urlreader._og_meta(html)
    assert out == "@user on Threads\nhello & welcome"  # entities decoded


def test_og_meta_attr_order_and_twitter_fallback():
    # content-before-name order, and twitter:* used when og:* absent.
    html = '<meta content="just a tweet body" name="twitter:description">'
    assert urlreader._og_meta(html) == "just a tweet body"


def test_og_meta_none_when_absent():
    assert urlreader._og_meta("<html><body>no meta here</body></html>") is None


# --------------------------------------------------------------------------- #
# Headless browser render: gated off by default (never launches unless enabled)
# --------------------------------------------------------------------------- #

def test_render_disabled_returns_none(monkeypatch):
    # With the flag off, _render_page must be a no-op (no browser launch attempt).
    monkeypatch.setattr(urlreader, "_BROWSER_ENABLED", False)
    assert urlreader._render_page("https://example.com") is None
