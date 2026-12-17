"""Read-only URL fetching: turn links in a message into text context for the LLM.

Same idea as the agent-reach skill (read a link, hand back its text) but sized
for an unattended container bot: no browser, no logins. Public pages are fetched
with httpx and reduced to main text with trafilatura; YouTube links use the
transcript API. Login-walled sites (Xiaohongshu, X, ...) are out of scope here.

Security: the bot runs with host networking, so URL fetching is an SSRF surface.
We only allow http(s), resolve the host, and refuse private/loopback/link-local
addresses. Size, count and time are all bounded.
"""

import html as _html
import os
import ipaddress
import re
import socket
import threading
import time
from urllib.parse import urljoin, urlparse

import httpx

from utils.logger import logger

# Max distinct URLs extract_urls returns; chars kept per fetched URL.
_MAX_URLS = 3
_PER_URL_CHARS = 4000
_HTTP_TIMEOUT = 15.0
_MAX_BYTES = 2_000_000  # don't download huge bodies
_MAX_REDIRECTS = 5

# Headless-browser last-resort render (for JS-only pages). OFF unless the env flag
# is set; renders via a Lightpanda CDP server (a lightweight headless browser run
# as a sidecar), not an in-process Chromium. Falls back to static+OG otherwise.
_BROWSER_ENABLED = os.environ.get("ENABLE_BROWSER", "0").lower() in ("1", "true", "yes", "on")
_LIGHTPANDA_CDP = os.environ.get("LIGHTPANDA_CDP", "ws://127.0.0.1:9222")
_BROWSER_TIMEOUT_MS = 25_000

_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "music.youtube.com"}
_UA = "Mozilla/5.0 (compatible; safi/2.0)"


def extract_urls(text: str) -> list[str]:
    """Return up to _MAX_URLS distinct http(s) URLs found in text, in order."""
    seen, out = set(), []
    for m in _URL_RE.finditer(text or ""):
        url = m.group(0).rstrip(".,);]}'\"")  # strip trailing punctuation
        if url not in seen:
            seen.add(url)
            out.append(url)
        if len(out) >= _MAX_URLS:
            break
    return out


def _is_public_host(host: str) -> bool:
    """True only if every resolved address for host is a public IP (SSRF guard)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            return False
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def _youtube_id(url: str) -> str | None:
    p = urlparse(url)
    host = p.netloc.lower()
    if host not in _YOUTUBE_HOSTS:
        return None
    if host == "youtu.be" or host.endswith("youtu.be"):
        vid = p.path.lstrip("/").split("/")[0]
        return vid or None
    if p.path == "/watch":
        from urllib.parse import parse_qs
        return (parse_qs(p.query).get("v") or [None])[0]
    if p.path.startswith(("/shorts/", "/embed/", "/live/")):
        return p.path.split("/")[2] if len(p.path.split("/")) > 2 else None
    return None


def _read_youtube(vid: str) -> str | None:
    """Fetch a video's transcript text by id, preferring id/en, or None."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        # API v1.x: instance .fetch() returns a FetchedTranscript of snippets.
        fetched = YouTubeTranscriptApi().fetch(vid, languages=["id", "en"])
        return " ".join(s.text for s in fetched if s.text).strip() or None
    except Exception as e:  # noqa: BLE001 - any failure → no transcript, skip
        logger.info("YouTube transcript unavailable for %s: %s", vid, e)
        return None


def _validate_public_url(url: str) -> bool:
    """True only if url is http(s) and its hostname resolves solely to public IPs."""
    parsed = urlparse(url or "")
    if parsed.scheme.lower() not in ("http", "https"):
        return False
    host = parsed.hostname
    if not host or not _is_public_host(host):
        return False
    return True


def _read_page(url: str) -> str | None:
    """Fetch a public page and extract its main text, or None on failure."""
    if not _validate_public_url(url):
        logger.info("Refusing non-public URL: %s", url)
        return None
    current_url = url
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT, follow_redirects=False,
                          headers={"User-Agent": _UA}) as c:
            resp = None
            for _ in range(_MAX_REDIRECTS + 1):
                resp = c.get(current_url)
                if resp.is_redirect and resp.headers.get("location"):
                    next_url = urljoin(current_url, resp.headers["location"])
                    if not _validate_public_url(next_url):
                        logger.info("Refusing non-public redirect target: %s", next_url)
                        return None
                    current_url = next_url
                    continue
                break
            if resp is None or resp.is_redirect:
                logger.info("Too many redirects for %s", url)
                return None
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "html" not in ctype and "text" not in ctype:
                return None
            html = resp.content[:_MAX_BYTES].decode(resp.encoding or "utf-8", errors="replace")
    except Exception as e:  # noqa: BLE001
        logger.info("URL fetch failed for %s: %s", url, e)
        return None

    try:
        import trafilatura
        text = trafilatura.extract(html, include_comments=False, include_tables=False)
    except Exception as e:  # noqa: BLE001
        logger.info("URL extract failed for %s: %s", url, e)
        text = None
    if text:
        return text
    # JS-rendered pages (Threads, Instagram, X, ...) have no article body for a
    # static extractor, but usually carry the post text + author in OG/Twitter
    # meta tags — cheap win without a browser.
    og = _og_meta(html)
    # Last resort: render with a headless browser for JS-only pages, if enabled.
    # Prefer the richer rendered text, but keep the OG snippet if render fails.
    rendered = _render_page(current_url)
    return rendered or og


# property/name value -> matched in either attribute order.
_META_RE_TMPL = (
    r'<meta[^>]+(?:property|name)=["\']{k}["\'][^>]*content=["\']([^"\']*)["\']'
    r'|<meta[^>]+content=["\']([^"\']*)["\'][^>]*(?:property|name)=["\']{k}["\']'
)


def _meta(html_text, key):
    m = re.search(_META_RE_TMPL.format(k=re.escape(key)), html_text, re.I)
    if not m:
        return None
    val = m.group(1) or m.group(2)
    return _html.unescape(val).strip() if val else None


def _og_meta(html_text):
    """Build a text block from Open Graph / Twitter meta, or None if nothing useful."""
    title = _meta(html_text, "og:title") or _meta(html_text, "twitter:title")
    desc = (_meta(html_text, "og:description")
            or _meta(html_text, "twitter:description")
            or _meta(html_text, "description"))
    parts = [p for p in (title, desc) if p]
    return "\n".join(parts) if parts else None


def _render_page(url: str) -> str | None:
    """Render a JS page via the Lightpanda CDP server, then extract its main text.

    Last resort, off unless ``ENABLE_BROWSER`` is set. Connects to the Lightpanda
    sidecar at ``LIGHTPANDA_CDP`` (a lightweight headless browser) with Playwright
    over CDP — no in-process browser. Returns None (never raises) when the flag is
    off, Playwright is missing, the sidecar is unreachable, or anything fails; the
    caller then keeps whatever the static/OG path produced.
    """
    if not _BROWSER_ENABLED:
        return None
    if not _validate_public_url(url):
        logger.info("Refusing non-public URL for browser render: %s", url)
        return None
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.info("ENABLE_BROWSER set but playwright not installed; skipping render")
        return None
    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(_LIGHTPANDA_CDP, timeout=_BROWSER_TIMEOUT_MS)
            try:
                ctx = browser.new_context(user_agent=_UA)
                page = ctx.new_page()
                page.goto(url, wait_until="networkidle", timeout=_BROWSER_TIMEOUT_MS)
                rendered = page.content()
                ctx.close()
            finally:
                browser.close()
    except Exception as e:  # noqa: BLE001 - render is best-effort
        logger.info("Lightpanda render failed for %s: %s", url, e)
        return None
    try:
        import trafilatura
        text = trafilatura.extract(rendered, include_comments=True, include_tables=False)
    except Exception:  # noqa: BLE001
        text = None
    return text or _og_meta(rendered)


_CACHE_TTL_S = 600.0  # 10 minutes
_CACHE_MAX = 128
_cache_lock = threading.Lock()
_url_cache: dict[tuple, tuple[float, str]] = {}


def clear_cache() -> None:
    """Clear the in-memory URL fetch cache."""
    with _cache_lock:
        _url_cache.clear()


def fetch_one(url: str, *, use_cache: bool = True) -> str:
    """Fetch a single URL for the LLM tool. Always returns a string (never raises):
    the extracted text (truncated), or a short 'could not read' note the model can
    relay. SSRF-guarded (private/loopback/metadata IPs refused); YouTube uses the
    transcript, other links use extracted main text. Successful reads are cached
    in memory for ``_CACHE_TTL_S`` seconds.
    """
    url = (url or "").strip()
    if not _URL_RE.fullmatch(url):
        return f"Tidak bisa membaca '{url}': bukan URL http(s) yang valid."

    cache_key = (url, id(_read_page), id(_read_youtube))
    now = time.monotonic()
    if use_cache:
        with _cache_lock:
            hit = _url_cache.get(cache_key)
            if hit is not None and (now - hit[0]) < _CACHE_TTL_S:
                return hit[1]

    vid = _youtube_id(url)
    content = _read_youtube(vid) if vid else _read_page(url)
    if not content:
        return f"Tidak bisa membaca {url} (halaman butuh login, kosong, atau gagal diambil)."
    result = content.strip()[:_PER_URL_CHARS]

    if use_cache:
        with _cache_lock:
            if len(_url_cache) >= _CACHE_MAX:
                oldest = min(_url_cache, key=lambda k: _url_cache[k][0])
                _url_cache.pop(oldest, None)
            _url_cache[cache_key] = (now, result)
    return result
