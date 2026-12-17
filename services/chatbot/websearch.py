"""Web search for grounding LLM responses.

Backends, tried in order:
1. A private SearXNG instance (``SEARXNG_URL``, JSON API).
2. Bing results loaded through the Lightpanda CDP browser (``ENABLE_BROWSER=1``).
   DuckDuckGo isn't used: it serves Lightpanda a bot challenge, and the host
   ISP DNS-blocks it.
3. The ``ddgs`` library.
"""

import base64
import os
import threading
import time
from urllib.parse import parse_qs, quote_plus, urlparse

from utils.logger import logger

try:
    from ddgs import DDGS
except ImportError:  # optional dependency
    DDGS = None

_BING_URL = "https://www.bing.com/search?q="
_BROWSER_TIMEOUT_MS = 25_000
_SEARXNG_TIMEOUT_S = 15
_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)


def _browser_enabled() -> bool:
    return os.environ.get("ENABLE_BROWSER", "0").lower() in ("1", "true", "yes", "on")


def _real_url(href: str) -> str:
    """Decode Bing's ``/ck/a?...&u=a1<base64url>`` tracking links."""
    if not href:
        return ""
    parsed = urlparse(href)
    if parsed.netloc.endswith("bing.com") and parsed.path.startswith("/ck/"):
        u = (parse_qs(parsed.query).get("u") or [""])[0]
        if u.startswith("a1"):
            raw = u[2:]
            try:
                return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()
            except (ValueError, UnicodeDecodeError):
                pass
    return href


def _parse_bing_html(html: str, max_results: int = 3) -> list[dict]:
    """Extract ``{title, body, url}`` organic results from Bing markup (ads skipped)."""
    import lxml.html

    if not html:
        return []
    doc = lxml.html.fromstring(html)
    results = []
    for li in doc.xpath('//li[contains(concat(" ", normalize-space(@class), " "), " b_algo ")]'):
        links = li.xpath(".//h2//a")
        if not links:
            continue
        title = links[0].text_content().strip()
        if not title:
            continue
        snippets = li.xpath('.//div[contains(@class, "b_caption")]//p'
                            ' | .//p[contains(@class, "b_lineclamp")]'
                            ' | .//div[contains(@class, "b_caption")]')
        body = snippets[0].text_content().strip() if snippets else ""
        results.append({"title": title, "body": body, "url": _real_url(links[0].get("href", ""))})
        if len(results) >= max_results:
            break
    return results


def _search_searxng(query, max_results=3):
    """Search the private SearXNG instance at ``SEARXNG_URL`` (JSON API).
    Returns a result list, or None when unset, unreachable, or empty."""
    base = os.environ.get("SEARXNG_URL", "").rstrip("/")
    if not base:
        return None
    import httpx

    try:
        resp = httpx.get(f"{base}/search", params={"q": query, "format": "json"},
                         timeout=_SEARXNG_TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.info("SearXNG search failed for %r: %s", query, e)
        return None
    results = []
    for r in data.get("results") or []:
        title = (r.get("title") or "").strip()
        url = r.get("url") or ""
        if not title or not url:
            continue
        results.append({"title": title, "body": (r.get("content") or "").strip(), "url": url})
        if len(results) >= max_results:
            break
    if not results:
        logger.info("SearXNG returned no results for %r (unresponsive: %s)",
                    query, data.get("unresponsive_engines"))
    return results or None


def _search_browser(query, max_results=3):
    """Search Bing via Lightpanda. Returns a result list, or None on any failure."""
    if not _browser_enabled():
        return None
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.info("ENABLE_BROWSER set but playwright not installed; skipping browser search")
        return None
    cdp = os.environ.get("LIGHTPANDA_CDP", "ws://127.0.0.1:9222")
    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(cdp, timeout=_BROWSER_TIMEOUT_MS)
            try:
                ctx = browser.new_context(user_agent=_UA)
                try:
                    page = ctx.new_page()
                    page.goto(
                        _BING_URL + quote_plus(query),
                        wait_until="load",
                        timeout=_BROWSER_TIMEOUT_MS,
                    )
                    html = page.content()
                finally:
                    ctx.close()
            finally:
                browser.close()
        return _parse_bing_html(html, max_results) or None
    except Exception as e:  # noqa: BLE001 - best-effort
        logger.info("Lightpanda Bing search failed for %r: %s", query, e)
        return None


def _search_ddgs(query, max_results=3):
    if DDGS is None:
        return None
    try:
        return DDGS().text(query, max_results=max_results) or None
    except Exception as e:  # noqa: BLE001
        logger.info("ddgs search failed for %r: %s", query, e)
        return None


_PAGE_CHARS = 2000  # extracted text kept per auto-fetched result page
_FETCH_WAIT_S = 20  # total wait for auto-fetched pages before answering without them


def _result_url(r: dict) -> str:
    return r.get("url") or r.get("href") or ""


def _fetch_pages(results: list[dict], n: int) -> dict[int, str]:
    """Fetch the top ``n`` result pages in parallel. Returns {index: text} for
    pages that read OK; failures and slow pages (past _FETCH_WAIT_S) are skipped."""
    from concurrent.futures import ThreadPoolExecutor, wait

    from services.chatbot import urlreader

    targets = [(i, _result_url(r)) for i, r in enumerate(results[:n]) if _result_url(r)]
    if not targets:
        return {}
    pool = ThreadPoolExecutor(max_workers=len(targets))
    futs = {pool.submit(urlreader.fetch_one, u): i for i, u in targets}
    done, _ = wait(futs, timeout=_FETCH_WAIT_S)
    pool.shutdown(wait=False, cancel_futures=True)
    pages = {}
    for f in done:
        try:
            text = f.result()
        except Exception:  # noqa: BLE001
            continue
        if text and not text.startswith("Tidak bisa membaca"):
            pages[futs[f]] = text[:_PAGE_CHARS]
    return pages


def _format(results: list[dict], pages: dict[int, str]) -> str:
    blocks = []
    for i, r in enumerate(results):
        lines = [f"[{r['title']}]"]
        if _result_url(r):
            lines.append(_result_url(r))
        lines.append(r["body"])
        if i in pages:
            lines.append(f"Isi halaman:\n{pages[i]}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


_CACHE_TTL_S = 300.0  # 5 minutes
_CACHE_MAX = 64
_cache_lock = threading.Lock()
_search_cache: dict[tuple, tuple[float, str]] = {}


def clear_cache() -> None:
    """Clear the in-memory web search cache."""
    with _cache_lock:
        _search_cache.clear()


def search(query, max_results=3, fetch_pages=2, *, use_cache: bool = True):
    """Search, then attach the extracted text of the top ``fetch_pages`` results
    so the model sees page content, not just snippets. Successful results are
    cached in memory for ``_CACHE_TTL_S`` seconds."""
    norm_query = " ".join(str(query or "").strip().lower().split())
    cache_key = (
        norm_query,
        int(max_results),
        int(fetch_pages or 0),
        id(_search_searxng),
        id(_search_browser),
        id(_search_ddgs),
        id(_fetch_pages),
    )
    now = time.monotonic()
    if use_cache and norm_query:
        with _cache_lock:
            hit = _search_cache.get(cache_key)
            if hit is not None and (now - hit[0]) < _CACHE_TTL_S:
                return hit[1]

    results = None
    for name, backend in (("SearXNG", _search_searxng), ("Lightpanda", _search_browser),
                          ("ddgs", _search_ddgs)):
        try:
            results = backend(query, max_results)
        except Exception:  # noqa: BLE001
            results = None
        if results:
            logger.info("web search served by %s (%d results)", name, len(results))
            break
    if not results:
        return None
    try:
        pages = _fetch_pages(results, fetch_pages) if fetch_pages else {}
    except Exception:  # noqa: BLE001
        pages = {}
    logger.info("web search fetched %d/%d result pages", len(pages), min(fetch_pages, len(results)))
    try:
        formatted = _format(results, pages)
    except Exception:  # noqa: BLE001
        return None

    if use_cache and formatted and norm_query:
        with _cache_lock:
            if len(_search_cache) >= _CACHE_MAX:
                oldest = min(_search_cache, key=lambda k: _search_cache[k][0])
                _search_cache.pop(oldest, None)
            _search_cache[cache_key] = (now, formatted)
    return formatted
