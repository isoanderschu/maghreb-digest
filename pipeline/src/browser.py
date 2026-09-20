"""A headless Chromium, for the publishers that will not talk to a script.

Why this exists, measured from a GitHub runner on 2026-09-20 (both probes are
committed: .github/workflows/probe.yml and probe-browser.yml):

    url                                     requests    chromium
    snrtnews.com/article/158834             403         200, articleSection=مجتمع
    yabiladi.com/rss                        403         200, real feed
    leconomiste.com/sitemap_index.xml       403         403

That split is the whole point. SNRT and Yabiladi block on client FINGERPRINT - a
real browser engine is let through from the same IP a `requests` call is refused
from. L'Economiste blocks on IP REPUTATION: Chromium from a runner is challenged
too, so no amount of browser work reaches it, and it stays on Google News until
something changes its egress address.

What it buys beyond reachability: SNRT's article pages carry a JSON-LD
`articleSection` (سياسة / رياضة / مجتمع / اقتصاد / فن وثقافة), which is the
section handle we had concluded did not exist - every one of the 682 SNRT URLs
in 13 days of published digests is `/[lang]/article/<id>`, no section segment,
and Google News exposes none either. Reading the page is the only route to it.

WHY THE LOOP THREAD. Playwright's sync API is bound to the thread that created
it, and enrichment runs in a ThreadPoolExecutor. Called from a worker the sync
API raises `greenlet.error: cannot switch to a different thread` and then tears
down the whole browser, so every subsequent fetch fails too - measured, not
theorised. So: one dedicated thread owns an asyncio loop and the async
Playwright objects, and any thread submits coroutines to it with
`run_coroutine_threadsafe`. That also restores real concurrency, which a
single-threaded sync design would have lost.

Design rules, all learned the hard way in this repo:

- NEVER let the browser break the digest. Every entry point returns None on any
  failure, and callers fall back to the path they used before.
- Wait for the challenge to CLEAR; do not sleep a fixed interval. The challenge
  is the normal first response from these hosts, not an error.
- The User-Agent is load-bearing. Dropping it took the same SNRT page from
  294KB of article to a 28KB "Verification de securite en cours" stub.
- Feeds are not pages. Chromium renders a sitemap inside its own XML viewer, so
  page.content() would hand the parser that viewer's HTML and it would see zero
  <url> elements. fetch_bytes() clears the challenge with a navigation and then
  pulls the URL through the same context's request API, unrendered.
- Hard wall-clock caps on every call. run.py carries a faulthandler watchdog
  because a C-level call once wedged the pipeline with no Python-level timeout
  able to fire, and a browser subprocess is exactly that risk class.
"""
from __future__ import annotations

import asyncio
import atexit
import threading
import time
from urllib.parse import urlparse

# A real Chrome UA. Chromium's own headless string is fingerprinted, and this is
# the single most load-bearing line in the file.
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)

# Text meaning "this is the interstitial, not the page", in both languages these
# hosts serve it in.
_CHALLENGE = (
    "just a moment",
    "un instant",
    "vérification de sécurité",
    "verification de securite",
    "checking your browser",
    "security check",
    "cf-browser-verification",
)

NAV_TIMEOUT_MS = 30_000
CHALLENGE_WAIT_S = 12.0
CHALLENGE_POLL_S = 0.5
CALL_TIMEOUT_S = 60.0      # outer wall-clock bound per fetch, belt and braces
MAX_PAGES = 4

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None
_state: dict = {
    "checked": False,
    "ok": False,
    "why": "",
    "fetched": 0,
    "failed": 0,
    "challenged": 0,
    "seconds": 0.0,
}
_rt: dict = {"pw": None, "browser": None, "ctx": None, "pages": [], "sem": None}
_cleared: set[str] = set()


def _is_challenge(html: str) -> bool:
    low = html.lower()
    return any(marker in low for marker in _CHALLENGE)


def _run_loop() -> None:
    assert _loop is not None
    asyncio.set_event_loop(_loop)
    _loop.run_forever()


async def _boot() -> None:
    from playwright.async_api import async_playwright

    _rt["pw"] = await async_playwright().start()
    _rt["browser"] = await _rt["pw"].chromium.launch(
        headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"]
    )
    _rt["ctx"] = await _rt["browser"].new_context(
        locale="fr-FR",
        user_agent=UA,
        extra_http_headers={"Accept-Language": "fr,ar;q=0.8,en;q=0.6"},
    )
    _rt["sem"] = asyncio.Semaphore(MAX_PAGES)


def _start() -> bool:
    """Start the loop thread and the browser once. False - with a reason in
    _state['why'] - when the dependency or the Chromium build is absent, which
    is a normal state on a machine that has not run `playwright install`."""
    global _loop, _thread
    st = _state
    if st["checked"]:
        return st["ok"]
    st["checked"] = True
    try:
        import playwright.async_api  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - absence is a normal outcome
        st["why"] = f"playwright not installed ({type(exc).__name__})"
        return False
    try:
        _loop = asyncio.new_event_loop()
        _thread = threading.Thread(target=_run_loop, name="browser", daemon=True)
        _thread.start()
        asyncio.run_coroutine_threadsafe(_boot(), _loop).result(timeout=90)
        st["ok"] = True
        atexit.register(shutdown)
        return True
    except Exception as exc:  # noqa: BLE001 - a missing chromium lands here
        st["why"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        _stop_loop()
        return False


def available() -> bool:
    """Whether a browser fetch can be attempted at all. Cheap after the first
    call. Callers use it to decide whether to even try, so a checkout without
    Chromium behaves exactly as it did before this module existed."""
    with _lock:
        return _start()


def _submit(coro_factory):
    """Run a coroutine on the loop thread and block for it. None on anything at
    all going wrong, including the loop having been shut down underneath us."""
    if not available() or _loop is None:
        return None
    started = time.time()
    try:
        fut = asyncio.run_coroutine_threadsafe(coro_factory(), _loop)
        return fut.result(timeout=CALL_TIMEOUT_S)
    except Exception:
        with _lock:
            _state["failed"] += 1
        return None
    finally:
        with _lock:
            _state["seconds"] += time.time() - started


class _Page:
    """A page borrowed from the pool for the duration of one fetch."""

    def __init__(self):
        self.page = None

    async def __aenter__(self):
        await _rt["sem"].acquire()
        self.page = _rt["pages"].pop() if _rt["pages"] else await _rt["ctx"].new_page()
        return self.page

    async def __aexit__(self, *exc):
        if self.page is not None:
            if len(_rt["pages"]) < MAX_PAGES:
                _rt["pages"].append(self.page)
            else:
                try:
                    await self.page.close()
                except Exception:
                    pass
        _rt["sem"].release()


async def _settle(page) -> str | None:
    """The DOM once the interstitial has gone, or None if it never does."""
    html = await page.content()
    if not _is_challenge(html):
        return html
    with _lock:
        _state["challenged"] += 1
    deadline = time.time() + CHALLENGE_WAIT_S
    while time.time() < deadline:
        await asyncio.sleep(CHALLENGE_POLL_S)
        html = await page.content()
        if not _is_challenge(html):
            return html
    return None


async def _fetch(url: str, max_bytes: int) -> str | None:
    async with _Page() as page:
        await page.goto(url, wait_until="domcontentloaded", timeout=NAV_TIMEOUT_MS)
        html = await _settle(page)
    if html is None:
        with _lock:
            _state["failed"] += 1
        return None
    with _lock:
        _state["fetched"] += 1
    return html[:max_bytes]


async def _fetch_bytes(url: str) -> bytes | None:
    host = urlparse(url).netloc
    if host not in _cleared:
        async with _Page() as page:
            await page.goto(
                f"https://{host}/", wait_until="domcontentloaded",
                timeout=NAV_TIMEOUT_MS,
            )
            cleared = await _settle(page) is not None
        if not cleared:
            with _lock:
                _state["failed"] += 1
            return None
        _cleared.add(host)
    resp = await _rt["ctx"].request.get(url, timeout=NAV_TIMEOUT_MS)
    if not resp.ok:
        with _lock:
            _state["failed"] += 1
        return None
    body = await resp.body()
    if _is_challenge(body[:4000].decode("utf-8", "replace")):
        with _lock:
            _state["failed"] += 1
        return None
    with _lock:
        _state["fetched"] += 1
    return body


def fetch(url: str, max_bytes: int = 4_000_000) -> str | None:
    """Rendered HTML for `url`, or None. Never raises. Safe from any thread.

    Returns None rather than the interstitial when the challenge does not clear,
    so a caller can never mistake "Cloudflare said no" for "this page has no
    article on it".
    """
    return _submit(lambda: _fetch(url, max_bytes))


def fetch_bytes(url: str) -> bytes | None:
    """Raw, unrendered response body for `url`, or None. For feeds and sitemaps,
    where rendering would return Chromium's XML viewer instead of the XML."""
    return _submit(lambda: _fetch_bytes(url))


def status() -> str:
    st = _state
    if not st["checked"]:
        return "browser: not used"
    if not st["ok"]:
        return f"browser: unavailable ({st['why']})"
    n = st["fetched"] + st["failed"]
    if not n:
        return "browser: started, nothing fetched"
    return (
        f"browser: {st['fetched']}/{n} fetched, {st['challenged']} challenged, "
        f"{st['seconds'] / n:.1f}s avg"
    )


def _stop_loop() -> None:
    global _loop, _thread
    if _loop is not None:
        try:
            _loop.call_soon_threadsafe(_loop.stop)
        except Exception:
            pass
    if _thread is not None:
        _thread.join(timeout=5)
    _loop, _thread = None, None
    _state["ok"] = False


async def _teardown() -> None:
    for page in _rt["pages"]:
        try:
            await page.close()
        except Exception:
            pass
    _rt["pages"] = []
    for key in ("ctx", "browser"):
        obj = _rt.get(key)
        if obj is not None:
            try:
                await obj.close()
            except Exception:
                pass
            _rt[key] = None
    if _rt.get("pw") is not None:
        try:
            await _rt["pw"].stop()
        except Exception:
            pass
        _rt["pw"] = None


def shutdown() -> None:
    """Idempotent. Registered at exit; also called by the failure path in
    _start. Bounded so a wedged browser cannot hold the process open."""
    if _loop is not None and _state["ok"]:
        try:
            asyncio.run_coroutine_threadsafe(_teardown(), _loop).result(timeout=15)
        except Exception:
            pass
    _stop_loop()
