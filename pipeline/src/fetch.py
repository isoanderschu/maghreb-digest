"""Source adapters. Each returns a list of raw item dicts.

Adapter contract: fn(source: dict, window_hours: int) -> list[dict]
Item keys: source_id, url, title, summary, published_at (tz-aware), lang, image_url
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import threading
import time
from collections import Counter
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import feedparser

import browser
import requests

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
HEADERS = {"User-Agent": UA, "Accept-Language": "fr,ar,en;q=0.8"}
# A daily cron must not hang on one stalled host. 12s connect+read with a
# single retry bounds the worst case at ~25s per URL instead of an open wait.
TIMEOUT = 12

_SESSION = requests.Session()
_SESSION.mount(
    "https://",
    requests.adapters.HTTPAdapter(
        max_retries=requests.adapters.Retry(
            total=1, backoff_factor=0.5, status_forcelist=[502, 503, 504]
        ),
        pool_maxsize=16,
    ),
)

NS = {
    "sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
    "news": "http://www.google.com/schemas/sitemap-news/0.9",
}

_ADAPTERS: dict[str, callable] = {}

# GOOGLE NEWS FAILURES, recorded where they happen (Codex, bridge thread
# gnews-blip-resilience). On 04/10 Google News answered nothing for ~5 minutes
# while Morocco and Algeria fetched: every query failed its 3 tries, and the
# outlets that depend on it read as empty - indistinguishable from a quiet day.
# Each failed query is kept here (with its route: primary, fallback or
# supplement) so intake.py can retry exactly that query later in the run,
# keeping everything that already succeeded.
_failed_lock = threading.Lock()
# The clock a retry deadline (`_deadline` on a retried query) is read against;
# a module attribute so check_intake.py can run it on pretend time.
_clock = time.monotonic
_failed: dict[str, list[dict]] = {}


def reset_failures() -> None:
    with _failed_lock:
        _failed.clear()


def failures(source_id: str) -> list[dict]:
    with _failed_lock:
        return list(_failed.get(source_id, []))


def pop_failures(source_id: str) -> list[dict]:
    with _failed_lock:
        return _failed.pop(source_id, [])


def restore_failures(source_id: str, items: list[dict]) -> None:
    """Put back failures a retry round had no time to ask again."""
    with _failed_lock:
        _failed.setdefault(source_id, []).extend(items)


def _record_failure(source: dict, reason: str) -> None:
    with _failed_lock:
        _failed.setdefault(source.get("id", "?"), []).append(
            {**source, "_reason": reason})


def adapter(name):
    def deco(fn):
        _ADAPTERS[name] = fn
        return fn

    return deco


def get_adapter(name):
    if name not in _ADAPTERS:
        raise ValueError(f"unknown fetch method: {name}")
    return _ADAPTERS[name]


def url_hash(url: str) -> str:
    """Stable id, ignoring tracking params and trailing slashes."""
    p = urlparse(url)
    clean = f"{p.netloc.lower().removeprefix('www.')}{p.path.rstrip('/')}"
    return hashlib.sha1(clean.encode()).hexdigest()[:16]


# Hosts whose certificate chain we have completed ourselves, and hosts where
# that failed. Both are per-process caches: the repair costs two extra requests
# and we do it once, not once per feed.
_ca_bundles: dict[str, str] = {}
_ca_unfixable: set[str] = set()


def _repair_chain(host: str) -> str | None:
    """Complete a server's certificate chain from its own AIA extension.

    Some publishers serve a perfectly valid leaf certificate but forget to send
    the intermediate. Browsers paper over this by fetching the issuer named in
    the certificate's Authority Information Access extension; OpenSSL does not,
    so `requests` fails with "unable to get local issuer certificate" on a site
    that loads fine in Chrome. Measured on Business News (Tunisia): valid
    Sectigo cert, expires 2027, intermediate simply absent.

    We fetch that intermediate and append it to a copy of the CA bundle, so
    verification stays ON and the trust root is the one we already trusted. The
    alternative - verify=False - would accept any certificate at all, which is
    not a trade worth making for a news feed.

    Returns a CA bundle path, or None if the chain could not be completed.
    """
    if host in _ca_unfixable:
        return None
    if host in _ca_bundles:
        return _ca_bundles[host]

    import socket
    import ssl
    import tempfile

    try:
        import certifi
        from cryptography import x509
        from cryptography.hazmat.primitives import serialization
        from cryptography.x509.oid import AuthorityInformationAccessOID as _OID

        pem = Path(certifi.where()).read_text()
        seen: set[str] = set()
        der: bytes | None = None

        lax = ssl.create_default_context()
        lax.check_hostname = False
        lax.verify_mode = ssl.CERT_NONE
        with socket.create_connection((host, 443), timeout=TIMEOUT) as raw:
            with lax.wrap_socket(raw, server_hostname=host) as sock:
                der = sock.getpeercert(binary_form=True)

        def _load(raw: bytes):
            """Parse an issuer in whichever encoding the CA happens to serve."""
            for loader in (
                x509.load_der_x509_certificate,
                x509.load_pem_x509_certificate,
            ):
                try:
                    return loader(raw)
                except Exception:  # noqa: BLE001 - try the next encoding
                    continue
            return None

        # Walk up: an intermediate can itself be missing its own issuer.
        #
        # Only certificates that actually PARSE are appended. An earlier version
        # appended the raw bytes and one hop came back in an encoding OpenSSL
        # rejected - which does not merely fail to help, it poisons the whole
        # bundle, so every host verified against it starts failing.
        cert = _load(der)
        for _ in range(3):
            if cert is None:
                break
            try:
                aia = cert.extensions.get_extension_for_class(
                    x509.AuthorityInformationAccess
                ).value
            except x509.ExtensionNotFound:
                break
            urls = [
                d.access_location.value
                for d in aia
                if d.access_method == _OID.CA_ISSUERS and d.access_location.value not in seen
            ]
            if not urls:
                break
            issuer = _load(requests.get(urls[0], timeout=TIMEOUT).content)
            if issuer is None:
                break
            seen.add(urls[0])
            pem += "\n" + issuer.public_bytes(serialization.Encoding.PEM).decode()
            cert = issuer

        if not seen:
            _ca_unfixable.add(host)
            return None
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".pem", prefix=f"ca-{host}-", delete=False
        )
        handle.write(pem)
        handle.close()
        _ca_bundles[host] = handle.name
        print(f"       {host}: completed TLS chain from AIA ({len(seen)} cert)")
        return handle.name
    except Exception as exc:  # noqa: BLE001 - a failed repair is just a dead source
        print(f"       {host}: TLS chain repair failed: {type(exc).__name__}: {exc}")
        _ca_unfixable.add(host)
        return None


def _get(url: str, **kw) -> requests.Response | None:
    host = urlparse(url).netloc
    if host in _ca_bundles:
        kw.setdefault("verify", _ca_bundles[host])
    try:
        r = _SESSION.get(url, headers=HEADERS, timeout=TIMEOUT, **kw)
        r.raise_for_status()
        return r
    except requests.exceptions.SSLError:
        bundle = _repair_chain(host)
        if not bundle:
            return None
        try:
            r = _SESSION.get(
                url, headers=HEADERS, timeout=TIMEOUT, **{**kw, "verify": bundle}
            )
            r.raise_for_status()
            return r
        except Exception:
            return None
    except Exception:
        return None


def _parse_dt(value) -> datetime | None:
    """Accept struct_time, ISO-8601, or RFC-822."""
    if value is None:
        return None
    if isinstance(value, tuple) or hasattr(value, "tm_year"):
        return datetime(*value[:6], tzinfo=timezone.utc)
    s = str(value).strip()
    # ISO-8601, tolerating fractional seconds and Z
    iso = re.sub(r"(\.\d+)?Z$", "+00:00", s)
    try:
        dt = datetime.fromisoformat(iso)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _clean(raw: str | None) -> str:
    """Strip tags, unescape entities, collapse whitespace.

    Unescaping matters: feeds and REST APIs both deliver escaped titles, and
    without this the digest rendered "L&#039;Economiste" and "l&rsquo;ANP"
    literally - 46 titles in one live Morocco digest. React escapes on output,
    so an entity left in the data reaches the reader as visible markup.

    Tags are stripped BEFORE unescaping and AGAIN after, so an escaped
    "&lt;script&gt;" cannot become a live tag in the output.

    Unescaped until stable (at most three passes), then tags stripped again:
    Shafaq's Arabic pages DOUBLE-escape their meta description ("&amp;#1588;"),
    so one pass left "&#1588;&#1601;..." - digits and entity syntax instead of
    Arabic letters. Under character n-grams every Shafaq body then looked
    alike, and on the first Iraq build (2026-09-27) that chained Trump, the
    Hajj lottery, a public holiday and a protest week into one story.
    """
    if not raw:
        return ""
    text = re.sub(r"<[^>]+>", " ", raw)
    for _ in range(3):
        once = html.unescape(text)
        if once == text:
            break
        text = once
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_xml(content: bytes):
    """Tolerant XML parse.

    Several of these publishers emit a BOM or stray blank lines before the XML
    declaration, which ElementTree rejects outright. Trim to the first tag.
    """
    if not content:
        return None
    start = content.find(b"<?xml")
    if start == -1:
        start = content.find(b"<")
    if start == -1:
        return None
    try:
        return ET.fromstring(content[start:])
    except ET.ParseError:
        return None


def _get_bytes(source: dict, url: str) -> bytes | None:
    """Feed/sitemap body, with a browser retry for sources that need one.

    Measured from a GitHub runner on 2026-09-20: snrtnews.com/sitemap-news.xml
    and yabiladi.com/rss both answer 403 to `requests` and 200 to Chromium from
    the same IP - they fingerprint the client, not the address. Sources carrying
    `browser: true` therefore get a second attempt through browser.py, which
    returns None when Chromium is unavailable, so a machine without it behaves
    exactly as before and falls through to `fallback_method`.
    """
    r = _get(url)
    if r is not None and not browser._is_challenge(r.text[:4000]):
        return r.content
    if source.get("browser"):
        return browser.fetch_bytes(url)
    return r.content if r is not None else None


@adapter("rss")
def fetch_rss(source, window_hours):
    raw = _get_bytes(source, source["url"])
    if raw is None:
        return []
    feed = feedparser.parse(raw)
    out = []
    for e in feed.entries:
        published = _parse_dt(
            e.get("published_parsed") or e.get("updated_parsed") or e.get("published")
        )
        body = ""
        if e.get("content"):
            body = _clean(e["content"][0].get("value"))
        summary = _clean(e.get("summary"))
        image = None
        for key in ("media_content", "media_thumbnail"):
            if e.get(key):
                image = e[key][0].get("url")
                break
        if not image:
            for link in e.get("links", []):
                if link.get("type", "").startswith("image"):
                    image = link.get("href")
        out.append(
            {
                "url": e.get("link"),
                "title": _clean(e.get("title")),
                "summary": body or summary,
                "published_at": published,
                "image_url": image,
                "categories": [
                    t.get("term", "").strip().lower()
                    for t in (e.get("tags") or [])
                    if t.get("term")
                ],
            }
        )
    return out


_WP_FIELDS = "date_gmt,link,title,excerpt,categories,yoast_head_json"
_wp_category_cache: dict[str, dict[int, str]] = {}
READER_TIMEOUT = 40
READER_TRIES = 3
READER_PAUSE = 8     # seconds, doubled for the third try


def _wp_bytes(source: dict, url: str) -> bytes | None:
    """A WordPress API response, through the source's `reader` if it has one.

    Horizons resets connections from data-centre networks: GitHub's runners,
    and Vercel's US, Paris and edge functions when a relay was tried on
    2026-10-31. The Jina reader (r.jina.ai, no key needed) reaches it and hands
    back the API's JSON unchanged.
    """
    reader = source.get("reader")
    if not reader:
        return _get_bytes(source, url)
    # Retried, and only a JSON list counts: on the 2026-10-31 13:37 build the
    # reader failed the posts request within 3 s, then answered the very next
    # one normally. The reason is printed, because that run left none.
    reason = "no attempt"
    for attempt in range(READER_TRIES):
        if attempt:
            time.sleep(READER_PAUSE * attempt)
        try:
            r = _SESSION.get(reader + url, timeout=READER_TIMEOUT,
                             headers={**HEADERS, "X-Return-Format": "text", "X-No-Cache": "true"})
            if r.status_code == 200 and r.content.lstrip()[:1] == b"[":
                return r.content
            reason = f"HTTP {r.status_code}: {r.text[:120]!r}"
        except Exception as exc:  # noqa: BLE001 - reported below
            reason = type(exc).__name__
    print(f"       {source.get('id', '?')}: reader failed {READER_TRIES} times ({reason})", flush=True)
    return None


def _wp_categories(base: str, source: dict | None = None) -> dict[int, str]:
    """Map WordPress category IDs to names, once per host per run.

    The point is REUSE: translating IDs to names here means the ordinary
    from_feed_category include/exclude/protect machinery applies to a REST API
    source with no changes at all - the same config that filters TelQuel's tags
    filters El Watan's categories.
    """
    if base in _wp_category_cache:
        return _wp_category_cache[base]
    mapping: dict[int, str] = {}
    raw = _wp_bytes(source or {}, f"{base}/wp-json/wp/v2/categories?per_page=100&_fields=id,name")
    if raw is not None:
        try:
            for row in json.loads(raw):
                mapping[int(row["id"])] = _clean(row.get("name") or "")
        except Exception:  # noqa: BLE001 - no taxonomy just means no section data
            mapping = {}
    _wp_category_cache[base] = mapping
    return mapping


@adapter("wordpress_api")
def fetch_wordpress_api(source, window_hours):
    """WordPress REST API. Beats the site's own RSS where both exist.

    Measured on Algerian outlets: El Watan's /feed/ hangs outright while the API
    answers in under a second, and where RSS caps at the WordPress default of 10
    items the API returns 50 - for TSA that is 24 items inside a 48h window
    instead of 10, and for El Watan all 50. It also carries real category IDs,
    an excerpt, and og:image via Yoast.
    """
    base = source["url"].rstrip("/")
    per_page = int(source.get("per_page", 50))
    # Pages are walked until the window is covered, not just the first one.
    # Section filtering happens AFTER the fetch, so a single-page cap silently
    # discards relevant older articles to make room for the sport and culture
    # that are then thrown away - measured on Horizons, which publishes >100
    # items inside 48h. `max_pages` bounds the walk so a very prolific outlet
    # cannot run away with the request budget.
    max_pages = max(1, int(source.get("max_pages", 1)))
    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)
    posts: list = []
    for page in range(1, max_pages + 1):
        # `page` is omitted for the first request, so a single-page source sends
        # exactly the URL it sent before this loop existed. Paging machinery
        # should not change the request shape for sources that never page.
        paging = f"&page={page}" if page > 1 else ""
        url = (
            f"{base}/wp-json/wp/v2/posts?per_page={per_page}"
            f"{paging}&_fields={_WP_FIELDS}"
        )
        # Not _get: a `browser: true` source gets a Chromium retry when the API
        # answers a scripted client with a block or a challenge.
        raw = _wp_bytes(source, url)
        if raw is None:
            break
        try:
            batch = json.loads(raw)
        except Exception:
            break
        if not isinstance(batch, list) or not batch:
            break
        posts.extend(batch)
        # Stop as soon as a page ends older than the window: everything after it
        # is older still, so further pages cannot contain anything we want.
        oldest = (batch[-1].get("date_gmt") or "") + "+00:00"
        parsed = _parse_dt(oldest)
        if parsed and parsed < cutoff:
            break
    if not posts:
        return []

    cats = _wp_categories(base, source)
    out = []
    for p in posts:
        if not isinstance(p, dict):
            continue
        yoast = p.get("yoast_head_json") or {}
        images = yoast.get("og_image") or []
        image = images[0].get("url") if images and isinstance(images[0], dict) else None
        out.append(
            {
                "url": p.get("link"),
                "title": _clean((p.get("title") or {}).get("rendered")),
                "summary": _clean((p.get("excerpt") or {}).get("rendered")),
                # date_gmt has no timezone suffix but is UTC by definition.
                "published_at": _parse_dt((p.get("date_gmt") or "") + "+00:00"),
                "image_url": image,
                "categories": [
                    cats[c].lower()
                    for c in (p.get("categories") or [])
                    if c in cats and cats[c]
                ],
            }
        )
    return out


@adapter("sitemap_news")
def fetch_sitemap_news(source, window_hours):
    """Google News sitemap.

    The full form carries <news:title> and <news:publication_date>. Some
    publishers emit the same file WITHOUT the news: block - El Khabar's
    google_news.xml has only <loc>, <lastmod> and <image:image> - so fall back
    to lastmod and leave the title empty, which enrichment fills from og:title
    exactly as it does for sitemap_index sources.
    """
    raw = _get_bytes(source, source["url"])
    if raw is None:
        return []
    root = _parse_xml(raw)
    if root is None:
        return []
    img_ns = "{http://www.google.com/schemas/sitemap-image/1.1}"
    out = []
    for url_el in root.findall("sm:url", NS):
        loc = url_el.findtext("sm:loc", namespaces=NS)
        if not loc:
            continue
        news = url_el.find("news:news", NS)
        if news is not None:
            title = _clean(news.findtext("news:title", namespaces=NS))
            pub = _parse_dt(news.findtext("news:publication_date", namespaces=NS))
        else:
            title = ""
            pub = _parse_dt(url_el.findtext("sm:lastmod", namespaces=NS))
        if pub is None:
            continue
        out.append(
            {
                "url": loc,
                "title": title,
                "summary": "",
                "published_at": pub,
                "image_url": url_el.findtext(f"{img_ns}image/{img_ns}loc"),
            }
        )
    return out


@adapter("sitemap_index")
def fetch_sitemap_index(source, window_hours):
    """WordPress-style rolling index: follow the newest matching child sitemap."""
    raw = _get_bytes(source, source["url"])
    if raw is None:
        return []
    root = _parse_xml(raw)
    if root is None:
        return []
    pattern = source.get("child_pattern", "post-sitemap")
    children = [
        loc
        for el in root.findall("sm:sitemap", NS)
        if (loc := el.findtext("sm:loc", namespaces=NS)) and pattern in loc
    ]
    if not children:
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)
    out = []
    # Newest posts live in the last child; walk backwards until we fall out of window.
    for child in reversed(children[-2:]):
        rc = _get_bytes(source, child)
        if rc is None:
            continue
        croot = _parse_xml(rc)
        if croot is None:
            continue
        for url_el in croot.findall("sm:url", NS):
            loc = url_el.findtext("sm:loc", namespaces=NS)
            lastmod = _parse_dt(url_el.findtext("sm:lastmod", namespaces=NS))
            if not loc or (lastmod and lastmod < cutoff):
                continue
            out.append(
                {
                    "url": loc,
                    "title": "",  # resolved later from og:title
                    "summary": "",
                    "published_at": lastmod,
                    "image_url": None,
                }
            )
    return out


@adapter("gnews")
def fetch_gnews(source, window_hours):
    """Google News RSS. `when:1d` is mandatory - without it results are
    relevance-sorted and include years-old archive pages."""
    # `query` may be a list: Google News caps one search at 100 results, and
    # INA publishes ~160 in-scope articles a day, so it is read section by
    # section (site:ina.iq/ar/political, .../local, ...). Duplicates across
    # queries are removed on the resolved link later, by url_hash.
    if isinstance(source["query"], list):
        out = []
        for q in source["query"]:
            out.extend(fetch_gnews({**source, "query": q}, window_hours))
        return out
    hl, gl = source.get("hl", "fr"), source.get("gl", "MA")
    query = f"{source['query']} when:{max(1, window_hours // 24)}d"
    url = (
        "https://news.google.com/rss/search"
        f"?q={requests.utils.quote(query)}&hl={hl}&gl={gl}&ceid={gl}:{hl}"
    )
    # Retried: a runner occasionally gets one refused Google News request, and
    # with no retry the whole outlet read as empty. On the 2026-09-26 Algeria
    # candidate El Watan and Horizons both fell back here and got 0, while the
    # audit on the same config hours earlier got 10 and 92.
    r = None
    reason = "no attempt"
    for attempt in range(3):
        # A retry from intake.py carries its deadline: once it has passed, no
        # further try starts, so the recovery budget holds inside this loop too.
        if attempt and source.get("_deadline") and _clock() > source["_deadline"]:
            reason = f"{reason}; retry budget used up"
            break
        try:
            r = _SESSION.get(url, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                break
            reason = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001
            reason = type(exc).__name__
        r = None
        if attempt < 2:
            time.sleep(3 * (attempt + 1) ** 2)
    if r is None:
        print(f"       {source.get('id', '?')}: Google News failed 3 times ({reason})",
              flush=True)
        _record_failure(source, reason)
        return []
    feed = feedparser.parse(r.content)
    # An HTTP 200 that is not a feed (an HTML error or consent page) must not
    # read as a quiet day. A real feed with no entries is fine: it says <rss.
    if not feed.entries and (feed.bozo or b"<rss" not in r.content[:4096].lower()):
        print(f"       {source.get('id', '?')}: Google News answered 200 without a feed",
              flush=True)
        _record_failure(source, "HTTP 200, not a feed")
        return []
    out = []
    for e in feed.entries:
        title = _clean(e.get("title"))
        # Google appends " - Publisher" to titles; strip it.
        publisher = (e.get("source") or {}).get("title")
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(publisher) - 3]
        if source.get("title_strip"):
            title = re.sub(source["title_strip"], "", title).strip()
        out.append(
            {
                "url": e.get("link"),
                "title": title,
                "summary": "",
                "published_at": _parse_dt(e.get("published_parsed")),
                "image_url": None,
                "via_gnews": True,
            }
        )
    return out


# Language prefixes some outlets put ahead of the section: El Khabar files its
# French edition under /fr/economie/..., so the naive "first segment" rule
# returned "fr" for every French article and no section filter could ever match.
_LANG_SEGMENTS = {"fr", "ar", "en", "es", "kab", "amazigh", "tamazight",
                  # Rudaw spells the edition out: /english/categories/iraq/...
                  "english", "arabic", "sorani", "kurmanci", "turkish", "ku"}


def url_section(url: str, skip=()) -> str | None:
    """First meaningful path segment, which most of these outlets use as the
    section (`/politique`, `/sports`, `/culture`), skipping a language prefix.

    `skip`: per-source container segments that precede the section (the
    source's `sections.skip_segments`) - Alsumaria files under
    /news/<section>/, Rudaw under /english/categories/<section>/. Per source,
    because "news" IS the section on other sites."""
    # Percent-decoded: Nessma files sport under /رياضة/, which arrives as
    # %d8%b1%d9%8a%d8%a7%d8%b6%d8%a9 and could never match an exclude list.
    path = unquote(urlparse(url).path).strip("/").split("/")
    for seg in path:
        if not seg or seg.isdigit() or len(seg) >= 40:
            continue
        if seg.lower() in _LANG_SEGMENTS or seg.lower() in skip:
            continue
        return seg.lower()
    return None


def _skip(spec: dict) -> set[str]:
    return {s.lower() for s in spec.get("skip_segments", [])}


def _section_of(item: dict, spec: dict) -> str | None:
    if spec.get("from_url"):
        return url_section(item.get("url") or "", _skip(spec))
    if spec.get("from_feed_category"):
        cats = item.get("categories") or []
        return cats[0] if cats else None
    return item.get("section")


# Applied to EVERY source, not just the one we happened to inspect closely.
# A story carrying any of these signals is her beat regardless of what else it
# is tagged or filed under: a Spanish party opposing Morocco's World Cup bid
# over Ceuta is tagged both `sport` and `politique`, and the political reading
# is the one that matters.
# Labels strong enough to KEEP an article whatever else it is tagged. Inclusion
# is tested before exclusion (see _section_allowed), so everything here overrides
# every per-source exclusion - which is the point: a World Cup 2030
# expropriations story tagged `sport` AND `politique` must survive a sport filter.
#
# That power is why this set holds SUBJECTS only. It previously also contained
# the broad filing labels `regions`/`régions`/`جهات` (where a story happened, not
# what it is about) and `faits-divers`/`حوادث` (the crime-miscellany column).
# Those protected nothing worth protecting and defeated real filters: a Horizons
# item tagged `sports divers` plus `regions` was immune to the sport exclusion
# before it was ever tested, and `faits-divers` made the police-blotter column -
# precisely the material the reader does not want - unfilterable at intake.
#
# A story carrying only a filing label is still kept; it simply is no longer
# IMMUNE. That is the difference between "nothing says drop this" and "something
# says never drop this".
DEFAULT_PROTECT = {
    "politique", "politics", "économie", "economie", "économie & entreprise",
    "economy", "société", "societe", "society", "justice", "juridique",
    "environnement", "sante", "santé",
    "education", "éducation", "emploi", "social", "medias", "médias",
    "سياسة", "اقتصاد", "مجتمع", "قضاء", "بيئة", "صحة", "تعليم",
}


def _labels_of(item: dict, spec: dict) -> set[str]:
    """Every section-ish label we know for an item: feed categories, the URL
    path segment, and any section stamped on it at fetch time."""
    labels = {c.lower() for c in (item.get("categories") or [])}
    url = item.get("url") or ""
    # A news.google.com redirect's first segment is "rss", which is not a
    # section; reading it as one made every unresolved Google News item carry
    # a label, so a source with an `include` list dropped all of them.
    seg = None if "news.google." in url else url_section(url, _skip(spec))
    if seg:
        labels.add(seg)
    if item.get("section"):
        labels.add(str(item["section"]).lower())
    return labels


def _section_allowed(item: dict, spec: dict) -> bool:
    """Inclusion is checked BEFORE exclusion, for every source.

    Order matters and is deliberate: look for a reason to keep an article
    first, and only then for a reason to drop it. Free-form tags mean one story
    carries several labels, so an `sport` tag alongside `politique` must not
    decide the outcome. Absent metadata is always allowed - we never drop an
    item just because the outlet told us nothing.
    """
    include = {s.lower() for s in spec.get("include", [])}
    exclude = {s.lower() for s in spec.get("exclude", [])}
    protect = {s.lower() for s in spec.get("protect", [])} | DEFAULT_PROTECT

    labels = _labels_of(item, spec)
    if not labels:
        return True
    # 1. INCLUDE: any relevant label keeps the article, whatever else it carries.
    if labels & protect:
        return True
    if include and labels & include:
        return True
    # 2. EXCLUDE: only now do we look for a reason to drop it.
    if exclude and labels & exclude:
        return False
    return not include


_ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿ]")


def _lang_of(item: dict, source: dict) -> str:
    """Language from the SCRIPT of the title, falling back to the source default.

    A source's configured language is a good default and a bad guarantee:
    Echorouk's news sitemap mixes Arabic, French and English under one feed, so
    13 of 125 Algerian articles arrived declared `ar` with Latin-script titles.
    That is not cosmetic - it renders French headlines right-to-left in the UI and
    files them in the Arabic bucket, where cross-language merging can never reach
    them.

    Script only distinguishes Arabic from Latin, which is the axis that matters
    here; French versus English keeps the source's own default.
    """
    default = source.get("lang", "fr")
    title = (item.get("title") or "").strip()
    if not title:
        return default
    if _ARABIC_SCRIPT.search(title):
        return "ar"
    return source.get("latin_lang", "fr") if default == "ar" else default


def _diagnose(source: dict) -> str:
    """Say WHY a source returned nothing, in one line.

    Adapters swallow failures and return [] so one bad publisher cannot break a
    run. The cost is that a silently empty source looks identical to a quiet one,
    and twice now that has hidden a real regression for days: L'Economiste's
    sitemap and El Watan's REST API both answer a residential IP and are blocked
    from GitHub's runners, and both simply reported 0.

    Costs one extra request, only on the path where we already have nothing.
    """
    url = source.get("url") or ""
    if source["method"] == "gnews" and source.get("query"):
        # Probe the QUERY, not the bare endpoint. Reporting "HTTP 404 from
        # news.google.com/rss/search" was worse than useless: the bare search
        # path always 404s, so the message described our own probe rather than
        # the source, and it read as if Google News were down when the real
        # finding was "this outlet is not indexed".
        hl, gl = source.get("hl", "fr"), source.get("gl", "MA")
        q = source["query"]
        query = f"{q[0] if isinstance(q, list) else q} when:1d"
        url = (
            "https://news.google.com/rss/search"
            f"?q={requests.utils.quote(query)}&hl={hl}&gl={gl}&ceid={gl}:{hl}"
        )
        r = _get(url)
        if r is None:
            return f"Google News unreachable for {source['query']}"
        n = len(feedparser.parse(r.content).entries)
        return (
            f"Google News returned {n} items for `{source['query']}` — "
            "the outlet is not indexed under that domain"
        )
    if not url:
        return "no url configured"
    # Probe the endpoint the adapter actually calls, not the site root - the
    # whole point is to learn what the runner sees.
    if source["method"] == "wordpress_api":
        url = f"{source.get('reader', '')}{url.rstrip('/')}/wp-json/wp/v2/posts?per_page=1&_fields=link"
    try:
        r = _SESSION.get(url, headers=HEADERS, timeout=TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - this IS the diagnostic
        return f"{url[:60]} unreachable: {type(exc).__name__}"
    if r.status_code != 200:
        return f"HTTP {r.status_code} from {url[:60]}"
    body = (r.text or "")[:4000].lower()
    for marker, label in (
        ("just a moment", "Cloudflare challenge"),
        ("attention required", "Cloudflare block"),
        ("captcha", "captcha wall"),
        ("access denied", "access denied"),
    ):
        if marker in body:
            return f"HTTP 200 but {label} from {url[:50]}"
    return (
        f"HTTP 200 from {url[:50]} but no items in window — "
        "feed reachable and genuinely quiet, or the payload shape changed"
    )


def _title_key(title: str | None) -> str:
    return re.sub(r"\W+", " ", (title or "").lower()).strip()


def late_section_gate(items: list[dict], sources: list[dict]) -> tuple[list[dict], Counter]:
    """Apply each source's section spec AFTER enrichment, where only then it can see.

    Two cases. `from_jsonld` sources (SNRT, Echorouk) write their section only
    in the article page's JSON-LD. And any Google News item - a gnews source,
    a fallback, a supplement - was a news.google.com redirect at fetch time,
    so the fetch-time filter saw no section at all; once enrichment has
    resolved the link, the publisher's URL path and page metadata are there.
    Items with no section information still pass (see _section_allowed).
    """
    specs = {s["id"]: s["sections"] for s in sources if s.get("sections")}
    kept, dropped = [], Counter()
    for it in items:
        spec = specs.get(it.get("source_id"))
        if spec and (spec.get("from_jsonld") or it.get("via_gnews")) \
                and not _section_allowed(it, spec):
            dropped[it.get("section") or url_section(it.get("url") or "", _skip(spec)) or "-"] += 1
            continue
        kept.append(it)
    return kept, dropped


def fetch_source(source: dict, window_hours: int) -> list[dict]:
    """Run one source's adapter and normalise the results.

    A source may fan out into several section feeds; sections the outlet
    publishes but we do not want (sport, culture) are simply never fetched.
    """
    spec = source.get("sections") or {}
    template = spec.get("feed_template")

    if template:
        items = []
        for section in spec.get("include", []):
            child = {**source, "url": template.format(section=section),
                     "_route": "primary", "_section": section}
            child.pop("sections", None)
            for it in get_adapter(source["method"])(child, window_hours):
                it["section"] = section
                items.append(it)
        return _decorate(source, items, window_hours)
    items = get_adapter(source["method"])({**source, "_route": "primary"}, window_hours)
    # A direct route that works from one network can return nothing from
    # another: L'Economiste's sitemap answers a residential IP and serves
    # a Cloudflare challenge to GitHub's runners. `fallback_method` names
    # a second adapter to try when the primary yields zero items.
    if not items and source.get("fallback_method"):
        fb = {**source, "method": source["fallback_method"], "_route": "fallback"}
        items = get_adapter(fb["method"])(fb, window_hours)
        if items:
            print(
                f"       {source['id']}: primary {source['method']} empty, "
                f"fell back to {fb['method']} ({len(items)} items)",
                flush=True,
            )
    diagnosis = _diagnose(source) if not items else None
    if diagnosis:
        print(f"       {source['id']}: 0 items — {diagnosis}", flush=True)
    # A second route ALONGSIDE the primary. Some feeds only ever hold the
    # latest 10 items (WordPress default): audited 2026-09-24 from a runner,
    # Aujourd'hui le Maroc's feed had 10 inside 48h against 44 in Google
    # News, Business News 10 against 82. `supplement_method: gnews` adds the
    # Google News items whose title the primary does not already carry.
    if source.get("supplement_method"):
        sup = {**source, "method": source["supplement_method"], "_route": "supplement"}
        have = {_title_key(it.get("title")) for it in items}
        extra = [it for it in get_adapter(sup["method"])(sup, window_hours)
                 if _title_key(it.get("title")) not in have]
        if extra:
            print(f"       {source['id']}: +{len(extra)} via {sup['method']} "
                  f"on top of {len(items)} from {source['method']}", flush=True)
        items = items + extra
    # A primary that broke outright (403, unreachable, a captcha) with no
    # second route at all is a failure intake.py retries and reports. Not when
    # the probe says the feed answered and is simply quiet (Inkyfada), and not
    # when a fallback or supplement exists: that route reports its own outcome,
    # and a second route that answered - even with nothing new - means the
    # outlet was read (INA's RSS is always 403; Google News carries it).
    # A reader source is never "quiet": the reader answers a probe even when the
    # read itself failed, and that looked like a calm day on 31/10.
    if (not items and diagnosis and not source.get("fallback_method")
            and not source.get("supplement_method") and source["method"] != "gnews"
            and (source.get("reader") or not diagnosis.startswith("HTTP 200 from"))):
        _record_failure({**source, "_route": "primary"}, diagnosis)
    items = _filter(source, items)
    return _decorate(source, items, window_hours)


def _filter(source: dict, items: list[dict]) -> list[dict]:
    """The per-source filters for a non-template source: url_match,
    drop_title, the section filter, and each item's section."""
    spec = source.get("sections") or {}
    # `url_match`: keep only publisher URLs matching this regex. Rudaw has
    # ONE sitemap for five language editions (45k rows); without this the
    # Sorani, Kurmanji and Turkish articles would all be enriched and
    # labelled. Google News links are not publisher URLs yet; they pass.
    if source.get("url_match"):
        rx = re.compile(source["url_match"])
        items = [it for it in items
                 if it.get("via_gnews") or rx.search(it.get("url") or "")]
    # `drop_title`: a regular column that is not news, recognisable only by
    # its title (Amwaj's "Old News:" history reprints).
    if source.get("drop_title"):
        rx = re.compile(source["drop_title"])
        items = [it for it in items if not rx.search(it.get("title") or "")]
    if spec:
        items = [it for it in items if _section_allowed(it, spec)]
    for it in items:
        it.setdefault("section", _section_of(it, spec))
    return items


def _decorate(source: dict, items: list[dict], window_hours: int) -> list[dict]:
    """The date gate and the per-item fields every fetched article carries."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)
    now = datetime.now(timezone.utc)

    out = []
    # `time_offset_hours`: a publisher whose clock is mislabelled. Rudaw's
    # sitemap stamps Erbil local time (UTC+3, no DST) with a "Z": audited
    # 13/10, an article stamped 23:59Z at 21:27 UTC, its page showing the same
    # 23:59 - so its articles looked 3 h newer than they were, some in the
    # future. -3 puts them back on UTC.
    offset = timedelta(hours=float(source.get("time_offset_hours") or 0))
    for it in items:
        if not it.get("url"):
            continue
        # Once only: a carried-over article (intake.py) comes through here again.
        if offset and it.get("published_at") and not it.get("via_gnews") \
                and not it.get("time_fixed"):
            it["published_at"] = it["published_at"] + offset
            it["time_fixed"] = True
        pub = it.get("published_at")
        # Second date gate: `when:1d` has been observed leaking stale items.
        if pub is None or pub < cutoff or pub > now + timedelta(hours=6):
            continue
        it["source_id"] = source["id"]
        it["source_name"] = source["name"]
        # One editorial organisation may publish under several feeds (Hespress
        # AR + FR). Cluster size and outlet counts use this, not the feed name.
        it["newsroom"] = source.get("newsroom", source["id"])
        it["alignment"] = source["alignment"]
        it["lang"] = _lang_of(it, source)
        it["url_hash"] = url_hash(it["url"])
        it.setdefault("section", None)
        it["corroboration_only"] = bool(source.get("corroboration_only"))
        # Tier-C sources are on the Google News fallback precisely because
        # their own site is unreachable (Cloudflare, or a JS-only SPA), so
        # fetching the resolved page is guaranteed to fail - it just fails
        # slowly. Resolve the link for the reader, then stop.
        #
        # Keyed on the ITEM's via_gnews flag, not the source's configured
        # method: when a direct source falls back to gnews mid-run, its items
        # are Google News links and page-fetching them is the slow failure
        # this mode exists to avoid.
        it["enrich_mode"] = source.get(
            "enrich", "resolve_only" if it.get("via_gnews") else "full"
        )
        # Carried per ITEM, not read from config at enrichment time, for the
        # same reason enrich_mode is. Note this stays TRUE for Google News
        # items: the reason `resolve_only` exists is that a tier-C publisher's
        # page cannot be fetched at all, and for a browser source that is no
        # longer true. SNRT is discovered through Google News because its feeds
        # are hard-blocked, and then read directly once the link resolves.
        it["browser"] = bool(source.get("browser"))
        if source.get("title_strip"):
            it["title_strip"] = source["title_strip"]
        out.append(it)
    return out


def finish(source: dict, raw: list[dict], window_hours: int,
           have_titles: set[str] | None = None) -> list[dict]:
    """Raw items that did not come through fetch_source - a retried query, or
    the previous run's snapshot (intake.py) - put through the same filters,
    date gate and decoration with the CURRENT config, minus titles the source
    already carries."""
    have = have_titles or set()
    items = [it for it in raw if _title_key(it.get("title")) not in have]
    spec = source.get("sections") or {}
    if spec.get("feed_template"):
        # Template sources fetch only the sections listed today; a row from a
        # section dropped since the snapshot must not come back (Codex).
        include = set(spec.get("include", []))
        items = [it for it in items if it.get("section") in include]
    else:
        items = _filter(source, items)
    return _decorate(source, items, window_hours)


def retry_failed(failure: dict, window_hours: int) -> list[dict]:
    """Run one recorded failed query again; raw items, [] if it fails again
    (which records it again)."""
    child = {k: v for k, v in failure.items() if k != "_reason"}
    items = get_adapter(child["method"])(child, window_hours)
    if child.get("_section"):
        for it in items:
            it["section"] = child["_section"]
    return items
