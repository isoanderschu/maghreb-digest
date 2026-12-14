#!/usr/bin/env python3
"""Fetch each outlet's icon once into web/public/logos/<source_id>.<ext>.

    python fetch_logos.py morocco

Stored locally rather than hotlinked or proxied through a favicon service:
nine files, no third-party dependency on every page view, no request from the
reader's browser to anyone but us, and it still works for the outlets whose own
sites block us (their icon usually sits on a CDN that does not).

Run this when the source list changes, not on every digest build.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))
from fetch import get_url  # noqa: E402

ROOT = Path(__file__).parent
LOGO_DIR = ROOT.parent / "web" / "public" / "logos"

# Where an outlet's icon actually lives, when its own pages are unreachable.
# Google News's favicon service is used only as a last resort, at build time -
# never from the reader's browser.
FALLBACK_DOMAIN = {
    # Morocco
    "hespress_ar": "hespress.com",
    "hespress_fr": "fr.hespress.com",
    "telquel": "telquel.ma",
    "aujourdhui": "aujourdhui.ma",
    "yabiladi": "yabiladi.com",
    "le360": "le360.ma",
    "leconomiste": "leconomiste.com",
    "snrt": "snrtnews.com",
    "medi1": "medi1tv.com",
    "map": "mapnews.ma",
    # Algeria
    "elwatan": "elwatan.dz",
    "tsa": "tsa-algerie.com",
    "echorouk": "echoroukonline.com",
    "elkhabar_ar": "elkhabar.com",
    "elkhabar_fr": "elkhabar.com",
    "oran": "lequotidien-oran.dz",
    "aps": "aps.dz",
    "entv": "entv.dz",
    "radiom": "radiom.info",
    # Tunisia
    "lapresse": "lapresse.tn",
    "kapitalis": "kapitalis.com",
    "nawaat": "nawaat.org",
    "businessnews": "businessnews.com.tn",
    "tap": "tap.info.tn",
    "watania": "watania.tn",
    "nessma": "nessma.tv",
    "elhiwar": "elhiwarettounsi.com",
    "attessia": "attessia.tn",
    # Iraq
    "shafaq_ar": "shafaq.com",
    "shafaq_en": "shafaq.com",
    "n964_ar": "964media.com",
    "n964_en": "en.964media.com",
    "alsumaria": "alsumaria.tv",
    "rudaw_en": "rudaw.net",
    "rudaw_ar": "rudaw.net",
    "ina": "ina.iq",
    "amwaj": "amwaj.media",
    "alarabiya_iraq": "alarabiya.net",
}

# Below this, an icon looks worse than a clean lettermark at display size.
MIN_USABLE_PX = 48

# Conventional large-icon locations, tried before falling back.
EXTRA_PATHS = (
    "apple-touch-icon.png",
    "apple-touch-icon-precomposed.png",
    "apple-touch-icon-180x180.png",
    "android-chrome-192x192.png",
    "favicon-192x192.png",
    "favicon-96x96.png",
)

ICON_RE = re.compile(
    r'<link[^>]+rel=["\'][^"\']*(?:apple-touch-icon|shortcut icon|icon)[^"\']*["\'][^>]*>',
    re.I,
)
HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.I)
SIZES_RE = re.compile(r'sizes=["\'](\d+)', re.I)


def _candidates(html: str, base: str) -> list[tuple[int, str]]:
    """(size, url) for every declared icon, largest first."""
    out = []
    for tag in ICON_RE.findall(html):
        href = HREF_RE.search(tag)
        if not href:
            continue
        size = SIZES_RE.search(tag)
        out.append((int(size.group(1)) if size else 0, urljoin(base, href.group(1))))
    return sorted(out, reverse=True)


def _png_size(data: bytes) -> tuple[int, int] | None:
    import struct

    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return None


def _save(source_id: str, data: bytes, url: str) -> str | None:
    if len(data) < 100:
        return None
    ext = Path(urlparse(url).path).suffix.lower()
    if ext not in (".png", ".ico", ".svg", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    path = LOGO_DIR / f"{source_id}{ext}"
    path.write_bytes(data)
    return path.name


def fetch_one(source_id: str, domain: str) -> str | None:
    for scheme in ("https://www.", "https://"):
        home = get_url(f"{scheme}{domain.removeprefix('www.')}/")
        if home is None:
            continue
        for _size, url in _candidates(home.text, home.url):
            r = get_url(url)
            if r is not None and r.content:
                name = _save(source_id, r.content, url)
                if name:
                    return name
        # Declared nothing usable: try the conventional location.
        r = get_url(urljoin(home.url, "/favicon.ico"))
        if r is not None and r.content:
            name = _save(source_id, r.content, "/favicon.ico")
            if name:
                return name

    # Site unreachable (Cloudflare). Take the icon from Google's cache once,
    # at build time, so the reader still never talks to a third party.
    r = get_url(f"https://www.google.com/s2/favicons?sz=128&domain={domain}")
    if r is not None and len(r.content) > 100:
        return _save(source_id, r.content, "icon.png")
    return None


def best_icon(source_id: str, domain: str) -> tuple[str, int] | None:
    """Largest icon we can find, preferring the outlet's own declaration."""
    best: tuple[int, bytes, str] | None = None

    for scheme in ("https://www.", "https://"):
        base = f"{scheme}{domain.removeprefix('www.')}/"
        home = get_url(base)
        urls = [u for _s, u in _candidates(home.text, home.url)] if home else []
        urls += [urljoin(base, p) for p in EXTRA_PATHS]
        for url in urls:
            r = get_url(url)
            if r is None or not r.content:
                continue
            size = _png_size(r.content)
            px = size[0] if size else 0
            if best is None or px > best[0]:
                best = (px, r.content, url)
        if best and best[0] >= MIN_USABLE_PX:
            break

    # Site unreachable (Cloudflare): take it from Google's cache once, at BUILD
    # time, so the reader's browser still only ever talks to us.
    r = get_url(f"https://www.google.com/s2/favicons?sz=256&domain={domain}")
    if r is not None and len(r.content) > 100:
        size = _png_size(r.content)
        px = size[0] if size else 0
        if best is None or px > best[0]:
            best = (px, r.content, "google-s2")

    if best is None:
        return None
    name = _save(source_id, best[1], best[2] if best[2] != "google-s2" else "i.png")
    return (name, best[0]) if name else None


def main() -> None:
    import json

    countries = sys.argv[1:] or ["morocco", "algeria", "tunisia"]

    # Accumulate onto whatever is already there. Each country runs independently
    # (some sites 403 datacenter IPs on the day), and overwriting the manifest
    # per country was silently dropping every logo but the last country's.
    out = LOGO_DIR / "manifest.json"
    manifest: dict[str, str] = {}
    if out.exists():
        manifest = json.loads(out.read_text())

    for country in countries:
        cfg = yaml.safe_load((ROOT / "config" / f"{country}.yml").read_text())
        print(f"=== {country} ===")
        for source in cfg["sources"]:
            sid = source["id"]
            domain = FALLBACK_DOMAIN.get(sid)
            if not domain:
                print(f"  {sid:14s} no domain mapped")
                continue
            got = best_icon(sid, domain)
            if got and got[1] >= MIN_USABLE_PX:
                manifest[source["name"]] = got[0]
                print(f"  {source['name']:24s} {got[0]:26s} {got[1]}px")
            else:
                px = got[1] if got else 0
                # Keep any logo a previous run found rather than regress to a
                # lettermark because the site happened to 403 this time.
                kept = " (keeping earlier)" if source["name"] in manifest else ""
                print(f"  {source['name']:24s} {'lettermark':26s} "
                      f"({px}px < {MIN_USABLE_PX}px){kept}")

    # Keyed by display name so the UI needs no id mapping.
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\n{len(manifest)} usable logos; manifest -> {out.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
