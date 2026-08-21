#!/usr/bin/env python3
"""Fetch each X account's avatar once into web/public/avatars/<handle>.jpg.

    python fetch_avatars.py                 # every account in every config
    python fetch_avatars.py morocco algeria # named countries only

Stored locally for the same reason the outlet logos are (see fetch_logos.py):
the reader's browser should talk to us and no one else, and hotlinking
pbs.twimg.com would announce on every page view which dissidents and ministers
she reads. twitterapi.io returns the avatar URL in `twitter/user/info`, one
cheap metadata call per handle - not a post purchase.

Run this when the account list changes, not on every digest build. Avatars
change rarely; a stale one is a cosmetic miss, not a wrong fact.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
AVATAR_DIR = ROOT.parent / "web" / "public" / "avatars"
INFO = "https://api.twitterapi.io/twitter/user/info"


def _key() -> str:
    key = os.getenv("TWITTERAPI_IO_KEY")
    if not key:
        for line in (ROOT.parent / ".env").read_text().splitlines():
            if line.startswith("TWITTERAPI_IO_KEY="):
                key = line.partition("=")[2].strip().strip("'\"")
    if not key:
        sys.exit("TWITTERAPI_IO_KEY unset")
    return key


def _accounts(countries: list[str]) -> list[dict]:
    files = ([ROOT / "config" / f"{c}.yml" for c in countries] if countries
             else sorted((ROOT / "config").glob("*.yml")))
    out = []
    for f in files:
        cfg = yaml.safe_load(f.read_text()) or {}
        for a in cfg.get("x_accounts") or []:
            if a.get("active", True):
                out.append(a)
    return out


def _full_size(url: str) -> str:
    """Twitter serves the 48px `_normal` variant by default; ask for 400px.

    The URL shape is .../<id>_normal.jpg - swapping the suffix is Twitter's
    documented way to size up, and it falls back to the original on a miss.
    """
    for suffix in ("_normal", "_bigger", "_mini"):
        if suffix in url:
            return url.replace(suffix, "_400x400")
    return url


def fetch(countries: list[str]) -> None:
    key = _key()
    AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = AVATAR_DIR / "manifest.json"
    manifest: dict[str, str] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    for account in _accounts(countries):
        handle = account["handle"]
        try:
            req = urllib.request.Request(
                f"{INFO}?userName={handle}", headers={"x-api-key": key}
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                info = json.load(r)
            data = info.get("data") if isinstance(info.get("data"), dict) else info
            pic = (data or {}).get("profilePicture")
            if not pic:
                print(f"  {handle:18s} no avatar returned")
                continue
            req = urllib.request.Request(
                _full_size(pic), headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                blob = r.read()
            fname = f"{handle.lower()}.jpg"
            (AVATAR_DIR / fname).write_bytes(blob)
            manifest[handle] = fname
            print(f"  {handle:18s} {len(blob):>6} bytes -> {fname}")
        except Exception as exc:  # noqa: BLE001 - one bad handle must not stop the rest
            print(f"  {handle:18s} FAILED {type(exc).__name__}: {exc}")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(manifest)} avatars to {AVATAR_DIR}")


if __name__ == "__main__":
    fetch([a for a in sys.argv[1:]])
