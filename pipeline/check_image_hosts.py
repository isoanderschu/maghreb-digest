"""Every configured publisher must be on the image proxy's allowlist.

web/app/img/route.ts only proxies images from listed domains. An image whose
host is missing falls back to a direct load from the publisher, which shows the
reader's IP to that publisher, and nothing on the page shows it. This compares
the domains in pipeline/config/*.yml (each source's `url` and `site:` query)
with the list in the route. Offline; run by CI.

    python3 pipeline/check_image_hosts.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parent
ROUTE = ROOT.parent / "web" / "app" / "img" / "route.ts"


def allowed() -> list[str]:
    text = ROUTE.read_text()
    block = text[text.index("const ALLOWED_DOMAINS = ["):]
    block = block[:block.index("];")]
    return re.findall(r'"([a-z0-9.\-]+)"', block)


def covered(host: str, domains: list[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def configured() -> dict[str, str]:
    """host -> source id, for every source that names a site."""
    hosts: dict[str, str] = {}
    for path in sorted((ROOT / "config").glob("*.yml")):
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict):
            continue
        for src in cfg.get("sources") or []:
            if src.get("enabled") is False:
                continue
            if src.get("url"):
                hosts[urlparse(src["url"]).hostname.lower()] = f"{path.stem}/{src['id']}"
            query = src.get("query") or ""
            queries = query if isinstance(query, list) else [query]
            for q in queries:
                for site in re.findall(r"site:([a-z0-9.\-]+)", q):
                    hosts[site.lower()] = f"{path.stem}/{src['id']}"
    return hosts


def main() -> int:
    domains = allowed()
    missing = {h: s for h, s in configured().items() if not covered(h, domains)}
    if missing:
        for host, src in sorted(missing.items()):
            print(f"FAIL {src}: {host} is not on the image proxy allowlist ({ROUTE.name})")
        return 1
    print(f"image proxy covers all configured publishers ({len(domains)} domains)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
