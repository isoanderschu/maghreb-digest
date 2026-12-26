"""Does the X provider deliver? Reads every configured account for real.

Fetches the last few hours of all X accounts and prints what came back. No
page is built and nothing is published. Costs one X credit per post (6 hours:
roughly 100). Use it after changing the provider, the key or the account list:
  python3 pipeline/check_x_live.py [--hours 6]
or the "Check X" workflow, which has the key. Exit 1 if any account failed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import x_api  # noqa: E402
import x_fetch  # noqa: E402

COUNTRIES = ["morocco", "algeria", "tunisia", "iraq"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=int, default=6)
    hours = ap.parse_args().hours
    asked = bought = kept = 0
    failed: list[str] = []
    spent = None
    for c in COUNTRIES:
        print(f"== {c}")
        cfg = yaml.safe_load((ROOT / "config" / f"{c}.yml").read_text())
        posts = x_fetch.fetch_accounts(
            x_fetch.news_accounts(cfg) + x_fetch.commentary_accounts(cfg), hours)
        lr = dict(x_fetch.LAST_RUN)
        asked, bought, kept = asked + lr["accounts"], bought + lr["bought"], kept + len(posts)
        if lr["outage"] or lr["credits_exhausted"] or lr["errors"]:
            failed.append(f"{c}: {lr['errors']} failed, {lr['skipped']} not asked"
                          + (f" ({lr['outage']})" if lr["outage"] else ""))
        if posts:
            p = posts[0]
            print(f"       newest: {p['published_at']:%Y-%m-%d %H:%M} UTC, @{p['handle']}, "
                  f"lang {p['lang']}, {len(p['text'])} characters, link {bool(p['url'])}")
        if lr["credits_before"] is not None and lr["credits_after"] is not None:
            spent = (spent or 0) + lr["credits_before"] - lr["credits_after"]
    print(f"\n{asked} accounts, {hours} h: {bought} posts bought, {kept} usable, "
          f"{spent} credits; at this rate ${bought / hours * 24 * 30 / x_api.CREDITS_PER_USD:.2f} a month")
    if failed:
        sys.exit("FAILED - " + "; ".join(failed))


if __name__ == "__main__":
    main()
