"""Fetch match IDs with available replays for a Ranked player.

Writes one match ID per line (compatible with fetch_replays.py --queue).

    python fetch_match_ids.py LatePig
    python fetch_match_ids.py LatePig --out latepig_ids.txt --type 2
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

API = "https://api.mcsrranked.com/users/{name}/matches?count=50"
USER_AGENT = "MCSR-Ranked/6.0.0 (mcsrranked.com)"
COUNT = 50


def fetch_page(name, before, match_type):
    url = API.format(name=name)
    if before is not None:
        url += f"&before={before}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    if data.get("status") != "success":
        return []
    return [m for m in data["data"] if m["type"] == match_type]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("player", help="Ranked nickname")
    ap.add_argument("--out", type=Path, help="output file (default <player>_match_ids.txt)")
    ap.add_argument("--type", type=int, default=2, help="match type filter (default 2 = ranked, 3 = private)")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between pages (default 0.5)")
    args = ap.parse_args()

    out = args.out or Path(f"{args.player}_match_ids.txt")
    before = None  # initial page: most recent
    seen, kept = set(), []
    while True:
        page = fetch_page(args.player, before, args.type)
        if not page:
            break
        for m in page:
            if m["id"] not in seen:
                seen.add(m["id"])
                if m.get("replayExists"):
                    kept.append(m["id"])
        before = page[-1]["id"]
        print(f"fetched page: {len(page)} matches, {len(kept)} with replays", flush=True)
        if len(page) < COUNT:
            break
        time.sleep(args.delay)

    kept.sort()
    out.write_text("".join(f"{i}\n" for i in kept), encoding="utf-8")
    print(f"done: {len(kept)} replayed matches -> {out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("stopped")
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Error: {exc}")
