"""Combined live MCSR Ranked match-ID fetcher + Elo-filtered replay downloader.

Polls the MCSR Ranked API for recent matches (globally or for a specific player),
filters for `replayExists` and `max(eloRate) >= --min-elo` (default 1350), and
downloads qualifying .rrf files into TCC/replays/<match_id>.rrf via curl.exe.

Examples:
    python fetch_live.py                              # 24/7 global 1350+ Elo watcher
    python fetch_live.py --min-elo 1500 --interval 60
    python fetch_live.py --player LatePig --once      # single sweep for one player
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECENT_API = "https://api.mcsrranked.com/matches?count=50&type={match_type}"
PLAYER_API = "https://api.mcsrranked.com/users/{name}/matches?count=50"
REPLAY_URL = "https://replay.mcsrranked.com/matches/{match_id}.rrf"
USER_AGENT = "MCSR-Ranked/6.0.0 (mcsrranked.com)"


def fetch_recent_matches(match_type: int = 2, player: str | None = None) -> list[dict]:
    url = PLAYER_API.format(name=player) if player else RECENT_API.format(match_type=match_type)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    if data.get("status") != "success":
        return []
    return [m for m in data.get("data", []) if m.get("type") == match_type]


def max_match_elo(match: dict) -> int:
    elos = [int(p["eloRate"]) for p in match.get("players", []) if p.get("eloRate") is not None]
    return max(elos) if elos else 0


def download_replay(match_id: int, out_path: Path) -> tuple[bool, str]:
    tmp = out_path.with_suffix(".rrf.part")
    url = REPLAY_URL.format(match_id=match_id)
    cmd = ["curl.exe", "-fsSL", "--connect-timeout", "30", "--max-time", "300",
           "-A", USER_AGENT, "-o", str(tmp), url]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, res.stderr.strip() or f"exit {res.returncode}"
    tmp.replace(out_path)
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-elo", type=int, default=1350, help="minimum max player Elo in match (default 1350)")
    ap.add_argument("--type", type=int, default=2, help="match type (default 2 = ranked)")
    ap.add_argument("--player", default=None, help="optional: fetch matches for one player only")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "TCC" / "replays", help="output directory for .rrf files")
    ap.add_argument("--state", type=Path, default=ROOT / "live_fetched_ids.txt", help="file tracking downloaded match IDs")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between downloads (default 60)")
    ap.add_argument("--poll", type=float, default=120.0, help="seconds between API polls when idle (default 120)")
    ap.add_argument("--once", action="store_true", help="fetch one page and exit instead of looping 24/7")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[int] = set()
    if args.state.exists():
        for line in args.state.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.isdigit():
                seen.add(int(line))

    scope = f"player={args.player}" if args.player else "global recent"
    print(f"[fetch_live] {scope} | min_elo={args.min_elo} | interval={args.interval}s | "
          f"out={args.out_dir} | known_ids={len(seen)}", flush=True)

    try:
        while True:
            ts = datetime.now().strftime("%H:%M:%S")
            try:
                matches = fetch_recent_matches(match_type=args.type, player=args.player)
            except Exception as exc:  # noqa: BLE001
                print(f"[{ts}] API error: {exc}", flush=True)
                if args.once:
                    return 1
                time.sleep(args.poll)
                continue

            queue = []
            for m in matches:
                mid = int(m["id"])
                if mid in seen or not m.get("replayExists"):
                    continue
                elo = max_match_elo(m)
                if elo >= args.min_elo:
                    queue.append((mid, elo))

            print(f"[{ts}] polled {len(matches)} matches -> {len(queue)} new >= {args.min_elo} Elo", flush=True)
            for mid, elo in queue:
                out_path = args.out_dir / f"{mid}.rrf"
                if out_path.exists():
                    seen.add(mid)
                    continue
                ok, err = download_replay(mid, out_path)
                ts2 = datetime.now().strftime("%H:%M:%S")
                if ok:
                    kb = out_path.stat().st_size / 1024
                    print(f"[{ts2}] downloaded {mid}.rrf (max_elo={elo}, {kb:.0f} KB)", flush=True)
                    seen.add(mid)
                    with args.state.open("a", encoding="utf-8") as sf:
                        sf.write(f"{mid}\n")
                else:
                    print(f"[{ts2}] failed {mid}.rrf (max_elo={elo}): {err}", flush=True)
                time.sleep(args.interval)

            if args.once:
                break
            if not queue:
                time.sleep(args.poll)
    except KeyboardInterrupt:
        print("\n[fetch_live] stopped cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
