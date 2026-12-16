#!/usr/bin/env python
"""Write the open-set protocols to data/protocol/{name}/ (SPEC 7, S2).

Builds both run-split protocols of section 7.2: 'grouped' (random seed-group probes,
development) and 'temporal' (newest 25% probes, final report). Each directory gets
players.parquet, runs.parquet and protocol.json (with the O2 enrollment plan).
Prints per-role player/run counts per fold plus target and stranger query counts.

    python scripts/03_make_protocol.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.data.protocol import make_protocol, write_protocol  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.parquet")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "protocol")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    min_runs = int(cfg.get("min_runs", 20))
    manifest = pd.read_parquet(args.manifest)
    mhash = manifest_hash(args.manifest)
    print(f"manifest: {len(manifest)} runs, {manifest.player_pseudo_id.nunique()} players, "
          f"sha256 {mhash[:16]}..., min_runs={min_runs}, K={args.k}, seed={args.seed}")

    for protocol in ("grouped", "temporal"):
        res = make_protocol(manifest, protocol=protocol, min_runs=min_runs, k=args.k,
                            seed=args.seed, manifest_hash=mhash)
        write_protocol(res, args.out / protocol, overwrite=args.overwrite)
        players, runs = res["players"], res["runs"]
        print(f"\n=== {protocol} -> {args.out / protocol} ===")
        for fold in range(args.k):
            p = players[players.fold == fold].role.value_counts().to_dict()
            r = runs[runs.fold == fold].role.value_counts().to_dict()
            print(f"fold {fold}: players {p} | runs {r}")
            # O1 queries: probes of known players (targets) and runs of strangers
            known = set(players[(players.fold == fold) &
                                (players.role == "known")].player_pseudo_id)
            tu = set(players[(players.fold == fold) &
                             (players.role == "test_unknown")].player_pseudo_id)
            probes = runs[(runs.fold == fold) & (runs.role == "probe")]
            n_targets = int(probes.run_id.nunique())
            strangers = runs[(runs.fold == fold) & (runs.role == "query")]
            n_stranger = int(strangers.run_id.nunique())
            print(f"        queries: targets(probe)={n_targets}, stranger runs={n_stranger}, "
                  f"test_unknown players={len(tu)}, known players={len(known)}")
        demoted = res["sidecar"]["demoted_known_to_casual"]
        if demoted:
            print(f"  demoted known->casual (fewer than 3 probes): {len(demoted)} player-folds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
