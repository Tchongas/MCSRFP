#!/usr/bin/env python
"""Build data/manifest.parquet and data/private/truth_table.parquet (SPEC 4.3, S1).

Prints histograms of active ticks, AFK share and quit-tail length plus the number of runs
each CANDIDATE threshold would remove. It does NOT choose thresholds -- the author does
(SPEC section 11). No UUID or nickname is printed or written outside data/private/.

    python scripts/02_build_manifest.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from mcsrfp.data.anonymize import load_or_create_salt  # noqa: E402
from mcsrfp.data.manifest import build_manifest, manifest_hash  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, default=ROOT / "data" / "tracks")
    ap.add_argument("--log", type=Path, default=None, help="default: <tracks>/build_log.jsonl")
    ap.add_argument("--index", type=Path, default=ROOT.parent / "TCC" / "data" / "tcc.sqlite3")
    ap.add_argument("--private", type=Path, default=ROOT / "data" / "private")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "manifest.parquet")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml",
                    help="quality thresholds: min_active_ticks, max_afk_share, keep_quit_runs")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    log = args.log or args.tracks / "build_log.jsonl"
    truth_path = args.private / "truth_table.parquet"
    outputs = [args.out, truth_path]
    if not args.overwrite:
        for p in outputs:
            if p.exists():
                ap.error(f"{p} already exists; pass --overwrite to rebuild")
    salt = load_or_create_salt(args.private)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    thresholds = {k: cfg.get(k) for k in ("min_active_ticks", "max_afk_share", "keep_quit_runs")}

    manifest, truth, report = build_manifest(args.tracks, log, args.index, salt=salt,
                                             thresholds=thresholds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(args.out, index=False)
    truth.to_parquet(truth_path, index=False)

    print("manifest:", args.out)
    print("truth table (PRIVATE):", truth_path)
    for name, lines in report.pop("histograms").items():
        print(f"\n{name}:")
        print("\n".join(lines))
    report["manifest_sha256"] = manifest_hash(args.out)
    print("\n" + json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
