"""Compute hand-crafted features v0 for every usable run (SPEC 8.2, S3).

One row per run -> data/features_v0.parquet (run_id + feature columns). Masking follows
configs/features.yaml; usable = quality_flag in {ok, quit, no_timeline} (same as S1/S2).
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.features import compute_run_features  # noqa: E402
from mcsrfp.tracks import load_track

USABLE = {"ok", "quit", "no_timeline"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--features-cfg", default="configs/features.yaml")
    ap.add_argument("--out", default="data/features_v0.parquet")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load((root / args.features_cfg).read_text())
    manifest = pd.read_parquet(root / args.manifest)
    usable = manifest[manifest.quality_flag.isin(USABLE)]

    rows, failed = [], []
    t0 = time.time()
    for i, r in enumerate(usable.itertuples()):
        npz = root / "data" / r.path
        try:
            arrays, events, _meta = load_track(npz)
            mcfg = {**cfg.get("camera_mask", {}), **cfg.get("speed_mask", {}),
                    "snap_mask": cfg.get("snap_mask", True)}
            feats = compute_run_features(arrays, events, **mcfg)
        except Exception as e:  # noqa: BLE001 - record and continue; count reported
            failed.append((r.run_id, str(e)))
            continue
        feats["run_id"] = r.run_id
        rows.append(feats)
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(usable)} ({(time.time() - t0) / (i + 1) * 1000:.0f} ms/run)")

    df = pd.DataFrame(rows).set_index("run_id")
    out = root / args.out
    df.to_parquet(out)
    print(f"features: {df.shape[0]} runs x {df.shape[1]} features -> {args.out}")
    if failed:
        print(f"FAILED: {len(failed)} runs")
        for rid, err in failed[:10]:
            print(f"  {rid}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
