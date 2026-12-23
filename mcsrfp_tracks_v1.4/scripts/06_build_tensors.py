"""Build the per-run float16 tensor cache (SPEC 8.3, S4).

data/tensors/<manifest_hash12>/<run_id>.npz for every usable manifest run.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.manifest import manifest_hash, select_stratified_runs  # noqa: E402
from mcsrfp.features.tensorize import tensorize_run, write_tensor  # noqa: E402
from mcsrfp.tracks import load_track  # noqa: E402

USABLE = {"ok", "quit", "no_timeline"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.parquet")
    ap.add_argument("--features-cfg", type=Path, default=ROOT / "configs" / "features.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "tensors")
    ap.add_argument("--max-runs-per-player", type=int, default=0,
                    help="cap tensorized runs per player (time-stratified old/mid/recent; 0 = unlimited)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.features_cfg.read_text())
    mcfg = {**cfg.get("camera_mask", {}), **cfg.get("speed_mask", {}),
            "snap_mask": cfg.get("snap_mask", True)}
    manifest = pd.read_parquet(args.manifest)
    out_dir = args.out / manifest_hash(args.manifest)[:12]
    out_dir.mkdir(parents=True, exist_ok=True)

    usable = manifest[manifest.quality_flag.isin(USABLE)]
    if args.max_runs_per_player > 0:
        before = len(usable)
        usable = select_stratified_runs(usable, args.max_runs_per_player)
        print(f"capped runs/player={args.max_runs_per_player}: {before} -> {len(usable)} runs", flush=True)
    n_done, failed, t0 = 0, [], time.time()
    for r in usable.itertuples():
        out = out_dir / f"{r.run_id}.npz"
        if out.exists():
            n_done += 1
            continue
        try:
            arrays, events, _ = load_track(ROOT / "data" / r.path)
            write_tensor(out, *tensorize_run(arrays, events, **mcfg))
            n_done += 1
        except Exception as e:  # noqa: BLE001
            failed.append((r.run_id, str(e)))
        if n_done % 500 == 0:
            print(f"{n_done}/{len(usable)} ({time.time() - t0:.0f}s)")
    print(f"tensors: {n_done} runs -> {out_dir}  failed: {len(failed)}")
    for rid, err in failed[:10]:
        print(f"  {rid}: {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
