"""Pack pseudonymized dataset artifacts into a single .tar archive for Google Colab.

Includes ONLY:
  - data/manifest.parquet
  - data/protocol/
  - data/tensors/<current_manifest_hash12>/
  - data/features_v0.parquet (if present and not disabled)

Never includes data/private/, data/tracks/, or stale tensor caches.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.manifest import manifest_hash, select_stratified_runs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="Output .tar path (default: data_<hash>.tar)")
    ap.add_argument("--no-features", action="store_true", help="Skip data/features_v0.parquet")
    ap.add_argument("--max-runs-per-player", type=int, default=0,
                    help="only pack up to N time-stratified tensors per player (0 = all)")
    args = ap.parse_args()

    m_path = ROOT / "data" / "manifest.parquet"
    if not m_path.exists():
        raise SystemExit(f"Missing {m_path}. Run `mcsrfp update` first.")

    m_hash = manifest_hash(m_path)[:12]
    tensors_dir = ROOT / "data" / "tensors" / m_hash
    proto_dir = ROOT / "data" / "protocol"
    if not tensors_dir.exists():
        raise SystemExit(f"Missing tensor cache {tensors_dir}. Run `mcsrfp update` first.")
    if not proto_dir.exists():
        raise SystemExit(f"Missing protocol directory {proto_dir}. Run `mcsrfp update` first.")

    # Sanity-check that grouped protocol matches current manifest
    gp = proto_dir / "grouped" / "protocol.json"
    if gp.exists():
        p_hash = json.loads(gp.read_text()).get("manifest_sha256", "")[:12]
        if p_hash and p_hash != m_hash:
            print(f"WARNING: protocol manifest hash ({p_hash}) != manifest.parquet ({m_hash})!")

    out_path = Path(args.out) if args.out else ROOT / f"data_{m_hash}.tar"
    items: list[Path] = [m_path, proto_dir, tensors_dir]
    feats = ROOT / "data" / "features_v0.parquet"
    if not args.no_features and feats.exists():
        items.append(feats)

    allowed_rids: set[str] | None = None
    if args.max_runs_per_player > 0:
        import pandas as pd
        m_df = pd.read_parquet(m_path)
        kept_df = select_stratified_runs(m_df, args.max_runs_per_player)
        allowed_rids = set(kept_df["run_id"])
        print(f"Capping packed tensors to {args.max_runs_per_player}/player: {len(m_df)} -> {len(allowed_rids)} runs")

    print(f"Packing manifest={m_hash} -> {out_path} ...")
    n_files = 0
    with tarfile.open(out_path, "w") as tf:
        for item in items:
            if item.is_file():
                arc = item.relative_to(ROOT).as_posix()
                tf.add(item, arcname=arc)
                n_files += 1
            else:
                for sub in sorted(item.rglob("*")):
                    if sub.is_file():
                        if allowed_rids is not None and item == tensors_dir and sub.stem not in allowed_rids:
                            continue
                        arc = sub.relative_to(ROOT).as_posix()
                        tf.add(sub, arcname=arc)
                        n_files += 1

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Done: {n_files} files, {size_mb:.1f} MB -> {out_path}")
    print("Upload this .tar file to Google Drive (e.g. MyDrive/mcsrfp/).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
