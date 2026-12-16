"""Run/player embedding cache for a trained checkpoint.

`build_embeddings` embeds every usable manifest run through best.pt once and stores
  runs/<ckpt>/run_embeddings.parquet  (run_id, player_pseudo_id, emb[64])
  runs/<ckpt>/player_embeddings.parquet (player_pseudo_id, emb[64], n_runs)
Player embedding = re-normalized mean of the player's run embeddings (same recipe as
gallery centroids and multi-run queries in the spec).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.dataset import RobustScaler, WindowDataset  # noqa: E402
from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.eval.openset import l2_normalize  # noqa: E402
from mcsrfp.models import AAMHead, m1_small  # noqa: E402

USABLE = {"ok", "quit", "no_timeline"}


def build_embeddings(ckpt_path: Path, manifest_path: Path,
                     tensors_root: Path, *, device: str | None = None,
                     batch: int = 128) -> tuple[pd.DataFrame, pd.DataFrame]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = m1_small().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    scaler = RobustScaler()
    scaler.median_, scaler.iqr_ = ckpt["scaler_med"], ckpt["scaler_iqr"]

    manifest = pd.read_parquet(manifest_path)
    usable = manifest[manifest.quality_flag.isin(USABLE)]
    tensors = tensors_root / manifest_hash(manifest_path)[:12]

    rows = []
    with torch.no_grad():
        for r in usable.itertuples():
            npz = tensors / f"{r.run_id}.npz"
            if not npz.exists():
                continue
            with np.load(npz) as z:
                cont, cat, mask = z["cont"], z["cat"], z["mask"]
            Xs, Cs = [], []
            for s in range(0, len(cont) - 1200 + 1, 600):
                if mask[s:s + 1200].mean() <= 0.30:
                    Xs.append(scaler.transform(cont[s:s + 1200]))
                    Cs.append(WindowDataset.remap_cat(cat[s:s + 1200]))
            if not Xs:
                continue
            embs = []
            for i in range(0, len(Xs), batch):
                X = torch.from_numpy(np.stack(Xs[i:i + batch])).float().to(device)
                C = torch.from_numpy(np.stack(Cs[i:i + batch])).long().to(device)
                embs.append(model(X, C))
            e = Fn.normalize(torch.cat(embs).mean(0), dim=0).cpu().numpy()
            rows.append({"run_id": r.run_id, "player_pseudo_id": r.player_pseudo_id,
                         "emb": e})
    run_df = pd.DataFrame(rows)
    E = l2_normalize(np.stack(run_df.emb.to_numpy()))
    run_df["emb"] = list(E)

    prows = []
    for pid, g in run_df.groupby("player_pseudo_id"):
        emb = l2_normalize(np.stack(g.emb.to_numpy()).mean(0))
        prows.append({"player_pseudo_id": pid, "emb": emb, "n_runs": len(g)})
    player_df = pd.DataFrame(prows)

    out_dir = ckpt_path.parent
    run_df.to_parquet(out_dir / "run_embeddings.parquet")
    player_df.to_parquet(out_dir / "player_embeddings.parquet")
    return run_df, player_df
