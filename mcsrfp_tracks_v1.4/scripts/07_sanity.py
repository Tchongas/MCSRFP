"""S5a sanity checks (SPEC 9.5): overfit test and random-labels test.

1. Overfit: 64 windows from 8 players' real training runs, M1-tiny, no augmentation.
   Training accuracy should reach ~100% within 300 steps; if not, model/loss is broken.
2. Random-labels: M1-tiny trained briefly on fold-0 train crops with shuffled labels;
   EER (known val as targets, val_unknown as strangers) must stay near 50%. A short
   CPU run — a full M1-small training run is S5b — so this detects egregious leaks only.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.dataset import RobustScaler, WindowDataset  # noqa: E402
from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.eval.openset import eer, gallery_centroids, cosine_scores  # noqa: E402
from mcsrfp.models import AAMHead, m1_tiny  # noqa: E402

USABLE = {"ok", "quit", "no_timeline"}


def _fixed_windows(ds: WindowDataset, rid: str):
    cont, cat, mask = ds.cache[rid]
    out = []
    for s in range(0, len(cont) - ds.window + 1, ds.hop):
        if mask[s:s + ds.window].mean() <= ds.max_masked_frac:
            out.append((s, cont[s:s + ds.window], cat[s:s + ds.window]))
    return out


def embed_runs(model, ds, rids, scaler, batch=64):
    model.eval()
    embs = {}
    with torch.no_grad():
        for rid in rids:
            if rid not in ds.cache:
                continue
            ws = _fixed_windows(ds, rid)
            if not ws:
                continue
            vecs = []
            for i in range(0, len(ws), batch):
                cont = torch.from_numpy(np.stack([scaler.transform(w[1]) for w in ws[i:i + batch]])).float()
                cat = torch.from_numpy(np.stack([WindowDataset.remap_cat(w[2]) for w in ws[i:i + batch]])).long()
                vecs.append(model(cont, cat))
            e = torch.cat(vecs).mean(0)
            embs[rid] = Fn.normalize(e, dim=0).numpy()
    return embs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overfit-steps", type=int, default=300)
    ap.add_argument("--randsteps", type=int, default=200)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(0)
    tensors = ROOT / "data" / "tensors" / manifest_hash(ROOT / "data" / "manifest.parquet")[:12]
    manifest = pd.read_parquet(ROOT / "data" / "manifest.parquet")
    m = manifest.set_index("run_id")
    players = pd.read_parquet(ROOT / "data/protocol/grouped/players.parquet")
    runs = pd.read_parquet(ROOT / "data/protocol/grouped/runs.parquet")
    k = args.fold
    known = set(players[(players.fold == k) & (players.role == "known")].player_pseudo_id)
    val_unk = set(players[(players.fold == k) & (players.role == "val_unknown")].player_pseudo_id)
    rf = runs[runs.fold == k]
    train_rows = [{"run_id": r, "player_pseudo_id": m.loc[r, "player_pseudo_id"]}
                  for r in rf[rf.role == "train"].run_id
                  if m.loc[r, "player_pseudo_id"] in known]
    ds = WindowDataset(train_rows, tensors, mode="train", seed=0)
    scaler = RobustScaler().fit(
        [ds.cache[r][0] for p in ds.players for r in ds.runs[p]],
        [ds.cache[r][2] for p in ds.players for r in ds.runs[p]])
    ds.scaler = scaler
    print(f"fold {k}: {len(ds.players)} known players, {len(ds.cache)} train runs, "
          f"{len(ds)} crops/epoch")

    # ---------- 1. overfit test ----------
    rng = np.random.default_rng(0)
    eight = rng.choice(ds.players, 8, replace=False).tolist()
    win_pool = [(p, r, s) for p in eight for r in ds.runs[p]
                for (s, _, _) in _fixed_windows(ds, r)]
    picks = rng.choice(len(win_pool), min(64, len(win_pool)), replace=False)
    items, labels = [], []
    for i in picks:
        p, r, s = win_pool[i]
        cont, cat, _ = ds.cache[r]
        items.append((scaler.transform(cont[s:s + 1200]),
                      WindowDataset.remap_cat(cat[s:s + 1200])))
        labels.append(eight.index(p))
    X = torch.from_numpy(np.stack([i[0] for i in items])).float()
    C = torch.from_numpy(np.stack([i[1] for i in items])).long()
    y = torch.tensor(labels)

    model, head = m1_tiny(), AAMHead(64, 8)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-3)
    model.train()
    t0 = time.time()
    for step in range(args.overfit_steps):
        opt.zero_grad()
        loss = Fn.cross_entropy(head(model(X, C), y), y)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == args.overfit_steps - 1:
            acc = (head(model(X, C), y).argmax(1) == y).float().mean().item()
            print(f"overfit step {step}: loss {loss.item():.3f} acc {acc:.3f}")
    print(f"overfit done in {time.time() - t0:.0f}s")

    # ---------- 2. random-labels test ----------
    model, head = m1_tiny(), AAMHead(64, len(ds.players))
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=2e-3)
    perm = np.random.default_rng(1).permutation(len(ds.players))
    model.train()
    step = 0
    t0 = time.time()
    while step < args.randsteps:
        batch_idx = rng.integers(0, len(ds), 64)
        Xb = np.stack([ds[i][0] for i in batch_idx])
        Cb = torch.from_numpy(np.stack([WindowDataset.remap_cat(ds[i][1]) for i in batch_idx])).long()
        yb = torch.tensor([perm[ds[i][2]] for i in batch_idx])
        opt.zero_grad()
        loss = Fn.cross_entropy(head(model(torch.from_numpy(Xb).float(), Cb), yb), yb)
        loss.backward()
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"rand-labels step {step}: loss {loss.item():.3f} ({(time.time()-t0)/step*1000:.0f} ms/step)")
    # EER: known val targets vs val_unknown strangers
    val_ids = [r for r in rf[rf.role == "val"].run_id if m.loc[r, "player_pseudo_id"] in known]
    unk_ids = [r for r in rf[rf.role == "query"].run_id if m.loc[r, "player_pseudo_id"] in val_unk]
    gal_ids = [r for r in rf[rf.role == "train"].run_id if m.loc[r, "player_pseudo_id"] in known]
    eval_rows = [{"run_id": r, "player_pseudo_id": m.loc[r, "player_pseudo_id"]}
                 for r in list(val_ids) + list(unk_ids) + list(gal_ids)]
    ds_eval = WindowDataset(eval_rows, tensors, mode="eval", seed=0, scaler=scaler)
    ge = embed_runs(model, ds_eval, gal_ids, scaler)
    cents = gallery_centroids(np.stack(list(ge.values())),
                              np.array([m.loc[r, "player_pseudo_id"] for r in ge]))
    pids = np.array(sorted(cents))
    Cm = np.stack([cents[p] for p in pids])
    def _eer_part(ids, stranger):
        em = embed_runs(model, ds_eval, ids, scaler)
        if not em:
            return np.empty(0), np.empty(0)
        S = cosine_scores(np.stack(list(em.values())), Cm)
        tp = np.array([m.loc[r, "player_pseudo_id"] for r in em])
        return (S.max(1), tp) if stranger else (S, tp)
    Sval, true_p = _eer_part(val_ids, False)
    own = np.array([np.where(pids == p)[0][0] for p in true_p])
    genuine = Sval[np.arange(len(Sval)), own]
    Str, _ = _eer_part(unk_ids, True)
    e = eer(genuine, Str)
    print(f"random-labels: val EER {e:.3f} on {len(genuine)} targets, {len(Str)} strangers "
          f"(expect ~0.5; <0.4 would suggest leakage)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
