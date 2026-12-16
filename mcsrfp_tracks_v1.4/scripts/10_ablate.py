"""S6: Ablation study and test-time controls (SPEC 9.2, 9.3, 10).

Modes:
  --mode perturb : test-time zero & shuffle perturbation per signal group + controls
                   (no_setup, setup_only, shuffle_time, sens_scale_test) on a trained ckpt.
  --mode icc     : feature-level ICC and ANOVA F-value ranking on features_v0.parquet.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.dataset import RobustScaler, WindowDataset  # noqa: E402
from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.eval.ablate import (  # noqa: E402
    SIGNAL_GROUPS,
    ablation_verdict,
    apply_channel_mask,
    apply_control_transform,
    feature_icc_anova,
    group_n_channels,
)
from mcsrfp.eval.embed_eval import evaluate_o1_embeddings  # noqa: E402
from mcsrfp.models import m1_small  # noqa: E402


def _embed_with_transform(
    model,
    cache: dict,
    rids: list[str],
    scaler: RobustScaler,
    device: torch.device,
    transform_fn=None,
    batch: int = 256,
) -> tuple[list[str], np.ndarray]:
    model.eval()
    kept, embs = [], []
    with torch.no_grad():
        for rid in rids:
            if rid not in cache:
                continue
            cont, cat, mask = cache[rid]
            vecs = []
            for s in range(0, len(cont) - 1200 + 1, 600):
                if mask[s:s + 1200].mean() > 0.30:
                    continue
                c_win = scaler.transform(cont[s:s + 1200])
                k_win = WindowDataset.remap_cat(cat[s:s + 1200])
                if transform_fn is not None:
                    c_win, k_win = transform_fn(c_win, k_win)
                vecs.append((c_win, k_win))
            if not vecs:
                continue
            es = []
            for i in range(0, len(vecs), batch):
                X = torch.from_numpy(np.stack([v[0] for v in vecs[i:i + batch]])).float().to(device)
                C = torch.from_numpy(np.stack([v[1] for v in vecs[i:i + batch]])).long().to(device)
                es.append(model(X, C))
            kept.append(rid)
            embs.append(Fn.normalize(torch.cat(es).mean(0), dim=0).cpu().numpy())
    if not embs:
        return [], np.empty((0, 64), dtype=np.float32)
    return kept, np.stack(embs)


def run_perturb(args) -> int:
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    ckpt_path = Path(args.ckpt) if Path(args.ckpt).is_absolute() else ROOT / args.ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    m_path = ROOT / args.manifest
    m_hash = manifest_hash(m_path)
    tensors_dir = ROOT / "data" / "tensors" / m_hash[:12]
    manifest = pd.read_parquet(m_path)
    m = manifest.set_index("run_id")
    players = pd.read_parquet(ROOT / args.protocol / "players.parquet")
    runs = pd.read_parquet(ROOT / args.protocol / "runs.parquet")
    pf = players[players.fold == args.fold].set_index("player_pseudo_id")
    rf = runs[runs.fold == args.fold]

    known = set(pf.index[pf.role == "known"])
    if set(ckpt["players"]) != known:
        raise ValueError(
            f"Checkpoint players ({len(ckpt['players'])}) != fold {args.fold} known ({len(known)})"
        )

    def _role_of(rid: str) -> str:
        p = m.loc[rid, "player_pseudo_id"]
        return pf.loc[p, "role"] if p in pf.index else "casual"

    gal_ids = [r for r in rf[rf.role.isin(["train", "val"])].run_id
               if m.loc[r, "player_pseudo_id"] in known]
    probe_ids = [r for r in rf[rf.role == "probe"].run_id
                 if m.loc[r, "player_pseudo_id"] in known]
    query_ids = list(rf[rf.role == "query"].run_id)
    val_unk_ids = [r for r in query_ids if _role_of(r) == "val_unknown"]
    test_unk_ids = [r for r in query_ids if _role_of(r) == "test_unknown"]

    all_ids = list(dict.fromkeys(gal_ids + probe_ids + val_unk_ids + test_unk_ids))
    cache = {}
    for rid in all_ids:
        p = tensors_dir / f"{rid}.npz"
        if p.exists():
            d = np.load(p)
            cache[rid] = (d["cont"], d["cat"], d["mask"])

    scaler = RobustScaler()
    scaler.median_ = ckpt["scaler_med"]
    scaler.iqr_ = ckpt["scaler_iqr"]
    device = torch.device(args.device)
    model = m1_small().to(device)
    model.load_state_dict(ckpt["model"])

    # Gallery is always unperturbed (test-time perturbation acts on queries, SPEC 9.2 #2)
    g_kept, g_emb = _embed_with_transform(model, cache, gal_ids, scaler, device)
    g_pids = m.loc[g_kept, "player_pseudo_id"].to_numpy()

    def _eval_arm(name: str, fn):
        p_kept, p_emb = _embed_with_transform(model, cache, probe_ids, scaler, device, fn)
        _, vu_emb = _embed_with_transform(model, cache, val_unk_ids, scaler, device, fn)
        _, tu_emb = _embed_with_transform(model, cache, test_unk_ids, scaler, device, fn)
        res = evaluate_o1_embeddings(
            g_emb, g_pids, p_emb, m.loc[p_kept, "player_pseudo_id"].to_numpy(),
            vu_emb, tu_emb, n_boot=args.n_boot, seed=42,
        )
        print(f"arm {name}: r1={res['rank1']:.4f} eer={res['eer_strangers']:.4f} dir1={res['dir1']:.4f}",
              flush=True)
        return res

    results = {"controls": {}, "groups_zero": {}, "groups_shuffle": {}}
    rng = np.random.default_rng(42)
    for arm in cfg["test_time_controls"]:
        results["controls"][arm] = _eval_arm(
            arm, lambda c, k, a=arm: apply_control_transform(c, k, a, rng=rng)
        )

    base = results["controls"]["full"]
    for g in cfg["groups"]:
        results["groups_zero"][g] = _eval_arm(
            f"drop_zero_{g}", lambda c, k, grp=g: apply_channel_mask(c, k, drop_groups=[grp], mode="zero")
        )
        results["groups_shuffle"][g] = _eval_arm(
            f"drop_shuffle_{g}",
            lambda c, k, grp=g: apply_channel_mask(c, k, drop_groups=[grp], mode="shuffle", rng=rng),
        )

    out_dir = Path(args.out) if args.out else ROOT / "runs" / f"{date.today()}-s6-perturb-f{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# S6 Test-time Perturbation & Controls Report",
        "",
        f"- date: {date.today()}  fold: {args.fold}  manifest: `{m_hash[:12]}`  ckpt: `{ckpt_path.parent.name}`",
        "",
        "## Group perturbation (query-time zero / shuffle)",
        "",
        "| group | channels | dDIR@1% (zero) | dEER (zero) | dDIR@1% (shuffle) | dEER (shuffle) |",
        "|---|---|---|---|---|---|",
    ]
    for g in cfg["groups"]:
        rz, rs = results["groups_zero"][g], results["groups_shuffle"][g]
        lines.append(
            f"| {g} | {group_n_channels(g)} "
            f"| {rz['dir1'] - base['dir1']:+.4f} | {rz['eer_strangers'] - base['eer_strangers']:+.4f} "
            f"| {rs['dir1'] - base['dir1']:+.4f} | {rs['eer_strangers'] - base['eer_strangers']:+.4f} |"
        )

    lines += [
        "",
        "## Controls (SPEC 9.3)",
        "",
        "| arm | rank-1 | EER strangers | DIR@1%FAR | DIR@0.1%FAR |",
        "|---|---|---|---|---|",
    ]
    for arm, r in results["controls"].items():
        lines.append(
            f"| {arm} | {r['rank1']:.4f} | {r['eer_strangers']:.4f} | {r['dir1']:.4f} | {r['dir01']:.4f} |"
        )

    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(report)
    return 0


def run_icc(args) -> int:
    manifest = pd.read_parquet(ROOT / args.manifest).set_index("run_id")
    feats = pd.read_parquet(ROOT / args.features)
    runs = pd.read_parquet(ROOT / args.protocol / "runs.parquet")
    tr_ids = [r for r in runs[(runs.fold == args.fold) & (runs.role == "train")].run_id
              if r in feats.index]
    cols = [c for c in feats.columns if c != "run_id"]
    X = feats.loc[tr_ids, cols].to_numpy(dtype=float)
    y = manifest.loc[tr_ids, "player_pseudo_id"].to_numpy()
    df = feature_icc_anova(X, y, cols)

    out_dir = Path(args.out) if args.out else ROOT / "runs" / f"{date.today()}-s6-icc-f{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "icc_anova.csv", index=False)

    lines = [
        "# S6 Feature-level ICC & ANOVA F-value Ranking",
        "",
        f"- fold: {args.fold}  train_runs: {len(tr_ids)}  features: {len(cols)}",
        "",
        "## Top 20",
        "",
        df.head(20).to_markdown(index=False),
        "",
        "## Bottom 20",
        "",
        df.tail(20).to_markdown(index=False),
    ]
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["perturb", "icc"], required=True)
    ap.add_argument("--ckpt", default=None, help="Required for --mode perturb")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--config", default="configs/ablation/s6_budget.yaml")
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--features", default="data/features_v0.parquet")
    ap.add_argument("--protocol", default="data/protocol/grouped")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mode == "perturb":
        if not args.ckpt:
            ap.error("--ckpt is required for --mode perturb")
        return run_perturb(args)
    return run_icc(args)


if __name__ == "__main__":
    raise SystemExit(main())
