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
    ALL_CHANNELS,
    SIGNAL_GROUPS,
    ablation_verdict,
    apply_channel_mask,
    apply_control_transform,
    apply_single_channel_mask,
    channel_group,
    feature_icc_anova,
    group_n_channels,
)
from mcsrfp.eval.embed_eval import evaluate_o1_embeddings, fast_embed_runs  # noqa: E402
from mcsrfp.models import m1_small  # noqa: E402


def _load_query_cache(tensors_dir: Path, rids: list[str]) -> dict:
    """Preload only query runs (probe + val_unk + test_unk) once in RAM (~1.5-2.5 GB)
    so multi-arm perturbations never re-read .npz files from disk."""
    cache = {}
    for rid in dict.fromkeys(rids):
        p = tensors_dir / f"{rid}.npz"
        if p.exists():
            d = np.load(p)
            cache[rid] = (d["cont"], d["cat"], d["mask"])
    return cache


def _embed_with_transform(
    model,
    tensors_dir: Path,
    rids: list[str],
    scaler: RobustScaler,
    device: torch.device,
    transform_fn=None,
    batch: int = 512,
    cache: dict | None = None,
) -> tuple[list[str], np.ndarray]:
    embs, _ = fast_embed_runs(
        model, tensors_dir, rids, scaler, device,
        batch=batch, transform_fn=transform_fn, cache=cache,
    )
    kept = [r for r in rids if r in embs]
    if not kept:
        return [], np.empty((0, 64), dtype=np.float32)
    return kept, np.stack([embs[r] for r in kept])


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

    scaler = RobustScaler()
    scaler.median_ = ckpt["scaler_med"]
    scaler.iqr_ = ckpt["scaler_iqr"]
    device = torch.device(args.device)
    model = m1_small().to(device)
    model.load_state_dict(ckpt["model"])

    print(f"\n=== [10_ablate | perturb] fold={args.fold} | ckpt={ckpt_path.parent.name} ===", flush=True)
    # Gallery is always unperturbed (test-time perturbation acts on queries, SPEC 9.2 #2)
    g_kept, g_emb = _embed_with_transform(model, tensors_dir, gal_ids, scaler, device)
    g_pids = m.loc[g_kept, "player_pseudo_id"].to_numpy()
    q_cache = _load_query_cache(tensors_dir, probe_ids + val_unk_ids + test_unk_ids)
    print(f"  cached {len(q_cache)} query runs in RAM for fast multi-arm perturbation", flush=True)
    total_arms = len(cfg["test_time_controls"]) + 2 * len(cfg["groups"])
    arm_i = [0]

    def _eval_arm(name: str, fn):
        arm_i[0] += 1
        p_kept, p_emb = _embed_with_transform(model, tensors_dir, probe_ids, scaler, device, fn, cache=q_cache)
        _, vu_emb = _embed_with_transform(model, tensors_dir, val_unk_ids, scaler, device, fn, cache=q_cache)
        _, tu_emb = _embed_with_transform(model, tensors_dir, test_unk_ids, scaler, device, fn, cache=q_cache)
        res = evaluate_o1_embeddings(
            g_emb, g_pids, p_emb, m.loc[p_kept, "player_pseudo_id"].to_numpy(),
            vu_emb, tu_emb, n_boot=args.n_boot, seed=42,
        )
        print(f"  [{arm_i[0]:2d}/{total_arms}] {name:24s} | r1={res['rank1']*100:5.1f}% | "
              f"EER={res['eer_strangers']*100:5.2f}% | DIR@1%={res['dir1']*100:5.1f}%",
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


def run_channels(args) -> int:
    """Per-channel (23 individual mechanics) drop-one & only-one perturbation report."""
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

    scaler = RobustScaler()
    scaler.median_ = ckpt["scaler_med"]
    scaler.iqr_ = ckpt["scaler_iqr"]
    device = torch.device(args.device)
    model = m1_small().to(device)
    model.load_state_dict(ckpt["model"])

    g_kept, g_emb = _embed_with_transform(model, tensors_dir, gal_ids, scaler, device)
    g_pids = m.loc[g_kept, "player_pseudo_id"].to_numpy()
    q_cache = _load_query_cache(tensors_dir, probe_ids + val_unk_ids + test_unk_ids)
    print(f"  cached {len(q_cache)} query runs in RAM for fast 23-channel sweep", flush=True)

    def _eval(fn=None):
        p_kept, p_emb = _embed_with_transform(model, tensors_dir, probe_ids, scaler, device, fn, cache=q_cache)
        _, vu_emb = _embed_with_transform(model, tensors_dir, val_unk_ids, scaler, device, fn, cache=q_cache)
        _, tu_emb = _embed_with_transform(model, tensors_dir, test_unk_ids, scaler, device, fn, cache=q_cache)
        return evaluate_o1_embeddings(
            g_emb, g_pids, p_emb, m.loc[p_kept, "player_pseudo_id"].to_numpy(),
            vu_emb, tu_emb, n_boot=args.n_boot, seed=42,
        )

    print(f"\n=== [10_ablate | channels] 23 individual mechanics | fold={args.fold} | ckpt={ckpt_path.parent.name} ===",
          flush=True)
    base = _eval(None)
    print(f"  baseline: r1={base['rank1']*100:5.1f}% | EER={base['eer_strangers']*100:5.2f}% | DIR@1%={base['dir1']*100:5.1f}%",
          flush=True)
    rng = np.random.default_rng(42)
    rows = []
    for idx, ch in enumerate(ALL_CHANNELS, 1):
        r_dz = _eval(lambda c, k, ch_=ch: apply_single_channel_mask(c, k, ch_, keep_only=False, mode="zero"))
        r_ds = _eval(lambda c, k, ch_=ch: apply_single_channel_mask(c, k, ch_, keep_only=False, mode="shuffle", rng=rng))
        r_only = _eval(lambda c, k, ch_=ch: apply_single_channel_mask(c, k, ch_, keep_only=True, mode="zero"))
        row = {
            "channel": ch,
            "group": channel_group(ch),
            "only_rank1": r_only["rank1"],
            "only_eer": r_only["eer_strangers"],
            "only_dir1": r_only["dir1"],
            "drop_zero_dDIR": r_dz["dir1"] - base["dir1"],
            "drop_zero_dEER": r_dz["eer_strangers"] - base["eer_strangers"],
            "drop_shuf_dDIR": r_ds["dir1"] - base["dir1"],
            "drop_shuf_dEER": r_ds["eer_strangers"] - base["eer_strangers"],
        }
        print(f"  [{idx:2d}/{len(ALL_CHANNELS)}] {ch:16s} ({row['group']:12s}) | "
              f"only_r1={row['only_rank1']*100:5.1f}% | "
              f"dEER_zero={row['drop_zero_dEER']*100:+6.2f}% | dEER_shuf={row['drop_shuf_dEER']*100:+6.2f}%",
              flush=True)
        rows.append(row)

    rows.sort(key=lambda r: r["drop_zero_dEER"], reverse=True)
    out_dir = Path(args.out) if args.out else ROOT / "runs" / f"{date.today()}-s6-channels-f{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# S6 Per-Channel Ablation Report (23 Individual Mechanics)",
        "",
        f"- date: {date.today()}  fold: {args.fold}  manifest: `{m_hash[:12]}`  ckpt: `{ckpt_path.parent.name}`",
        f"- full baseline: rank-1={base['rank1']:.4f}, EER={base['eer_strangers']:.4f}, DIR@1%={base['dir1']:.4f}",
        "",
        "| channel | group | only rank-1 | only EER | only DIR@1% | drop-zero dDIR | drop-zero dEER | drop-shuf dDIR | drop-shuf dEER |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['channel']}` | {r['group']} | {r['only_rank1']:.4f} | {r['only_eer']:.4f} | {r['only_dir1']:.4f} "
            f"| {r['drop_zero_dDIR']:+.4f} | {r['drop_zero_dEER']:+.4f} "
            f"| {r['drop_shuf_dDIR']:+.4f} | {r['drop_shuf_dEER']:+.4f} |"
        )
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps({"base": base, "channels": rows}, indent=2), encoding="utf-8")
    print(report)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["perturb", "channels", "icc"], required=True)
    ap.add_argument("--ckpt", default=None, help="Required for --mode perturb / channels")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--config", default="configs/ablation/s6_budget.yaml")
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--features", default="data/features_v0.parquet")
    ap.add_argument("--protocol", default="data/protocol/grouped")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mode in ("perturb", "channels") and not args.ckpt:
        ap.error(f"--ckpt is required for --mode {args.mode}")
    if args.mode == "perturb":
        return run_perturb(args)
    if args.mode == "channels":
        return run_channels(args)
    return run_icc(args)


if __name__ == "__main__":
    raise SystemExit(main())
