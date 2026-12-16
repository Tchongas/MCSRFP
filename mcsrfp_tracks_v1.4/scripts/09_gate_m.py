"""S5c: Gate M open-set evaluation for M1-small (SPEC 7.3, 9.5, 10).

Evaluates one or more trained M1-small checkpoints (default: 3 seeds) on protocol O1
(grouped probes), calibrates FAR thresholds on val_unknown, scores probe targets and
test_unknown / casual strangers, computes player-bootstrap 95% CIs, compares against
M0 when available, and prints the Gate M verdict from configs/gate_m.yaml.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
from mcsrfp.eval.embed_eval import check_gate_m, evaluate_o1_embeddings  # noqa: E402
from mcsrfp.models import m1_small  # noqa: E402


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _embed_rids(model, cache: dict, rids: list[str], scaler: RobustScaler,
                device: torch.device, batch: int = 256) -> tuple[list[str], np.ndarray]:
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
                vecs.append((scaler.transform(cont[s:s + 1200]),
                             WindowDataset.remap_cat(cat[s:s + 1200])))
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


def eval_checkpoint(
    ckpt_path: Path,
    fold: int,
    manifest: pd.DataFrame,
    players: pd.DataFrame,
    runs: pd.DataFrame,
    tensors_dir: Path,
    device: torch.device,
    *,
    exclude_r1_gt: int | None = None,
    n_boot: int = 1000,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = manifest.set_index("run_id")
    pf = players[players.fold == fold].set_index("player_pseudo_id")
    rf = runs[runs.fold == fold]

    known = set(pf.index[pf.role == "known"])
    ckpt_players = set(ckpt["players"])
    if ckpt_players != known:
        raise ValueError(
            f"Checkpoint {ckpt_path} players ({len(ckpt_players)}) do not match "
            f"fold {fold} known players ({len(known)}) — refusing mismatched/leaky eval."
        )

    def _keep(rid: str) -> bool:
        if exclude_r1_gt is not None and m.loc[rid, "max_regression_ticks"] > exclude_r1_gt:
            return False
        return True

    def _role_of(rid: str) -> str:
        p = m.loc[rid, "player_pseudo_id"]
        return pf.loc[p, "role"] if p in pf.index else "casual"

    gal_ids = [r for r in rf[rf.role.isin(["train", "val"])].run_id
               if m.loc[r, "player_pseudo_id"] in known and _keep(r)]
    probe_ids = [r for r in rf[rf.role == "probe"].run_id
                 if m.loc[r, "player_pseudo_id"] in known and _keep(r)]
    query_ids = [r for r in rf[rf.role == "query"].run_id if _keep(r)]
    val_unk_ids = [r for r in query_ids if _role_of(r) == "val_unknown"]
    test_unk_ids = [r for r in query_ids if _role_of(r) == "test_unknown"]
    casual_ids = [r for r in query_ids if _role_of(r) == "casual"]

    all_ids = list(dict.fromkeys(gal_ids + probe_ids + val_unk_ids + test_unk_ids + casual_ids))
    cache = {}
    for rid in all_ids:
        p = tensors_dir / f"{rid}.npz"
        if p.exists():
            d = np.load(p)
            cache[rid] = (d["cont"], d["cat"], d["mask"])

    scaler = RobustScaler()
    scaler.median_ = ckpt["scaler_med"]
    scaler.iqr_ = ckpt["scaler_iqr"]

    model = m1_small().to(device)
    model.load_state_dict(ckpt["model"])

    g_kept, g_emb = _embed_rids(model, cache, gal_ids, scaler, device)
    p_kept, p_emb = _embed_rids(model, cache, probe_ids, scaler, device)
    _, vu_emb = _embed_rids(model, cache, val_unk_ids, scaler, device)
    _, tu_emb = _embed_rids(model, cache, test_unk_ids, scaler, device)
    _, cas_emb = _embed_rids(model, cache, casual_ids, scaler, device)

    res = evaluate_o1_embeddings(
        g_emb,
        m.loc[g_kept, "player_pseudo_id"].to_numpy(),
        p_emb,
        m.loc[p_kept, "player_pseudo_id"].to_numpy(),
        vu_emb,
        tu_emb,
        cas_emb,
        n_boot=n_boot,
        seed=42,
    )
    res["ckpt"] = str(ckpt_path)
    res["epoch"] = int(ckpt.get("epoch", -1))
    res["val_eer_ckpt"] = float(ckpt.get("val_eer", float("nan")))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="Paths to best.pt checkpoints")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--protocol", default="data/protocol/grouped")
    ap.add_argument("--gate", default="configs/gate_m.yaml")
    ap.add_argument("--m0-results", default=None, help="Optional Gate Q results.json for M0 EER")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gate_cfg = yaml.safe_load((ROOT / args.gate).read_text())
    m_path = ROOT / args.manifest
    m_hash = manifest_hash(m_path)
    tensors_dir = ROOT / "data" / "tensors" / m_hash[:12]
    manifest = pd.read_parquet(m_path)
    players = pd.read_parquet(ROOT / args.protocol / "players.parquet")
    runs = pd.read_parquet(ROOT / args.protocol / "runs.parquet")
    device = torch.device(args.device)

    m0_eer = None
    if args.m0_results:
        m0_data = json.loads(Path(args.m0_results).read_text())
        for f in m0_data.get("full", []):
            if f["fold"] == args.fold:
                m0_eer = float(f["eer"])
                break

    seed_results = []
    seed_results_no_r1 = []
    for cp in args.ckpts:
        p = Path(cp) if Path(cp).is_absolute() else ROOT / cp
        print(f"Evaluating {p} (all runs)...", flush=True)
        seed_results.append(eval_checkpoint(p, args.fold, manifest, players, runs, tensors_dir, device))
        print(f"Evaluating {p} (excluding R1 > 100 ticks)...", flush=True)
        seed_results_no_r1.append(
            eval_checkpoint(p, args.fold, manifest, players, runs, tensors_dir, device, exclude_r1_gt=100)
        )

    passed, checks = check_gate_m(seed_results, gate_cfg, m0_eer=m0_eer)

    out_dir = Path(args.out) if args.out else ROOT / "runs" / f"{date.today()}-gatem-f{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Gate M report — M1-small (protocol O1, grouped)",
        "",
        f"- date: {date.today()}",
        f"- fold: {args.fold}",
        f"- manifest_sha256: `{m_hash[:12]}` ({len(manifest)} runs)",
        f"- git_commit: `{_git_commit()}`",
        f"- verdict: **{'PASS' if passed else 'FAIL'}**",
        "",
        "## Per-seed metrics (all runs)",
        "",
        "| checkpoint | rank-1 (95% CI) | rank-5 | EER strangers (95% CI) | EER pooled | DIR@1%FAR | DIR@0.1%FAR | test_unk FAR@1% | casual FAR@1% |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in seed_results:
        name = Path(r["ckpt"]).parent.name
        lines.append(
            f"| {name} | {r['rank1']:.4f} ({r['rank1_ci'][1]:.3f}–{r['rank1_ci'][2]:.3f}) "
            f"| {r['rank5']:.4f} "
            f"| {r['eer_strangers']:.4f} ({r['eer_strangers_ci'][1]:.3f}–{r['eer_strangers_ci'][2]:.3f}) "
            f"| {r['eer_pooled']:.4f} | {r['dir1']:.4f} | {r['dir01']:.4f} "
            f"| {r['stranger_far1']:.4f} | {r['casual_far1']:.4f} |"
        )

    lines += [
        "",
        "## Per-seed metrics (excluding R1 > 100 ticks)",
        "",
        "| checkpoint | rank-1 | EER strangers | EER pooled | DIR@1%FAR | DIR@0.1%FAR |",
        "|---|---|---|---|---|---|",
    ]
    for r in seed_results_no_r1:
        name = Path(r["ckpt"]).parent.name
        lines.append(
            f"| {name} | {r['rank1']:.4f} | {r['eer_strangers']:.4f} "
            f"| {r['eer_pooled']:.4f} | {r['dir1']:.4f} | {r['dir01']:.4f} |"
        )

    lines += ["", "## Gate M checks", ""]
    for name, ok, detail in checks:
        lines.append(f"- [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    report_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report_text, encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "date": str(date.today()),
                "fold": args.fold,
                "manifest_sha256": m_hash,
                "git_commit": _git_commit(),
                "passed": passed,
                "checks": checks,
                "m0_eer": m0_eer,
                "all_runs": seed_results,
                "no_r1_gt_100": seed_results_no_r1,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(report_text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
