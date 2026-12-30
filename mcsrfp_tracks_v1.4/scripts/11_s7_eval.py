"""S7: Growing the embedding space (O2), temporal/grouped eval, minutes-vs-evidence,
account-sharing simulation, suspicious-pairs audit, and failure analysis (SPEC 7.4–7.6, 10).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.data.dataset import RobustScaler, WindowDataset  # noqa: E402
from mcsrfp.data.manifest import manifest_hash  # noqa: E402
from mcsrfp.eval.embed_eval import evaluate_o1_embeddings, fast_embed_runs  # noqa: E402
from mcsrfp.eval.openset import gallery_centroids  # noqa: E402
from mcsrfp.features.tensorize import LEAN_CAT_IDX, LEAN_CONT_IDX  # noqa: E402
from mcsrfp.models.tcn import model_from_ckpt  # noqa: E402
from mcsrfp.eval.s7_suite import (  # noqa: E402
    evaluate_account_sharing,
    evaluate_minutes_curve,
    evaluate_o2_sequential,
    find_suspicious_pairs,
    worst_players_analysis,
)
from mcsrfp.models import m1_small  # noqa: E402


def _embed_runs_and_windows(
    model,
    tensors_dir: Path,
    rids: list[str],
    scaler: RobustScaler,
    device: torch.device,
    *,
    keep_windows_for: set[str] | None = None,
    batch: int = 512,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    return fast_embed_runs(
        model, tensors_dir, rids, scaler, device,
        batch=batch, keep_windows_for=keep_windows_for,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--protocol", default="data/protocol/grouped",
                    help="data/protocol/grouped or data/protocol/temporal")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt) if Path(args.ckpt).is_absolute() else ROOT / args.ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    m_path = ROOT / args.manifest
    m_hash = manifest_hash(m_path)
    tensors_dir = ROOT / "data" / "tensors" / m_hash[:12]
    manifest = pd.read_parquet(m_path)
    m = manifest.set_index("run_id")

    proto_dir = ROOT / args.protocol
    proto_meta = json.loads((proto_dir / "protocol.json").read_text())
    players = pd.read_parquet(proto_dir / "players.parquet")
    runs = pd.read_parquet(proto_dir / "runs.parquet")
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
    casual_ids = [r for r in query_ids if _role_of(r) == "casual"]

    all_ids = list(dict.fromkeys(gal_ids + probe_ids + val_unk_ids + test_unk_ids + casual_ids))
    scaler = RobustScaler()
    scaler.median_ = ckpt["scaler_med"]
    scaler.iqr_ = ckpt["scaler_iqr"]
    device = torch.device(args.device)
    model, lean = model_from_ckpt(ckpt)
    model = model.to(device)
    model.load_state_dict(ckpt["model"])

    proto_name = proto_meta.get("protocol", proto_dir.name)
    print(f"\n=== [11_s7_eval] protocol={proto_name} | fold={args.fold} | lean={lean} | ckpt={ckpt_path.parent.name} ===",
          flush=True)
    print(f"  [1/5] Embedding {len(all_ids)} runs on {device}...", flush=True)
    tf = (lambda c, k: (c[:, LEAN_CONT_IDX], k[:, LEAN_CAT_IDX])) if lean else None
    run_embs, probe_win_embs = fast_embed_runs(
        model, tensors_dir, all_ids, scaler, device,
        batch=512, transform_fn=tf, keep_windows_for=set(probe_ids),
    )

    def _pack(ids):
        kept = [r for r in ids if r in run_embs]
        if not kept:
            return [], np.empty((0, 64), dtype=np.float32), np.array([])
        return kept, np.stack([run_embs[r] for r in kept]), m.loc[kept, "player_pseudo_id"].to_numpy()

    _, g_emb, g_pids = _pack(gal_ids)
    p_kept, p_emb, p_pids = _pack(probe_ids)
    _, vu_emb, _ = _pack(val_unk_ids)
    _, tu_emb, tu_pids = _pack(test_unk_ids)
    _, cas_emb, cas_pids = _pack(casual_ids)

    base_cents = gallery_centroids(g_emb, g_pids)

    # 1. O1 summary (also gives calibrated thr1 at 1% FAR)
    print("  [2/5] Evaluating O1 open-set metrics...", flush=True)
    o1 = evaluate_o1_embeddings(g_emb, g_pids, p_emb, p_pids, vu_emb, tu_emb, cas_emb)
    thr1 = o1["thr1"]

    # 2. O2 sequential enrollment
    print("  [3/5] Evaluating O2 sequential enrollment (n=1,3,5,10)...", flush=True)
    o2_plan = proto_meta["o2"][str(args.fold)]
    o2 = evaluate_o2_sequential(base_cents, p_emb, p_pids, o2_plan, run_embs, thr1)

    # 3. Minutes-vs-evidence curve & account-sharing simulation
    print("  [4/5] Evaluating minutes curve & account-sharing simulation...", flush=True)
    probe_pid_map = {r: str(m.loc[r, "player_pseudo_id"]) for r in p_kept}
    minutes = evaluate_minutes_curve(probe_win_embs, probe_pid_map, base_cents, thr1)

    by_p: dict[str, list[np.ndarray]] = {}
    for r in p_kept:
        by_p.setdefault(str(m.loc[r, "player_pseudo_id"]), []).append(run_embs[r])
    by_p_arr = {p: np.stack(v) for p, v in by_p.items()}
    sharing = evaluate_account_sharing(by_p_arr)

    # 5. Suspicious-pairs audit (pseudonyms only) + worst-player failure analysis
    print("  [5/5] Running suspicious-pairs & worst-players audits...", flush=True)
    all_str_e = np.vstack([x for x in (tu_emb, cas_emb) if len(x) > 0])
    all_str_p = np.concatenate([x for x in (tu_pids, cas_pids) if len(x) > 0])
    suspicious = find_suspicious_pairs(all_str_e, all_str_p, base_cents, top_k=25)
    worst = worst_players_analysis(p_emb, p_pids, base_cents, bottom_k=15)

    out_dir = Path(args.out) if args.out else ROOT / "runs" / f"{date.today()}-s7-{proto_name}-f{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# S7 Evaluation Report ({proto_name}, fold {args.fold})",
        "",
        f"- date: {date.today()}  manifest: `{m_hash[:12]}`  ckpt: `{ckpt_path.parent.name}`",
        f"- O1: rank-1={o1['rank1']:.4f}, EER_strangers={o1['eer_strangers']:.4f}, "
        f"DIR@1%FAR={o1['dir1']:.4f} (thr={thr1:.4f}), DIR@0.1%FAR={o1['dir01']:.4f}",
        "",
        "## O2: Growing the Embedding Space (no retraining)",
        "",
        "| enroll_n | grown_gallery | first_app FAR | returning rank-1 | returning false-new | known rank-1 (deg) | known DIR (deg) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n, r in o2.items():
        lines.append(
            f"| {n} | {r['grown_gallery_size']} | {r['first_appearance_far']:.4f} "
            f"| {r['returning_rank1']:.4f} | {r['returning_false_new_rate']:.4f} "
            f"| {r['known_rank1_grown']:.4f} ({r['known_rank1_degradation']:+.4f}) "
            f"| {r['known_dir_grown']:.4f} ({r['known_dir_degradation']:+.4f}) |"
        )

    lines += [
        "",
        "## Evidence Curve (windows per query)",
        "",
        "| n_windows | n_queries | rank-1 | DIR@thr1 |",
        "|---|---|---|---|",
    ]
    for r in minutes:
        lines.append(f"| {r['n_windows']} | {r['n_queries']} | {r['rank1']:.4f} | {r['dir_at_thr']:.4f} |")

    lines += [
        "",
        "## Account-Sharing Simulation (SPEC 7.6)",
        "",
        f"- AUROC: {sharing['auroc']:.4f}  recall@5%FAR: {sharing['recall_at_5pct_far']:.4f}  "
        f"recall@1%FAR: {sharing['recall_at_1pct_far']:.4f} "
        f"(n_clean={sharing['n_clean']}, n_mixed={sharing['n_mixed']})",
        "",
        "## Top-10 Suspicious Stranger↔Known Pairs (pseudonyms only)",
        "",
        "| stranger | known | cosine | stranger_runs |",
        "|---|---|---|---|",
    ]
    for r in suspicious[:10]:
        lines.append(
            f"| `{r['stranger_pseudo_id']}` | `{r['known_pseudo_id']}` "
            f"| {r['cosine']:.4f} | {r['n_stranger_runs']} |"
        )

    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "date": str(date.today()),
                "protocol": proto_name,
                "fold": args.fold,
                "manifest_sha256": m_hash,
                "o1": o1,
                "o2": o2,
                "minutes_curve": minutes,
                "account_sharing": sharing,
                "suspicious_pairs": suspicious,
                "worst_players": worst,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
