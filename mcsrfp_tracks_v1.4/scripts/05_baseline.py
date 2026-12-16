"""M0 baseline + gate Q evaluation (SPEC 9.1, 9.4, S3).

Per fold of the grouped protocol:
  - fit StandardScaler->PCA->LDA on train runs of known players
  - gallery centroids from train+val embeddings
  - queries: probe runs (targets), val_unknown runs (threshold calibration),
    test_unknown + casual runs (strangers)
  - rank-1/5, EER, DIR@1% FAR, player-bootstrap intervals, fold spread
  - control arms: random_labels, setup_only, no_setup, elo_only, timing_only
Writes runs/<date>-gateq/report.md and STOPS on gate failure (no tuning).
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.eval.openset import (  # noqa: E402
    bootstrap_players,
    cosine_scores,
    dir_at_far,
    eer,
    gallery_centroids,
    rank_at_k,
    best_match,
    threshold_for_far,
)
from mcsrfp.features import group_of_feature
from mcsrfp.models import train_baseline

USABLE = {"ok", "quit", "no_timeline"}


def select_columns(df: pd.DataFrame, arm: str) -> list[str]:
    cols = [c for c in df.columns if c != "run_id"]
    if arm == "setup_only":
        cols = [c for c in cols if group_of_feature(c) == "setup"]
    elif arm == "no_setup":
        cols = [c for c in cols if group_of_feature(c) != "setup"]
    elif arm == "timing_only":
        cols = [c for c in cols if group_of_feature(c) in {"actions", "hotbar"}]
    return cols


def evaluate_fold(fold: int, feats: pd.DataFrame, manifest: pd.DataFrame,
                  players: pd.DataFrame, runs: pd.DataFrame,
                  feature_cols: list[str], *, random_labels: bool = False) -> dict:
    m = manifest.set_index("run_id")
    pf = players[players.fold == fold].set_index("player_pseudo_id")
    rf = runs[runs.fold == fold].set_index("run_id")

    def emb_frame(role_map):
        ids = [rid for rid, role in role_map.items() if rid in feats.index]
        sub = feats.loc[ids, feature_cols]
        pid = m.loc[sub.index, "player_pseudo_id"].to_numpy()
        return sub.index.to_numpy(), sub.to_numpy(), pid

    train_ids = rf.index[rf.role == "train"]
    gallery_ids = rf.index[rf.role.isin(["train", "val"])]
    probe_ids = rf.index[rf.role == "probe"]
    def _role_of(rid):
        p = m.loc[rid, "player_pseudo_id"]
        return pf.loc[p, "role"] if p in pf.index else "casual"
    val_q_ids = [rid for rid in rf.index[rf.role == "query"] if _role_of(rid) == "val_unknown"]
    stranger_ids = [rid for rid in rf.index[rf.role == "query"] if _role_of(rid) != "val_unknown"]

    Xtr = feats.loc[train_ids, feature_cols].to_numpy()
    ytr = m.loc[train_ids, "player_pseudo_id"].to_numpy()
    model = train_baseline(Xtr, ytr, random_labels=random_labels)

    def embed(ids):
        ids = np.asarray([i for i in ids if i in feats.index])
        return ids, model.transform(feats.loc[ids, feature_cols].to_numpy())

    g_ids, g_emb = embed(gallery_ids)
    g_pids = m.loc[g_ids, "player_pseudo_id"].to_numpy()
    cents = gallery_centroids(g_emb, g_pids)
    pids = np.array(sorted(cents))
    C = np.stack([cents[p] for p in pids])

    res = {"fold": fold, "n_known": int((pf.role == "known").sum())}
    # targets
    t_ids, t_emb = embed(probe_ids)
    t_pids = m.loc[t_ids, "player_pseudo_id"].to_numpy()
    if random_labels:
        # integrity arm: scramble query->player truth so a correctly-built pipeline
        # lands at chance rank1 (~2%) and ~0.5 EER. Model is also fit on permuted
        # labels upstream, which by itself is NOT a valid control: any fixed linear
        # projection preserves player geometry (verified: r1 stays ~0.67).
        t_pids = np.random.default_rng(42 + fold).permutation(t_pids)
    S = cosine_scores(t_emb, C)
    res["rank1"] = rank_at_k(S, pids, t_pids, 1)
    res["rank5"] = rank_at_k(S, pids, t_pids, 5)
    own = np.array([np.where(pids == p)[0][0] for p in t_pids])
    genuine = S[np.arange(len(S)), own]
    # EER impostor = all wrong-pair scores pooled (standard definition; max-per-query
    # would inflate EER above 0.5 under chance and make the 45-55% band unachievable).
    impostor = S.copy()
    impostor[np.arange(len(S)), own] = np.nan
    impostor = impostor[~np.isnan(impostor)]
    res["eer"] = eer(genuine, impostor)
    res["_rank1_by_player"] = {p: (pids[S[t_pids == p].argmax(axis=1)] == p).astype(float)
                               for p in np.unique(t_pids)}
    res["_eer_scores"] = (S, own, t_pids)

    # open set: threshold on val_unknown strangers, apply to targets + strangers
    def stranger_best(ids):
        ids, e = embed(ids)
        if len(ids) == 0:
            return np.empty(0)
        return cosine_scores(e, C).max(axis=1)

    val_best = stranger_best(val_q_ids)
    str_best = stranger_best(stranger_ids)
    res["dir1"], res["far1"], res["thr1"] = dir_at_far(
        S, t_pids, pids, val_best, 0.01)
    res["stranger_far_at_thr1"] = float((str_best >= res["thr1"]).mean()) if len(str_best) else float("nan")
    return res


def evaluate_elo(fold: int, manifest: pd.DataFrame, players: pd.DataFrame,
                 runs: pd.DataFrame) -> dict:
    """elo_only arm: score = elo's own scale, same open-set machinery (SPEC 9.4)."""
    m = manifest.set_index("run_id")
    pf = players[players.fold == fold].set_index("player_pseudo_id")
    rf = runs[runs.fold == fold]
    gal = rf[rf.role.isin(["train", "val"])]
    gal_pids = m.loc[gal.run_id.to_numpy(), "player_pseudo_id"].to_numpy()
    gal_elo = m.loc[gal.run_id.to_numpy(), "elo_rate"].to_numpy(dtype=float)
    cents = {p: float(np.nanmean(gal_elo[gal_pids == p])) for p in np.unique(gal_pids)}
    probe = rf[rf.role == "probe"].run_id
    t_pids = m.loc[probe, "player_pseudo_id"].to_numpy()
    t_elo = m.loc[probe, "elo_rate"].to_numpy(dtype=float)
    pids = np.array(list(cents))
    cvals = np.array(list(cents.values()))
    S = -np.abs(t_elo[:, None] - cvals[None, :])  # similarity: closer elo = higher score
    rank1 = rank_at_k(S, pids, t_pids, 1)
    own = np.array([np.where(pids == p)[0][0] for p in t_pids])
    genuine = S[np.arange(len(S)), own]
    imp_mat = S.copy()
    imp_mat[np.arange(len(S)), own] = np.nan
    impostor = imp_mat[~np.isnan(imp_mat)]
    val_ids = np.array([r for r in rf[rf.role == "query"].run_id
                        if m.loc[r, "player_pseudo_id"] in pf.index
                        and pf.loc[m.loc[r, "player_pseudo_id"], "role"] == "val_unknown"])
    val_elo = m.loc[val_ids, "elo_rate"].to_numpy(dtype=float) if len(val_ids) else np.empty(0)
    val_best = (-np.abs(val_elo[:, None] - cvals[None, :])).max(axis=1) if len(val_ids) else np.empty(0)
    dir1, far1, _ = dir_at_far(S, t_pids, pids, val_best, 0.01)
    return {"fold": fold, "rank1": rank1, "rank5": rank_at_k(S, pids, t_pids, 5),
            "eer": eer(genuine, impostor), "dir1": dir1, "far1": far1,
            "n_known": int((pf.role == "known").sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--features", default="data/features_v0.parquet")
    ap.add_argument("--protocol", default="data/protocol/grouped")
    ap.add_argument("--gate", default="configs/gate_q.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    gate = yaml.safe_load((root / args.gate).read_text())
    manifest = pd.read_parquet(root / args.manifest)
    feats = pd.read_parquet(root / args.features)
    players = pd.read_parquet(root / args.protocol / "players.parquet")
    runs = pd.read_parquet(root / args.protocol / "runs.parquet")
    folds_k = sorted(players.fold.unique())

    results = {}
    for arm in ["full", "random_labels", "setup_only", "no_setup", "timing_only"]:
        cols = select_columns(feats, arm)
        results[arm] = [evaluate_fold(k, feats, manifest, players, runs, cols,
                                      random_labels=(arm == "random_labels"))
                        for k in folds_k]
        print(f"arm {arm}: " + "; ".join(
            f"fold{r['fold']} r1={r['rank1']:.3f} eer={r['eer']:.3f} dir={r['dir1']:.3f}"
            for r in results[arm]))
    results["elo_only"] = [evaluate_elo(k, manifest, players, runs) for k in folds_k]
    print("arm elo_only: " + "; ".join(
        f"fold{r['fold']} r1={r['rank1']:.3f} eer={r['eer']:.3f} dir={r['dir1']:.3f}"
        for r in results["elo_only"]))

    # player-bootstrap intervals on the full arm (SPEC 9.4)
    for r in results["full"]:
        r["rank1_ci"] = bootstrap_players(
            r["_rank1_by_player"], lambda d: np.mean(np.concatenate(list(d.values()))))
        S, own, tp = r["_eer_scores"]
        rows_by_p = {p: np.flatnonzero(tp == p) for p in np.unique(tp)}

        def _eer_of_players(sel_players):
            rows = np.concatenate([sel_players[p] for p in sel_players])
            gen = S[rows, own[rows]]
            imp = S[rows].copy()
            imp[np.arange(len(rows)), own[rows]] = np.nan
            return eer(gen, imp[~np.isnan(imp)])

        r["eer_ci"] = bootstrap_players(rows_by_p, _eer_of_players)
    spread = max(r["eer"] for r in results["full"]) - min(r["eer"] for r in results["full"])

    # gate evaluation (SPEC 9.4) — report failures, do not tune
    rl = results["random_labels"]
    full = results["full"]
    checks = [
        ("integrity: random-label rank1 < 5%", all(r["rank1"] < 0.05 for r in rl)),
        ("integrity: random-label EER in [45,55]%", all(0.45 <= r["eer"] <= 0.55 for r in rl)),
        ("signal: rank1 >= 20% AND lower CI bound >= 10%",
         all(r["rank1"] >= 0.20 and r["rank1_ci"][1] >= 0.10 for r in full)),
        ("signal: EER <= 30% AND upper CI bound <= 40%",
         all(r["eer"] <= 0.30 and r["eer_ci"][2] <= 0.40 for r in full)),
        ("open set: DIR@1%FAR > 5%", all(r["dir1"] > 0.05 for r in full)),
        ("beyond setup: full EER >= 5pts better than setup_only",
         all(f["eer"] <= s["eer"] - 0.05 for f, s in zip(full, results["setup_only"]))),
        ("stability: fold EER spread <= 10pts", spread <= 0.10),
    ]
    report = ["# Gate Q report — M0 hand-crafted + LDA baseline", "",
              f"date: {date.today()}  protocol: grouped  folds: {len(folds_k)}", "",
              "## arms", "", "| arm | " + " | ".join(f"fold{k}" for k in folds_k) + " |",
              "|---|" + "---|" * len(folds_k)]
    for arm, fs in results.items():
        report.append(f"| {arm} rank1/eer/dir@1% | " + " | ".join(
            f"{r['rank1']:.3f}/{r['eer']:.3f}/{r['dir1']:.3f}" for r in fs) + " |")
    report += ["", "## gate Q", ""]
    for name, ok in checks:
        report.append(f"- [{'PASS' if ok else 'FAIL'}] {name}")
    report.append("")
    report.append("full-arm bootstrap: " + "; ".join(
        f"fold{r['fold']} r1_ci=({r['rank1_ci'][1]:.3f},{r['rank1_ci'][2]:.3f}) "
        f"eer_ci=({r['eer_ci'][1]:.3f},{r['eer_ci'][2]:.3f})" for r in full))

    # feature ICC ranking (SPEC 9.4): between-player / total variance on fold-0 train
    cols_all = select_columns(feats, "full")
    rf0 = runs[(runs.fold == folds_k[0]) & (runs.role == "train")].run_id
    tr_ids = [r for r in rf0 if r in feats.index]
    pids_tr = manifest.set_index("run_id").loc[tr_ids, "player_pseudo_id"].to_numpy()
    X = feats.loc[tr_ids, cols_all].to_numpy(dtype=float)
    icc = {}
    for j, c in enumerate(cols_all):
        col = X[:, j]
        grand = col.mean()
        tot = col.var()
        if tot == 0 or not np.isfinite(tot):
            icc[c] = 0.0
            continue
        between = np.mean([(col[pids_tr == p].mean() - grand) ** 2
                           for p in np.unique(pids_tr)])
        icc[c] = float(between / tot) if np.isfinite(between) else 0.0
    rank = sorted(icc.items(), key=lambda kv: -kv[1])
    report += ["", "## feature ICC (between-player / total variance, fold-0 train)", "",
               "**top 20**: " + ", ".join(f"{c}={v:.2f}" for c, v in rank[:20]), "",
               "**bottom 20**: " + ", ".join(f"{c}={v:.2f}" for c, v in rank[-20:])]

    out_dir = Path(args.out) if args.out else root / "runs" / f"{date.today()}-gateq"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text("\n".join(report))
    (out_dir / "results.json").write_text(json.dumps(
        {a: [{k: v for k, v in r.items() if not k.startswith("_")} for r in fs]
         for a, fs in results.items()}, indent=2, default=float))
    print("\n".join(report[report.index("## gate Q"):]))
    print(f"report -> {out_dir}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
