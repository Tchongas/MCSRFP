"""Tests for S7 evaluation suite (O2, account sharing, minutes curve, audits)."""
import numpy as np

from mcsrfp.eval.openset import gallery_centroids, l2_normalize
from mcsrfp.eval.s7_suite import (
    evaluate_account_sharing,
    evaluate_minutes_curve,
    evaluate_o2_sequential,
    find_suspicious_pairs,
    worst_players_analysis,
)


def _make_separated_players(n_players: int, dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    embs_by_p = {}
    for p in range(n_players):
        proto = np.zeros(dim)
        proto[p % dim] = 1.0
        embs_by_p[f"p{p}"] = l2_normalize(proto + 0.05 * rng.standard_normal((12, dim)))
    return embs_by_p


def test_o2_sequential_perfect_separation():
    embs = _make_separated_players(10, dim=32, seed=0)
    # First 6 are known, last 4 are test_unknown
    gal_e = np.concatenate([embs[f"p{i}"][:6] for i in range(6)])
    gal_p = np.array([f"p{i}" for i in range(6) for _ in range(6)])
    base_cents = gallery_centroids(gal_e, gal_p)

    pr_e = np.concatenate([embs[f"p{i}"][6:] for i in range(6)])
    pr_p = np.array([f"p{i}" for i in range(6) for _ in range(6)])

    run_map = {}
    plan = {"arrival_order": [f"p{i}" for i in range(6, 10)], "players": {}}
    for i in range(6, 10):
        pid = f"p{i}"
        rids = [f"{pid}_r{j}" for j in range(12)]
        for j, rid in enumerate(rids):
            run_map[rid] = embs[pid][j]
        plan["players"][pid] = {
            "arrival_query": rids[0],
            "enroll": rids[1:6],
            "later": rids[6:],
        }

    res = evaluate_o2_sequential(base_cents, pr_e, pr_p, plan, run_map, thr=0.5, enroll_ns=(1, 3, 5))
    for n in (1, 3, 5):
        row = res[str(n)]
        assert row["first_appearance_far"] == 0.0
        assert row["returning_rank1"] == 1.0
        assert row["returning_false_new_rate"] == 0.0
        assert row["known_rank1_grown"] == 1.0
        assert row["known_rank1_degradation"] == 0.0


def test_account_sharing_detects_mixed_accounts():
    embs = _make_separated_players(12, dim=32, seed=1)
    res = evaluate_account_sharing(embs, n_clean=20, n_mixed=20, seed=1)
    assert res["auroc"] > 0.95
    assert res["recall_at_5pct_far"] > 0.90


def test_minutes_curve_and_audits():
    embs = _make_separated_players(6, dim=32, seed=2)
    gal_e = np.concatenate([embs[f"p{i}"][:4] for i in range(4)])
    gal_p = np.array([f"p{i}" for i in range(4) for _ in range(4)])
    cents = gallery_centroids(gal_e, gal_p)

    # Minutes curve
    win_map = {f"r{i}": embs[f"p{i}"][4:10] for i in range(4)}
    run_pids = {f"r{i}": f"p{i}" for i in range(4)}
    curve = evaluate_minutes_curve(win_map, run_pids, cents, thr=0.5, n_windows_list=(1, 2, 5))
    assert len(curve) == 3
    assert all(c["rank1"] == 1.0 for c in curve)

    # Suspicious pairs: inject a stranger identical to p0
    str_e = np.vstack([embs["p0"][0:1], embs["p5"][0:1]])
    str_p = np.array(["s_alt_of_p0", "s_stranger"])
    pairs = find_suspicious_pairs(str_e, str_p, cents, top_k=2)
    assert pairs[0]["stranger_pseudo_id"] == "s_alt_of_p0"
    assert pairs[0]["known_pseudo_id"] == "p0"
    assert pairs[0]["cosine"] > 0.90

    # Worst players analysis
    pr_e = np.concatenate([embs[f"p{i}"][4:] for i in range(4)])
    pr_p = np.array([f"p{i}" for i in range(4) for _ in range(8)])
    worst = worst_players_analysis(pr_e, pr_p, cents, bottom_k=2)
    assert len(worst) == 2
    assert all(w["rank1"] == 1.0 for w in worst)
