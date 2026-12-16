"""S7 evaluation suite: O2 sequential enrollment, account-sharing sim, minutes curve,
suspicious-pairs audit, and worst-player failure analysis (SPEC 7.4, 7.5, 7.6, 10)."""
from __future__ import annotations

import numpy as np

from mcsrfp.eval.openset import best_match, cosine_scores, l2_normalize, rank_at_k


def _stack_gallery(gallery: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    pids = np.array(sorted(gallery))
    C = np.stack([gallery[p] for p in pids])
    return pids, C


def evaluate_o2_sequential(
    base_centroids: dict[str, np.ndarray],
    probe_emb: np.ndarray,
    probe_pids: np.ndarray,
    o2_fold_plan: dict,
    run_emb_map: dict[str, np.ndarray],
    thr: float,
    *,
    enroll_ns: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, dict]:
    """SPEC 7.4 O2: sequential enrollment of test_unknown players without retraining."""
    probe_pids = np.asarray(probe_pids)
    base_pids, base_C = _stack_gallery(base_centroids)
    base_S = cosine_scores(probe_emb, base_C)
    base_best_p, base_best_s = best_match(base_S, base_pids)
    known_r1_base = float(np.mean(base_best_p == probe_pids))
    known_dir_base = float(np.mean((base_best_p == probe_pids) & (base_best_s >= thr)))

    arrival_order = o2_fold_plan["arrival_order"]
    p_entries = o2_fold_plan["players"]
    results: dict[str, dict] = {}

    for n in enroll_ns:
        gallery = dict(base_centroids)
        first_alarms = 0
        first_total = 0
        enrolled_pids = []

        for pid in arrival_order:
            entry = p_entries.get(pid)
            if not entry:
                continue
            aq = entry.get("arrival_query")
            if aq in run_emb_map:
                _, cur_C = _stack_gallery(gallery)
                best_s = float(cosine_scores(run_emb_map[aq][None, :], cur_C).max())
                first_alarms += int(best_s >= thr)
                first_total += 1
            enroll_embs = [run_emb_map[r] for r in entry.get("enroll", []) if r in run_emb_map][:n]
            if enroll_embs:
                gallery[pid] = l2_normalize(np.mean(l2_normalize(np.stack(enroll_embs)), axis=0))
                enrolled_pids.append(pid)

        g_pids, g_C = _stack_gallery(gallery)

        # Returning queries for newly enrolled players
        ret_embs, ret_pids = [], []
        for pid in enrolled_pids:
            for r in p_entries[pid].get("later", []):
                if r in run_emb_map:
                    ret_embs.append(run_emb_map[r])
                    ret_pids.append(pid)
        if ret_embs:
            ret_S = cosine_scores(np.stack(ret_embs), g_C)
            ret_best_p, ret_best_s = best_match(ret_S, g_pids)
            ret_pids_arr = np.array(ret_pids)
            ret_r1 = float(np.mean(ret_best_p == ret_pids_arr))
            ret_false_new = float(np.mean(ret_best_s < thr))
            ret_dir = float(np.mean((ret_best_p == ret_pids_arr) & (ret_best_s >= thr)))
        else:
            ret_r1 = ret_false_new = ret_dir = float("nan")

        # Re-score original known players against the grown gallery
        grown_S = cosine_scores(probe_emb, g_C)
        grown_best_p, grown_best_s = best_match(grown_S, g_pids)
        known_r1_grown = float(np.mean(grown_best_p == probe_pids))
        known_dir_grown = float(np.mean((grown_best_p == probe_pids) & (grown_best_s >= thr)))

        results[str(n)] = {
            "enroll_n": n,
            "base_gallery_size": len(base_centroids),
            "grown_gallery_size": len(gallery),
            "n_enrolled": len(enrolled_pids),
            "first_appearance_far": first_alarms / max(first_total, 1),
            "returning_rank1": ret_r1,
            "returning_dir": ret_dir,
            "returning_false_new_rate": ret_false_new,
            "known_rank1_base": known_r1_base,
            "known_rank1_grown": known_r1_grown,
            "known_rank1_degradation": known_r1_base - known_r1_grown,
            "known_dir_base": known_dir_base,
            "known_dir_grown": known_dir_grown,
            "known_dir_degradation": known_dir_base - known_dir_grown,
        }
    return results


def _auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """AUROC where higher score = positive (shared account)."""
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan")
    # Mann-Whitney U
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def evaluate_account_sharing(
    run_embs_by_player: dict[str, np.ndarray],
    *,
    n_clean: int = 50,
    n_mixed: int = 50,
    runs_per_account: int = 6,
    seed: int = 42,
) -> dict:
    """SPEC 7.6: simulated account sharing (1-player clean vs 2-player mixed accounts).

    Score = -mean cosine of second-half runs to first-half centroid (higher = more suspicious).
    """
    rng = np.random.default_rng(seed)
    eligible = [p for p, e in sorted(run_embs_by_player.items()) if len(e) >= runs_per_account]
    half = runs_per_account // 2
    if len(eligible) < 2:
        return {"auroc": float("nan"), "recall_at_5pct_far": float("nan"),
                "recall_at_1pct_far": float("nan"), "n_clean": 0, "n_mixed": 0}

    def _inconsistency(runs: np.ndarray) -> float:
        emb = l2_normalize(runs)
        c = l2_normalize(emb[:half].mean(axis=0))
        return float(-np.mean(emb[half:] @ c))

    clean_scores = []
    for _ in range(n_clean):
        p = eligible[int(rng.integers(len(eligible)))]
        idx = rng.choice(len(run_embs_by_player[p]), size=runs_per_account, replace=False)
        clean_scores.append(_inconsistency(run_embs_by_player[p][idx]))

    mixed_scores = []
    for _ in range(n_mixed):
        pa, pb = rng.choice(eligible, size=2, replace=False)
        ia = rng.choice(len(run_embs_by_player[pa]), size=half, replace=False)
        ib = rng.choice(len(run_embs_by_player[pb]), size=runs_per_account - half, replace=False)
        runs = np.vstack([run_embs_by_player[pa][ia], run_embs_by_player[pb][ib]])
        mixed_scores.append(_inconsistency(runs))

    clean_arr = np.asarray(clean_scores)
    mixed_arr = np.asarray(mixed_scores)
    thr5 = float(np.quantile(clean_arr, 0.95))
    thr1 = float(np.quantile(clean_arr, 0.99))
    return {
        "auroc": _auroc(clean_arr, mixed_arr),
        "recall_at_5pct_far": float(np.mean(mixed_arr >= thr5)),
        "recall_at_1pct_far": float(np.mean(mixed_arr >= thr1)),
        "n_clean": len(clean_arr),
        "n_mixed": len(mixed_arr),
    }


def evaluate_minutes_curve(
    window_embs_by_run: dict[str, np.ndarray],
    run_pids: dict[str, str],
    gallery: dict[str, np.ndarray],
    thr: float,
    *,
    n_windows_list: tuple[int, ...] = (1, 2, 5, 10),
) -> list[dict]:
    """Evaluate rank-1 and DIR@thr as a function of query windows (evidence curve)."""
    g_pids, g_C = _stack_gallery(gallery)
    rows = []
    for w in n_windows_list:
        embs, pids = [], []
        for rid, wins in window_embs_by_run.items():
            if len(wins) < w or rid not in run_pids:
                continue
            embs.append(l2_normalize(l2_normalize(wins[:w]).mean(axis=0)))
            pids.append(run_pids[rid])
        if not embs:
            continue
        S = cosine_scores(np.stack(embs), g_C)
        p_arr = np.array(pids)
        bp, bs = best_match(S, g_pids)
        rows.append({
            "n_windows": w,
            "n_queries": len(embs),
            "rank1": float(np.mean(bp == p_arr)),
            "dir_at_thr": float(np.mean((bp == p_arr) & (bs >= thr))),
        })
    return rows


def find_suspicious_pairs(
    stranger_embs: np.ndarray,
    stranger_pids: np.ndarray,
    gallery: dict[str, np.ndarray],
    *,
    top_k: int = 25,
) -> list[dict]:
    """SPEC 7.5 suspicious-pairs audit (pseudonyms only): top-K stranger↔known pairs."""
    if len(stranger_embs) == 0:
        return []
    stranger_pids = np.asarray(stranger_pids)
    g_pids, g_C = _stack_gallery(gallery)
    s_cents = {}
    for sp in np.unique(stranger_pids):
        s_cents[sp] = l2_normalize(l2_normalize(stranger_embs[stranger_pids == sp]).mean(axis=0))
    sp_arr = np.array(sorted(s_cents))
    S = cosine_scores(np.stack([s_cents[p] for p in sp_arr]), g_C)
    pairs = []
    for i, sp in enumerate(sp_arr):
        j = int(S[i].argmax())
        pairs.append({
            "stranger_pseudo_id": str(sp),
            "known_pseudo_id": str(g_pids[j]),
            "cosine": float(S[i, j]),
            "n_stranger_runs": int(np.sum(stranger_pids == sp)),
        })
    pairs.sort(key=lambda d: d["cosine"], reverse=True)
    return pairs[:top_k]


def worst_players_analysis(
    probe_emb: np.ndarray,
    probe_pids: np.ndarray,
    gallery: dict[str, np.ndarray],
    *,
    bottom_k: int = 15,
) -> list[dict]:
    """Per-player rank-1, mean genuine cosine, and top confused identity (worst first)."""
    probe_pids = np.asarray(probe_pids)
    g_pids, g_C = _stack_gallery(gallery)
    pid_to_col = {p: i for i, p in enumerate(g_pids)}
    S = cosine_scores(probe_emb, g_C)
    bp, _ = best_match(S, g_pids)

    rows = []
    for p in np.unique(probe_pids):
        mask = probe_pids == p
        own_col = pid_to_col[p]
        r1 = float(np.mean(bp[mask] == p))
        gen = float(np.mean(S[mask, own_col]))
        wrong = bp[mask][bp[mask] != p]
        if len(wrong):
            vals, cnts = np.unique(wrong, return_counts=True)
            top_conf = str(vals[cnts.argmax()])
        else:
            top_conf = None
        rows.append({
            "player_pseudo_id": str(p),
            "n_probes": int(mask.sum()),
            "rank1": r1,
            "mean_genuine_cosine": gen,
            "top_confused_with": top_conf,
        })
    rows.sort(key=lambda d: (d["rank1"], d["mean_genuine_cosine"]))
    return rows[:bottom_k]
