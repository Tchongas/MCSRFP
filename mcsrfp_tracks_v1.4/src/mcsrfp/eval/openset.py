"""Open-set identification metrics (SPEC 7.3, 7.5, 9.4).

All embeddings are L2-normalized; a run's embedding is the re-normalized mean of its
window embeddings (for M0 there is one embedding per run already). The gallery is the
mean of a player's L2-normalized embeddings, re-normalized.

- score: cosine similarity to every gallery centroid; identity = best match.
- threshold: set on val_unknown (new-person) queries to reach the target FAR, then
  applied to test queries. If no threshold reaches FAR exactly, the smallest score is
  used (the strictest possible: FAR <= target).
- DIR at FAR: among target queries, the share ranked first correctly with score >= thr.
- FAR: share of new-person queries with best score >= thr.
- EER: on same-player vs different-player pairs (genuine score to own centroid vs the
  query's best OTHER centroid).
- bootstrap: over PLAYERS, never over queries (SPEC 7.5).
"""
from __future__ import annotations

import numpy as np


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


def gallery_centroids(embeddings: np.ndarray, player_ids: np.ndarray) -> dict[str, np.ndarray]:
    """player -> re-normalized mean of that player's L2-normalized embeddings."""
    emb = l2_normalize(np.asarray(embeddings))
    out = {}
    for pid in np.unique(player_ids):
        out[pid] = l2_normalize(emb[player_ids == pid].mean(axis=0))
    return out


def cosine_scores(query: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """(n_queries, n_players) cosine similarity; inputs are normalized inside."""
    return l2_normalize(query) @ l2_normalize(centroids).T


def best_match(scores: np.ndarray, players: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(best player id, best score) per query."""
    i = scores.argmax(axis=1)
    return players[i], scores[np.arange(len(scores)), i]


def rank_at_k(scores: np.ndarray, players: np.ndarray, true_ids: np.ndarray,
              k: int = 1) -> float:
    """Share of queries whose true player is within the top-k scores."""
    order = np.argsort(-scores, axis=1)[:, :k]
    top = players[order]
    return float(np.mean((top == true_ids[:, None]).any(axis=1)))


def threshold_for_far(stranger_best_scores: np.ndarray, far: float) -> float:
    """Smallest score threshold with FAR <= target on new-person queries."""
    s = np.sort(np.asarray(stranger_best_scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return np.inf
    # allow exactly floor(far*n) false alarms: the threshold is the k-th highest score
    k = int(np.floor(far * n))
    if k == 0:
        return float(s[-1] + 1e-12)  # stricter than every observed score
    return float(s[n - k])


def dir_at_far(target_scores: np.ndarray, target_ids: np.ndarray, players: np.ndarray,
               stranger_best: np.ndarray, far: float) -> tuple[float, float, float]:
    """Returns (DIR, achieved FAR on the stranger set, threshold)."""
    thr = threshold_for_far(stranger_best, far)
    best_pid, best_s = best_match(target_scores, players)
    dir_ = float(np.mean((best_pid == target_ids) & (best_s >= thr)))
    achieved_far = float(np.mean(stranger_best >= thr))
    return dir_, achieved_far, thr


def eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Equal error rate on same-player vs different-player scores (linear interp)."""
    g = np.sort(np.asarray(genuine, dtype=np.float64))
    imp = np.sort(np.asarray(impostor, dtype=np.float64))
    if len(g) == 0 or len(imp) == 0:
        return float("nan")
    thr = np.unique(np.concatenate([g, imp, [np.inf]]))
    fnr = np.searchsorted(g, thr, side="left") / len(g)          # share of genuine below thr
    fpr = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)  # share of impostor >= thr
    diff = fnr - fpr
    sign = np.sign(diff)
    # find the first index where the sign of (fnr - fpr) flips relative to the previous
    # nonzero sign; linearly interpolate the crossing
    prev = 0
    for i in range(len(thr)):
        if sign[i] == 0:
            return float(fnr[i])
        if prev and sign[i] != prev:
            t = -diff[i - 1] / (diff[i] - diff[i - 1])
            return float(fnr[i - 1] + t * (fnr[i] - fnr[i - 1]))
        prev = sign[i]
    i = int(np.argmin(np.abs(diff)))
    return float((fnr[i] + fpr[i]) / 2)


def bootstrap_players(values_by_player: dict[str, np.ndarray], metric_fn,
                      n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Player-bootstrap interval: resample players with replacement, recompute metric_fn
    on the resampled VALUES (a function of dict[pid -> array]). Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    pids = sorted(values_by_player)
    point = float(metric_fn(values_by_player))
    boot = []
    for _ in range(n_boot):
        sample = rng.choice(pids, size=len(pids), replace=True)
        resampled = {f"b{i}": values_by_player[p] for i, p in enumerate(sample)}
        boot.append(float(metric_fn(resampled)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)
