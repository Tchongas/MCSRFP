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


def gallery_temporal_prototypes(
    embeddings: np.ndarray,
    player_ids: np.ndarray,
    dates: np.ndarray,
    n_bins: int = 3,
) -> dict[str, np.ndarray]:
    """player -> (k, D) L2-normalized chronological prototypes (old / middle / recent).

    Splits each player's runs sorted by `dates` into up to `n_bins` contiguous bins.
    Players with fewer than `n_bins` runs fall back to a single centroid (1, D).
    """
    emb = l2_normalize(np.asarray(embeddings))
    player_ids = np.asarray(player_ids)
    dates = np.asarray(dates)
    out: dict[str, np.ndarray] = {}
    for pid in np.unique(player_ids):
        idx = np.flatnonzero(player_ids == pid)
        order = idx[np.argsort(dates[idx], kind="stable")]
        if len(order) < n_bins or n_bins <= 1:
            out[str(pid)] = l2_normalize(emb[order].mean(axis=0))[None, :]
        else:
            chunks = np.array_split(order, n_bins)
            protos = [l2_normalize(emb[c].mean(axis=0)) for c in chunks if len(c) > 0]
            out[str(pid)] = np.stack(protos, axis=0)
    return out


def prototype_scores(
    query: np.ndarray,
    prototypes: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """(n_queries, n_players) max-over-prototypes cosine similarity, plus sorted player IDs."""
    q = l2_normalize(np.asarray(query))
    pids = np.array(sorted(prototypes))
    if len(q) == 0:
        return np.empty((0, len(pids)), dtype=np.float64), pids
    S = np.empty((len(q), len(pids)), dtype=np.float64)
    for j, pid in enumerate(pids):
        P = l2_normalize(prototypes[pid])  # (k, D)
        S[:, j] = (q @ P.T).max(axis=1)
    return S, pids


def cosine_scores(query: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """(n_queries, n_players) cosine similarity; inputs are normalized inside."""
    return l2_normalize(query) @ l2_normalize(centroids).T


def as_norm_scores(
    query: np.ndarray,
    centroids: np.ndarray,
    cohort: np.ndarray,
    *,
    top_k: int | None = 50,
) -> np.ndarray:
    """Adaptive Symmetric Cohort Score Normalization (AS-norm, SPEC 9.1b).

    Normalizes raw cosine S(q, g) against how q and g typically score against a
    fixed cohort of other players: 0.5 * ((S - mu_q)/std_q + (S - mu_g)/std_g).
    """
    q = l2_normalize(np.asarray(query))
    g = l2_normalize(np.asarray(centroids))
    c = l2_normalize(np.asarray(cohort))
    S = q @ g.T
    if len(c) < 2:
        return S

    q_c = q @ c.T  # (n_q, n_c)
    g_c = g @ c.T  # (n_g, n_c)
    if top_k is not None and 2 <= top_k < len(c):
        q_c = np.sort(q_c, axis=1)[:, -top_k:]
        g_c = np.sort(g_c, axis=1)[:, -top_k:]

    mu_q = q_c.mean(axis=1, keepdims=True)
    sd_q = np.maximum(q_c.std(axis=1, keepdims=True), 1e-4)
    mu_g = g_c.mean(axis=1, keepdims=True).T
    sd_g = np.maximum(g_c.std(axis=1, keepdims=True).T, 1e-4)
    return 0.5 * ((S - mu_q) / sd_q + (S - mu_g) / sd_g)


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
