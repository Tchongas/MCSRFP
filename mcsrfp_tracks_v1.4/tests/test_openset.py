import numpy as np
import pytest

from mcsrfp.eval.openset import (
    bootstrap_players,
    cosine_scores,
    dir_at_far,
    eer,
    gallery_centroids,
    l2_normalize,
    rank_at_k,
    threshold_for_far,
)


def test_perfect_separation_eer_zero_and_rank1():
    rng = np.random.default_rng(0)
    players = np.repeat([f"p{i}" for i in range(5)], 4)
    centers = rng.normal(size=(5, 20))
    pid_idx = np.array([int(p[1:]) for p in players])
    emb = l2_normalize(centers[pid_idx] + rng.normal(scale=0.01, size=(20, 20)))
    cents = gallery_centroids(emb, players)
    pids = np.array(sorted(cents))
    S = cosine_scores(emb, np.stack([cents[p] for p in pids]))
    assert rank_at_k(S, pids, players, k=1) == pytest.approx(1.0)
    genuine = S[np.arange(20), np.searchsorted(pids, players)]
    masked = S.copy()
    masked[np.arange(20), np.searchsorted(pids, players)] = -2
    impostor = masked.max(axis=1)
    assert eer(genuine, impostor) < 0.01


def test_random_scores_eer_about_half():
    rng = np.random.default_rng(1)
    # same distribution for genuine and impostor scores -> EER ~ 0.5
    assert eer(rng.normal(size=2000), rng.normal(size=2000)) == pytest.approx(0.5, abs=0.03)
    # clearly separated -> near 0
    assert eer(rng.normal(1.0, 0.2, 500), rng.normal(0.0, 0.2, 500)) < 0.05


def test_threshold_for_far_allows_floor_far_n():
    s = np.linspace(0, 1, 1000)
    thr = threshold_for_far(s, 0.01)   # allow 10 false alarms
    assert (s >= thr).sum() == 10
    thr = threshold_for_far(s, 0.0004)  # allow 0 -> stricter than all
    assert (s >= thr).sum() == 0


def test_dir_at_far_counts_correct_above_threshold():
    players = np.array(["a", "b"])
    S = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]])  # third query wrong
    ids = np.array(["a", "a", "a"])
    stranger_best = np.array([0.1, 0.2, 0.3, 0.4])
    d, far, thr = dir_at_far(S, ids, players, stranger_best, 0.25)
    # thr allows floor(0.25*4)=1 false alarm -> thr = 0.4
    assert thr == pytest.approx(0.4)
    assert d == pytest.approx(2 / 3)
    assert far == pytest.approx(0.25)


def test_bootstrap_players_interval():
    vals = {f"p{i}": np.array([float(i)]) for i in range(20)}
    point, lo, hi = bootstrap_players(vals, lambda d: np.mean([v.mean() for v in d.values()]),
                                    n_boot=200, seed=1)
    assert point == pytest.approx(9.5)
    assert lo < point < hi
