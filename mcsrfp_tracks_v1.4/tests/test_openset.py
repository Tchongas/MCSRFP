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


def test_temporal_prototypes_handle_drifting_player():
    from mcsrfp.eval.openset import (
        cosine_scores,
        gallery_centroids,
        gallery_temporal_prototypes,
        prototype_scores,
    )

    # Player A drifts from dim 0 (old) -> dim 1 (middle) -> dim 2 (recent)
    old_e = np.tile([1.0, 0.0, 0.0, 0.0], (4, 1))
    mid_e = np.tile([0.0, 1.0, 0.0, 0.0], (4, 1))
    new_e = np.tile([0.0, 0.0, 1.0, 0.0], (4, 1))
    b_e = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))
    emb = np.vstack([old_e, mid_e, new_e, b_e])
    pids = np.array(["A"] * 12 + ["B"] * 4)
    dates = np.array(list(range(12)) + list(range(4)))

    protos = gallery_temporal_prototypes(emb, pids, dates, n_bins=3)
    assert protos["A"].shape == (3, 4)

    # Queries: one old A run and one recent A run
    q = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    S_proto, p_arr = prototype_scores(q, protos)
    assert np.allclose(S_proto[:, p_arr == "A"], 1.0)

    # Single blurred centroid scores much lower (~0.577) than 3 prototypes (1.0)
    c_single = gallery_centroids(emb, pids)
    S_single = cosine_scores(q, np.stack([c_single["A"], c_single["B"]]))
    assert S_single[0, 0] < 0.7 and S_proto[0, 0] > 0.99


def test_as_norm_penalizes_generic_stranger():
    from mcsrfp.eval.openset import as_norm_scores

    rng = np.random.default_rng(0)
    # Cohort of 40 players clustered around dim 0 (generic direction)
    cohort = rng.normal(0, 0.15, size=(40, 16))
    cohort[:, 0] += 1.0
    # Gallery: player X at dim 1, player Y at dim 2
    g = np.zeros((2, 16))
    g[0, 1] = 1.0
    g[1, 2] = 1.0
    # Generic stranger shares dim 0 (high cohort mean) + some dim 1
    q_generic = np.zeros((1, 16))
    q_generic[0, 0] = 0.75
    q_generic[0, 1] = 0.66
    # Unique real match at dim 1 (low cohort mean) + small dim 3
    q_real = np.zeros((1, 16))
    q_real[0, 1] = 0.66
    q_real[0, 3] = 0.75

    s_gen = as_norm_scores(q_generic, g, cohort, top_k=20)[0, 0]
    s_real = as_norm_scores(q_real, g, cohort, top_k=20)[0, 0]
    assert s_real > s_gen + 1.0  # same raw cosine (~0.66), but real match scores much higher
