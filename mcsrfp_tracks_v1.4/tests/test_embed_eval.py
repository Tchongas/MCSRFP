"""Tests for S5c open-set embedding evaluation and Gate M checks (SPEC 7.3, 9.5)."""
import numpy as np
import yaml
from pathlib import Path

from mcsrfp.eval.embed_eval import check_gate_m, evaluate_o1_embeddings

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_o1(separated: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_players, dim = 10, 32
    # Orthogonal-ish player prototypes in first 10 dims; strangers live in dims 10..20
    gal_emb, gal_pids = [], []
    probe_emb, probe_pids = [], []
    for p in range(n_players):
        proto = np.zeros(dim)
        proto[p] = 1.0
        for _ in range(5):
            e = proto + 0.05 * rng.standard_normal(dim) if separated else rng.standard_normal(dim)
            gal_emb.append(e)
            gal_pids.append(f"p{p}")
        for _ in range(4):
            e = proto + 0.05 * rng.standard_normal(dim) if separated else rng.standard_normal(dim)
            probe_emb.append(e)
            probe_pids.append(f"p{p}")
    val_unk = []
    test_unk = []
    for s in range(5):
        proto = np.zeros(dim)
        proto[10 + s] = 1.0
        for _ in range(4):
            val_unk.append(proto + 0.05 * rng.standard_normal(dim) if separated else rng.standard_normal(dim))
        for _ in range(4):
            test_unk.append(proto + 0.05 * rng.standard_normal(dim) if separated else rng.standard_normal(dim))
    return (
        np.stack(gal_emb), np.array(gal_pids),
        np.stack(probe_emb), np.array(probe_pids),
        np.stack(val_unk), np.stack(test_unk),
    )


def test_o1_perfect_separation_passes_gate_m():
    gate = yaml.safe_load((ROOT / "configs/gate_m.yaml").read_text())
    results = []
    for s in (0, 1, 2):
        gal_e, gal_p, pr_e, pr_p, vu_e, tu_e = _synthetic_o1(separated=True, seed=s)
        res = evaluate_o1_embeddings(gal_e, gal_p, pr_e, pr_p, vu_e, tu_e, n_boot=100, seed=s)
        assert res["rank1"] == 1.0
        assert res["rank5"] == 1.0
        assert res["eer_strangers"] < 0.01
        assert res["dir1"] > 0.95
        results.append(res)
    passed, checks = check_gate_m(results, gate, m0_eer=0.06)
    assert passed, f"Expected Gate M PASS, got: {checks}"


def test_o1_random_embeddings_fail_gate_m():
    gate = yaml.safe_load((ROOT / "configs/gate_m.yaml").read_text())
    results = []
    for s in (0, 1, 2):
        gal_e, gal_p, pr_e, pr_p, vu_e, tu_e = _synthetic_o1(separated=False, seed=s)
        results.append(evaluate_o1_embeddings(gal_e, gal_p, pr_e, pr_p, vu_e, tu_e, n_boot=100, seed=s))
    passed, _ = check_gate_m(results, gate)
    assert not passed


def test_gate_m_fails_on_high_seed_spread():
    gate = yaml.safe_load((ROOT / "configs/gate_m.yaml").read_text())
    base = {
        "rank1": 0.90, "rank1_ci": (0.90, 0.85, 0.95),
        "eer_strangers": 0.05, "eer_strangers_ci": (0.05, 0.02, 0.08),
        "eer_pooled": 0.02, "dir1": 0.80,
    }
    r1 = dict(base)
    r2 = dict(base, eer_strangers=0.10)
    r3 = dict(base, eer_strangers=0.20)  # spread = 0.15 > 0.10
    passed, checks = check_gate_m([r1, r2, r3], gate)
    assert not passed
    stab = [ok for name, ok, _ in checks if "stability" in name]
    assert stab == [False]


def test_gate_m_fails_when_worse_than_m0():
    gate = yaml.safe_load((ROOT / "configs/gate_m.yaml").read_text())
    base = {
        "rank1": 0.90, "rank1_ci": (0.90, 0.85, 0.95),
        "eer_strangers": 0.10, "eer_strangers_ci": (0.10, 0.07, 0.13),
        "eer_pooled": 0.12, "dir1": 0.80,
    }
    passed, checks = check_gate_m([base, base, base], gate, m0_eer=0.05)  # 0.12 > 0.05 + 0.03
    assert not passed
    vs_m0 = [ok for name, ok, _ in checks if "baseline" in name]
    assert vs_m0 == [False]
