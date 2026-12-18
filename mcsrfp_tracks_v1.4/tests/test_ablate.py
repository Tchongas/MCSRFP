"""Tests for S6 ablation study and controls (SPEC 9.2, 9.3, 10)."""
import numpy as np

from mcsrfp.eval.ablate import (
    ALL_CHANNELS,
    SIGNAL_GROUPS,
    ablation_verdict,
    apply_channel_mask,
    apply_control_transform,
    apply_single_channel_mask,
    feature_icc_anova,
)
from mcsrfp.features.tensorize import CAT_CHANNELS, CAT_UNKNOWN, CONT_CHANNELS


def test_signal_groups_partition_all_channels():
    cont_seen, cat_seen = [], []
    for g, spec in SIGNAL_GROUPS.items():
        cont_seen.extend(spec["cont"])
        cat_seen.extend(spec["cat"])
    assert sorted(cont_seen) == list(range(len(CONT_CHANNELS)))
    assert sorted(cat_seen) == list(range(len(CAT_CHANNELS)))


def test_apply_channel_mask_drop_and_keep_zero():
    cont = np.ones((20, len(CONT_CHANNELS)), dtype=np.float32)
    cat = np.zeros((20, len(CAT_CHANNELS)), dtype=np.int64)

    c_drop, k_drop = apply_channel_mask(cont, cat, drop_groups=["setup", "context"], mode="zero")
    assert np.all(c_drop[:, 17] == 0.0)
    assert np.all(c_drop[:, :17] == 1.0)
    assert np.all(k_drop[:, 3] == CAT_UNKNOWN["world"])
    assert np.all(k_drop[:, 4] == CAT_UNKNOWN["phase_id"])
    assert np.all(k_drop[:, :3] == 0)

    c_keep, k_keep = apply_channel_mask(cont, cat, keep_groups=["setup"], mode="zero")
    assert np.all(c_keep[:, 17] == 1.0)
    assert np.all(c_keep[:, :17] == 0.0)
    for j, name in enumerate(CAT_CHANNELS):
        assert np.all(k_keep[:, j] == CAT_UNKNOWN[name])


def test_apply_channel_mask_shuffle_preserves_multiset():
    rng = np.random.default_rng(0)
    cont = np.arange(20 * len(CONT_CHANNELS), dtype=np.float32).reshape(20, len(CONT_CHANNELS))
    cat = np.arange(20 * len(CAT_CHANNELS), dtype=np.int64).reshape(20, len(CAT_CHANNELS))

    c_shuf, k_shuf = apply_channel_mask(cont, cat, drop_groups=["camera"], mode="shuffle", rng=rng)
    # Camera channels (0..4) shuffled along time, others untouched
    assert not np.array_equal(c_shuf[:, 0], cont[:, 0])
    assert np.array_equal(np.sort(c_shuf[:, 0]), np.sort(cont[:, 0]))
    assert np.array_equal(c_shuf[:, 5:], cont[:, 5:])
    assert np.array_equal(k_shuf, cat)


def test_apply_control_transforms():
    rng = np.random.default_rng(7)
    cont = np.arange(50 * len(CONT_CHANNELS), dtype=np.float32).reshape(50, len(CONT_CHANNELS))
    cat = np.zeros((50, len(CAT_CHANNELS)), dtype=np.int64)

    c_t, _ = apply_control_transform(cont, cat, "shuffle_time", rng=rng)
    assert not np.array_equal(c_t[:, 0], cont[:, 0])
    assert np.array_equal(np.sort(c_t[:, 0]), np.sort(cont[:, 0]))

    c_s, _ = apply_control_transform(cont, cat, "sens_scale_test", rng=rng)
    ratio = c_s[1:, 0] / cont[1:, 0]
    assert np.allclose(ratio, ratio[0])
    assert 0.5 <= ratio[0] <= 2.0
    assert np.array_equal(c_s[:, 2:], cont[:, 2:])


def test_ablation_verdict_rule():
    # Dropping reduces DIR by 0.15 > half-width 0.04 -> worth_keeping
    assert ablation_verdict(0.80, (0.80, 0.76, 0.84), without_dir1=0.65, only_dir1=0.02) == "worth_keeping"
    # Dropping barely changes DIR, but group-only is above chance -> worth_keeping
    assert ablation_verdict(0.80, (0.80, 0.76, 0.84), without_dir1=0.79, only_dir1=0.25) == "worth_keeping"
    # Neither -> candidate_to_drop
    assert ablation_verdict(0.80, (0.80, 0.76, 0.84), without_dir1=0.79, only_dir1=0.01) == "candidate_to_drop"


def test_feature_icc_anova_ranks_signal_above_noise():
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(10), 20)
    sig = y.astype(float) + 0.05 * rng.standard_normal(len(y))
    noise = rng.standard_normal(len(y))
    X = np.column_stack([noise, sig])
    df = feature_icc_anova(X, y, ["noise", "signal"])
    assert df.iloc[0]["feature"] == "signal"
    assert df.iloc[0]["icc"] > 0.9
    assert df.iloc[0]["anova_f"] > df.iloc[1]["anova_f"]


def test_single_channel_mask_drop_and_only():
    assert len(ALL_CHANNELS) == len(CONT_CHANNELS) + len(CAT_CHANNELS)
    cont = np.ones((20, len(CONT_CHANNELS)), dtype=np.float32)
    cat = np.zeros((20, len(CAT_CHANNELS)), dtype=np.int64)

    # Drop-one continuous (piechart_flag = index 16)
    c1, k1 = apply_single_channel_mask(cont, cat, "piechart_flag", keep_only=False, mode="zero")
    assert np.all(c1[:, 16] == 0.0)
    assert np.all(c1[:, :16] == 1.0)
    assert np.all(k1 == 0)

    # Only-one categorical (held_slot = index 1)
    c2, k2 = apply_single_channel_mask(cont, cat, "held_slot", keep_only=True, mode="zero")
    assert np.all(c2 == 0.0)
    assert np.all(k2[:, 1] == 0)
    assert np.all(k2[:, 0] == CAT_UNKNOWN["pose"])
    assert np.all(k2[:, 2] == CAT_UNKNOWN["perspective"])
