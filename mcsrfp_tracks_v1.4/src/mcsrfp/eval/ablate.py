"""S6 ablation study and control transforms (SPEC 9.2, 9.3, 10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mcsrfp.features.tensorize import (
    CAMERA_VELOCITY_IDX,
    CAT_CHANNELS,
    CAT_UNKNOWN,
    CONT_CHANNELS,
)

# Exact partition of the 18 continuous + 5 categorical channels into the 7 SPEC 9.2 groups.
SIGNAL_GROUPS: dict[str, dict[str, list[int]]] = {
    "camera": {"cont": [0, 1, 2, 3, 4], "cat": []},
    "movement": {"cont": [5, 6, 7, 8, 9], "cat": []},
    "state": {"cont": [], "cat": [0, 1, 2]},
    "actions": {"cont": [10, 11, 12, 13], "cat": []},
    "inventory_ui": {"cont": [14, 15, 16], "cat": []},
    "setup": {"cont": [17], "cat": []},
    "context": {"cont": [], "cat": [3, 4]},
}

ALL_CHANNELS: list[str] = list(CONT_CHANNELS) + list(CAT_CHANNELS)


def channel_group(channel_name: str) -> str:
    """Return the parent signal group name for an individual channel."""
    if channel_name in CONT_CHANNELS:
        idx = CONT_CHANNELS.index(channel_name)
        for g, spec in SIGNAL_GROUPS.items():
            if idx in spec["cont"]:
                return g
    elif channel_name in CAT_CHANNELS:
        idx = CAT_CHANNELS.index(channel_name)
        for g, spec in SIGNAL_GROUPS.items():
            if idx in spec["cat"]:
                return g
    raise ValueError(f"Unknown channel: {channel_name!r}")


def apply_single_channel_mask(
    cont: np.ndarray,
    cat: np.ndarray,
    channel_name: str,
    *,
    keep_only: bool = False,
    mode: str = "zero",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Perturb a single individual channel (drop-one) or isolate it (keep_only=True)."""
    if channel_name not in ALL_CHANNELS:
        raise ValueError(f"Unknown channel: {channel_name!r}")
    is_cont = channel_name in CONT_CHANNELS
    idx = CONT_CHANNELS.index(channel_name) if is_cont else CAT_CHANNELS.index(channel_name)

    c_out = np.array(cont, copy=True)
    k_out = np.array(cat, copy=True)

    if keep_only:
        c_out[:] = 0.0
        for j, name in enumerate(CAT_CHANNELS):
            k_out[:, j] = CAT_UNKNOWN[name]
        if is_cont:
            c_out[:, idx] = cont[:, idx]
        else:
            k_out[:, idx] = cat[:, idx]
        return c_out, k_out

    if mode == "zero":
        if is_cont:
            c_out[:, idx] = 0.0
        else:
            k_out[:, idx] = CAT_UNKNOWN[CAT_CHANNELS[idx]]
    elif mode == "shuffle":
        rng = rng or np.random.default_rng(42)
        perm = rng.permutation(len(c_out))
        if is_cont:
            c_out[:, idx] = c_out[perm, idx]
        else:
            k_out[:, idx] = k_out[perm, idx]
    else:
        raise ValueError(f"Unknown mask mode: {mode!r}")
    return c_out, k_out


def group_n_channels(group: str) -> int:
    spec = SIGNAL_GROUPS[group]
    return len(spec["cont"]) + len(spec["cat"])


def _resolve_dropped(
    keep_groups: list[str] | None = None,
    drop_groups: list[str] | None = None,
) -> tuple[list[int], list[int]]:
    if keep_groups is not None and drop_groups is not None:
        raise ValueError("Specify at most one of keep_groups and drop_groups")
    if keep_groups is not None:
        unknown = set(keep_groups) - set(SIGNAL_GROUPS)
        if unknown:
            raise ValueError(f"Unknown signal groups: {sorted(unknown)}")
        dropped = [g for g in SIGNAL_GROUPS if g not in keep_groups]
    elif drop_groups is not None:
        unknown = set(drop_groups) - set(SIGNAL_GROUPS)
        if unknown:
            raise ValueError(f"Unknown signal groups: {sorted(unknown)}")
        dropped = list(drop_groups)
    else:
        dropped = []

    cont_idx = [i for g in dropped for i in SIGNAL_GROUPS[g]["cont"]]
    cat_idx = [i for g in dropped for i in SIGNAL_GROUPS[g]["cat"]]
    return cont_idx, cat_idx


def apply_channel_mask(
    cont: np.ndarray,
    cat: np.ndarray,
    *,
    keep_groups: list[str] | None = None,
    drop_groups: list[str] | None = None,
    mode: str = "zero",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask or shuffle selected signal groups on a (T, 18) cont + (T, 5) cat window.

    mode='zero': sets dropped continuous channels to 0.0 (median after RobustScaler)
                 and dropped categorical channels to their CAT_UNKNOWN index.
    mode='shuffle': permutes dropped channels along the time axis (permutation importance).
    """
    cont_idx, cat_idx = _resolve_dropped(keep_groups=keep_groups, drop_groups=drop_groups)
    c_out = np.array(cont, copy=True)
    k_out = np.array(cat, copy=True)
    if not cont_idx and not cat_idx:
        return c_out, k_out

    if mode == "zero":
        if cont_idx:
            c_out[:, cont_idx] = 0.0
        for j in cat_idx:
            k_out[:, j] = CAT_UNKNOWN[CAT_CHANNELS[j]]
    elif mode == "shuffle":
        rng = rng or np.random.default_rng(42)
        perm = rng.permutation(len(c_out))
        if cont_idx:
            c_out[:, cont_idx] = c_out[perm][:, cont_idx]
        if cat_idx:
            k_out[:, cat_idx] = k_out[perm][:, cat_idx]
    else:
        raise ValueError(f"Unknown mask mode: {mode!r}")
    return c_out, k_out


def apply_control_transform(
    cont: np.ndarray,
    cat: np.ndarray,
    arm: str,
    *,
    rng: np.random.Generator | None = None,
    sens_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SPEC 9.3 test-time control transforms to a single window."""
    rng = rng or np.random.default_rng(42)
    if arm == "full":
        return np.array(cont, copy=True), np.array(cat, copy=True)
    if arm == "no_setup":
        return apply_channel_mask(cont, cat, drop_groups=["setup"], mode="zero")
    if arm == "setup_only":
        return apply_channel_mask(cont, cat, keep_groups=["setup"], mode="zero")
    if arm == "shuffle_time":
        perm = rng.permutation(len(cont))
        return cont[perm].copy(), cat[perm].copy()
    if arm == "sens_scale_test":
        c_out = np.array(cont, copy=True)
        scale = float(sens_scale) if sens_scale is not None else float(rng.uniform(0.5, 2.0))
        c_out[:, CAMERA_VELOCITY_IDX] *= scale
        return c_out, np.array(cat, copy=True)
    raise ValueError(f"Unknown control arm: {arm!r}")


def ablation_verdict(
    base_dir1: float,
    base_dir1_ci: tuple[float, float, float],
    without_dir1: float,
    only_dir1: float | None = None,
    *,
    chance_dir1: float = 0.05,
) -> str:
    """SPEC 9.2 verdict rule: worth_keeping if removing it changes DIR@1%FAR by more
    than its 95% CI half-width, OR if it is above chance alone; else candidate_to_drop."""
    half_w = 0.5 * (base_dir1_ci[2] - base_dir1_ci[1])
    if abs(base_dir1 - without_dir1) > half_w:
        return "worth_keeping"
    if only_dir1 is not None and only_dir1 > chance_dir1:
        return "worth_keeping"
    return "candidate_to_drop"


def feature_icc_anova(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute per-feature ICC (between-player / total variance) and ANOVA F-value."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    groups = np.unique(y)
    n, k = len(y), len(groups)
    rows = []
    for j, name in enumerate(feature_names):
        col = X[:, j]
        tot_var = float(np.var(col))
        if tot_var <= 0.0 or not np.isfinite(tot_var):
            rows.append({"feature": name, "icc": 0.0, "anova_f": 0.0})
            continue
        grand = float(np.mean(col))
        ss_between = 0.0
        ss_within = 0.0
        for g in groups:
            vals = col[y == g]
            if len(vals) == 0:
                continue
            m = float(np.mean(vals))
            ss_between += len(vals) * (m - grand) ** 2
            ss_within += float(np.sum((vals - m) ** 2))
        icc = ss_between / (n * tot_var)
        ms_between = ss_between / max(k - 1, 1)
        ms_within = ss_within / max(n - k, 1)
        f_val = ms_between / ms_within if ms_within > 0 else float("inf")
        rows.append({"feature": name, "icc": float(icc), "anova_f": float(f_val)})
    return pd.DataFrame(rows).sort_values("icc", ascending=False).reset_index(drop=True)
