"""Masks — one place for everything (SPEC 8.1).

All functions return a bool array, True = the tick is masked (excluded from statistics;
masked ticks are not counted as zeros). Every feature function reports `n_masked`.

- discontinuity mask: the `discont` channel (SPEC 5).
- camera mask: `discont` dilated by +-3 ticks, plus ISOLATED SNAPS: ticks where
  |d_yaw| >= `snap_dyaw_deg` while |d_yaw| at ticks +-1 and +-2 is below
  `snap_neighbor_deg`. A mouse flick spreads over neighbouring ticks; a rotation applied
  by the game does not (premise, it is an assumption — `no_snap_mask` is an ablation arm).
- speed mask: `discont` ticks and the next tick.
"""
from __future__ import annotations

import numpy as np


def dilate(mask: np.ndarray, n: int) -> np.ndarray:
    """Bool dilation by n ticks on each side."""
    mask = np.asarray(mask, dtype=bool)
    if n <= 0:
        return mask.copy()
    out = mask.copy()
    idx = np.flatnonzero(mask)
    for d in range(1, n + 1):
        out[np.clip(idx - d, 0, len(mask) - 1)] = True
        out[np.clip(idx + d, 0, len(mask) - 1)] = True
    return out


def d_yaw(yaw: np.ndarray) -> np.ndarray:
    """One-tick yaw difference; d[0] = 0. Yaw is unwrapped, so no wraparound fix needed."""
    d = np.diff(np.asarray(yaw, dtype=np.float64))
    return np.concatenate([[0.0], d])


def isolated_snaps(yaw: np.ndarray, snap_deg: float = 85.0,
                   neighbor_deg: float = 15.0) -> np.ndarray:
    """Ticks where a >=snap_deg one-tick rotation is the only rotation >= neighbor_deg
    within +-2 ticks."""
    d = np.abs(d_yaw(yaw))
    snapped = d >= snap_deg
    big = (d >= neighbor_deg).astype(np.int64)
    neighbors_big = np.convolve(big, np.ones(5, dtype=np.int64), mode="same")
    return snapped & (neighbors_big == 1)


def discontinuity_mask(arrays: dict) -> np.ndarray:
    return np.asarray(arrays["discont"], dtype=bool)


def camera_mask(arrays: dict, *, discont_dilate_ticks: int = 3,
                snap_dyaw_deg: float = 85.0, snap_neighbor_deg: float = 15.0,
                snap_mask: bool = True) -> np.ndarray:
    m = dilate(discontinuity_mask(arrays), discont_dilate_ticks)
    if snap_mask:
        m = m | isolated_snaps(arrays["yaw"], snap_dyaw_deg, snap_neighbor_deg)
    return m


def speed_mask(arrays: dict, *, extra_ticks_after_discont: int = 1) -> np.ndarray:
    m = discontinuity_mask(arrays).copy()
    idx = np.flatnonzero(m)
    for d in range(1, extra_ticks_after_discont + 1):
        later = idx + d
        later = later[later < len(m)]
        m[later] = True
    return m


def n_masked(mask: np.ndarray) -> int:
    return int(np.asarray(mask, dtype=bool).sum())
