"""Track validation and the angle-semantics diagnostic.

Note on the 'drift check' from SPEC.md v0.2: comparing integrated state to absolute
records only measures drift if the encoder re-anchors periodically. Absolute look/pos
records also carry real motion (there is no look-only delta type), so the residual at
those records is NOT a drift measure by itself. We therefore report the jump distribution
at absolute position records (`abs_pos_jump_blocks`) and plausibility checks instead.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .angles import wrap180
from .builder import TrackResult


def _dilate(flag: np.ndarray, k: int) -> np.ndarray:
    """Grow a boolean mask by k ticks on each side."""
    out = flag.copy()
    for s in range(1, k + 1):  # shifts, so the result always has the input's length
        out[s:] |= flag[:-s]
        out[:-s] |= flag[s:]
    return out


def validate_track(result: TrackResult, near_ticks: int = 3, max_fast_steps: int = 10) -> dict[str, Any]:
    """Plausibility statistics for one built track. `warnings` is a list of strings.

    `discont` marks teleports, portal/world changes and fast steps; `fast_step` marks only the
    one-tick steps faster than the builder's speed limit. Yaw jumps are reported three ways:
    over all ticks, away from `discont` ticks, and away from `discont` +/- near_ticks (portal
    rotations may land a tick or two away from the flagged position jump).
    """
    a = result.arrays
    n = len(a["tick"])
    warnings: list[str] = []
    out: dict[str, Any] = {"n_ticks": n, "minutes": n / 1200.0}
    if n < 2:
        return {**out, "warnings": ["too_short"]}

    disc = a["discont"]
    fast = a["fast_step"] if "fast_step" in a else np.zeros(n, dtype=bool)
    teleport = disc & ~fast
    xyz = np.stack([a["x"], a["y"], a["z"]], axis=1).astype(np.float64)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)  # step[j]: tick j -> j+1
    speeds = step[~teleport[1:]]
    out["max_speed_blocks_per_tick"] = float(speeds.max()) if speeds.size else 0.0
    out["n_fast_steps"] = int(fast.sum())
    out["n_teleports"] = int(teleport.sum())
    out["n_discontinuities"] = int(disc.sum())

    writes = np.flatnonzero(a["pos_updated"])
    examples = []
    for i in np.flatnonzero(fast)[:5]:
        prev = writes[writes < i]
        examples.append({
            "tick": int(a["tick"][i]),
            "step_blocks": round(float(step[i - 1]), 2),
            "dy": round(float(xyz[i, 1] - xyz[i - 1, 1]), 2),
            "gap_ticks": int(i - prev[-1]) if prev.size else None,  # ticks since the previous position write
            "pos_updated": bool(a["pos_updated"][i]),
            "world": int(a["world"][i]),
            "phase": int(a["phase_id"][i]) if "phase_id" in a else None,
        })
    out["fast_step_examples"] = examples

    yaw = a["yaw"].astype(np.float64)
    dyaw = np.diff(yaw)
    absd = np.abs(dyaw)
    out["max_abs_dyaw_deg"] = float(absd.max())
    out["n_dyaw_gt_180"] = int((absd > 180.0).sum())
    away = ~disc[1:]
    out["max_abs_dyaw_nondiscont_deg"] = float(absd[away].max()) if away.any() else 0.0
    out["n_dyaw_ge90_nondiscont"] = int((absd[away] >= 90.0).sum())
    at_disc = absd[~away]
    out["max_abs_dyaw_at_discont_deg"] = float(at_disc.max()) if at_disc.size else 0.0
    far = ~_dilate(disc, near_ticks)[1:]
    out["max_abs_dyaw_far_deg"] = float(absd[far].max()) if far.any() else 0.0
    out["n_dyaw_ge90_far"] = int((absd[far] >= 90.0).sum())
    big = np.flatnonzero(far & (absd >= 90.0))[:5]
    out["big_yaw_examples"] = [
        {
            "tick": int(a["tick"][j + 1]),
            "dyaw": round(float(dyaw[j]), 1),
            "world": int(a["world"][j + 1]),
            "phase": int(a["phase_id"][j + 1]) if "phase_id" in a else None,
        }
        for j in big
    ]

    pitch = a["pitch"].astype(np.float64)
    out["pitch_min"] = float(pitch.min())
    out["pitch_max"] = float(pitch.max())
    out["pitch_out_of_range_frac"] = float((np.abs(pitch) > 90.5).mean())
    out["look_updated_frac"] = float(a["look_updated"].mean())
    out["pos_updated_frac"] = float(a["pos_updated"].mean())

    if out["n_fast_steps"] > max_fast_steps:
        warnings.append("many_fast_steps")
    if out["pitch_out_of_range_frac"] > 0.001:
        warnings.append("pitch_out_of_range")
    if out["look_updated_frac"] < 0.05:
        warnings.append("almost_no_camera_updates")
    out["warnings"] = warnings
    return out


def diagnose_angle_semantics(records: Iterable[dict[str, Any]], min_votes: int = 20) -> dict[str, Any]:
    """Decide whether yaw/pitch in PLAYER_POSITION_DELTA (type 14) are absolute or deltas.

    For each type-14 record within 2 ticks after an absolute camera record (types 1/2/3),
    compare the raw value with (a) the last absolute value and (b) zero. If the field is an
    absolute angle it will be close to the last absolute value; if it is a delta it will be
    close to zero. Only axes where the last absolute value is > 10 degrees are used, so the
    two hypotheses are distinguishable. Raw units are hundredths of a degree.
    """
    last_abs: tuple[int, int, int] | None = None  # (tick, yaw_raw, pitch_raw)
    votes_abs = votes_delta = 0
    n14 = 0
    pitch_over_9000 = 0
    for rec in records:
        tid = rec["type_id"]
        p = rec["payload"]
        t = rec["tick"]
        if tid in (1, 2, 3):
            last_abs = (t, p["yaw"], p["pitch"])
        elif tid == 14:
            n14 += 1
            if abs(p["pitch"]) > 9000:
                pitch_over_9000 += 1
            if last_abs is None or t - last_abs[0] > 2:
                continue
            _, ly, lp = last_abs
            if abs(lp) >= abs(ly):
                axis_last, axis_raw = lp, p["pitch"]
                err_abs = abs(axis_raw - axis_last)
            else:
                axis_last, axis_raw = ly, p["yaw"]
                err_abs = abs(float(wrap180(((axis_raw - axis_last) * 0.01))) * 100.0)
            if abs(axis_last) < 1000:
                continue
            err_delta = abs(axis_raw)
            if err_abs < err_delta:
                votes_abs += 1
            else:
                votes_delta += 1
    total = votes_abs + votes_delta
    if total < min_votes:
        verdict = "insufficient"
    elif votes_abs >= 4 * max(votes_delta, 1):
        verdict = "absolute"
    elif votes_delta >= 4 * max(votes_abs, 1):
        verdict = "delta"
    else:
        verdict = "ambiguous"
    return {
        "verdict": verdict,
        "votes_absolute": votes_abs,
        "votes_delta": votes_delta,
        "n_type14": n14,
        "frac_pitch_raw_over_9000": (pitch_over_9000 / n14) if n14 else None,
    }
