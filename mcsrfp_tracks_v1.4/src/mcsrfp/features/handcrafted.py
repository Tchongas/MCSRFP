"""Hand-crafted features v0: one row per run (SPEC 8.2, used by the M0 baseline).

Computed overall and per world (overworld/nether/end -> suffixes _ow/_n/_e) on unmasked
ticks, with `visited_<world>` flags. Run length and phase timestamps are deliberately
excluded (they encode seed and skill). Rates are per minute of the segment's tick span.

Camera statistics use the camera mask (discont +-3 ticks + isolated snaps); speed
statistics use the speed mask (discont + next tick). Every group reports `n_masked`.
"""
from __future__ import annotations

import numpy as np

from .masks import camera_mask, d_yaw, n_masked, speed_mask

WORLD_SUFFIX = {0: "_ow", 1: "_n", 2: "_e"}
TICKS_PER_MIN = 1200.0


def _pct(v: np.ndarray, ps=(50, 90, 99)) -> list[float]:
    if v.size == 0:
        return [0.0] * len(ps)
    return [float(np.percentile(v, p)) for p in ps]


def _stats(v: np.ndarray, prefix: str, out: dict) -> None:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        out.update({f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0, f"{prefix}_p50": 0.0,
                    f"{prefix}_p90": 0.0, f"{prefix}_p99": 0.0})
        return
    p50, p90, p99 = _pct(v)
    out.update({f"{prefix}_mean": float(v.mean()), f"{prefix}_std": float(v.std()),
                f"{prefix}_p50": p50, f"{prefix}_p90": p90, f"{prefix}_p99": p99})


def _kurtosis(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=np.float64)
    if v.size < 4 or v.std() == 0:
        return 0.0
    m = (v - v.mean()) ** 4
    return float(m.mean() / (v.std() ** 4) - 3.0)


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum()) if p.size else 0.0


def _rate(count: float, n_ticks: int) -> float:
    return float(count * TICKS_PER_MIN / max(n_ticks, 1))


def _camera_feats(arrays: dict, sel: np.ndarray, cm: np.ndarray,
                  prefix: str, out: dict) -> None:
    yaw, pitch = arrays["yaw"], arrays["pitch"]
    use = sel & ~cm
    dy, dp = np.abs(d_yaw(yaw))[use], np.abs(d_yaw(pitch))[use]
    _stats(dy, f"{prefix}dyaw", out)
    _stats(dp, f"{prefix}dpitch", out)
    out[f"{prefix}dyaw_kurt"] = _kurtosis(dy)
    out[f"{prefix}dyaw_gt5_frac"] = float((dy > 5).mean()) if dy.size else 0.0
    out[f"{prefix}dyaw_gt20_frac"] = float((dy > 20).mean()) if dy.size else 0.0
    d2 = np.abs(np.diff(yaw, n=2))
    d2 = d2[use[1:-1]] if d2.size else d2
    out[f"{prefix}d2yaw_p50"], out[f"{prefix}d2yaw_p90"] = _pct(d2, (50, 90))
    out[f"{prefix}pitch_mean"] = float(pitch[use].mean()) if use.any() else 0.0
    out[f"{prefix}pitch_std"] = float(pitch[use].std()) if use.any() else 0.0
    n = max(int(sel.sum()), 1)
    out[f"{prefix}look_write_frac"] = float(arrays["look_updated"][sel].sum() / n)
    out[f"{prefix}n_cam_masked"] = n_masked(sel & cm)


def _movement_feats(arrays: dict, sel: np.ndarray, sm: np.ndarray,
                    prefix: str, out: dict) -> None:
    use = sel & ~sm
    dx = np.abs(d_yaw(arrays["x"]))
    dz = np.abs(d_yaw(arrays["z"]))
    dy = np.abs(d_yaw(arrays["y"]))
    hspeed = np.hypot(dx, dz)[use]
    _stats(hspeed, f"{prefix}hspeed", out)
    n = max(int(sel.sum()), 1)
    out[f"{prefix}no_pos_write_frac"] = float(1.0 - arrays["pos_updated"][sel].sum() / n)
    out[f"{prefix}vspeed_std"] = float(dy[use].std()) if use.any() else 0.0
    pose = arrays["pose"][sel]
    for code in range(8):
        out[f"{prefix}pose_{code}_frac"] = float((pose == code).mean()) if pose.size else 0.0
    out[f"{prefix}pose_other_frac"] = float(((pose > 7) | (pose < 0)).mean()) if pose.size else 0.0
    out[f"{prefix}n_speed_masked"] = n_masked(sel & sm)


def _event_ticks_in(events: dict, name: str, sel_ticks: tuple[int, int]) -> np.ndarray:
    """Absolute ticks of event `name` inside [first, last] (inclusive)."""
    ev = events.get(name)
    if ev is None or len(ev) == 0:
        return np.empty(0, dtype=np.int64)
    t = ev[:, 0].astype(np.int64)
    return t[(t >= sel_ticks[0]) & (t <= sel_ticks[1])]


def _action_feats(arrays: dict, events: dict, sel: np.ndarray, tick0: int,
                  prefix: str, out: dict) -> None:
    n = max(int(sel.sum()), 1)
    t0, t1 = int(arrays["tick"][np.argmax(sel)]), int(arrays["tick"][len(sel) - 1 - np.argmax(sel[::-1])])
    swing = _event_ticks_in(events, "swing", (t0, t1))
    out[f"{prefix}swing_per_min"] = _rate(len(swing), n)
    gaps = np.diff(np.sort(swing)) if len(swing) > 1 else np.empty(0)
    out[f"{prefix}swing_gap_mean"] = float(gaps.mean()) if gaps.size else 0.0
    p50, p90 = _pct(gaps, (50, 90))
    out[f"{prefix}swing_gap_p50"], out[f"{prefix}swing_gap_p90"] = p50, p90
    use_ev = events.get("use")
    n_use = 0
    if use_ev is not None and len(use_ev):
        t = _event_ticks_in(events, "use", (t0, t1))
        flags = use_ev[(use_ev[:, 0] >= t0) & (use_ev[:, 0] <= t1), 1]
        n_use = int(((flags & 4) == 0).sum())  # use-start = not a 'finished' event
    out[f"{prefix}use_start_per_min"] = _rate(n_use, n)
    out[f"{prefix}blockprog_per_min"] = _rate(len(_event_ticks_in(events, "block_progress", (t0, t1))), n)
    out[f"{prefix}attackreset_per_min"] = _rate(len(_event_ticks_in(events, "attack_reset", (t0, t1))), n)


def _hotbar_feats(arrays: dict, sel: np.ndarray, prefix: str, out: dict) -> None:
    slot = arrays["held_slot"][sel]
    n = max(int(sel.sum()), 1)
    seen = slot >= 0
    occ = np.bincount(np.clip(slot[seen], 0, 8), minlength=9)
    out[f"{prefix}slot_entropy"] = _entropy(occ)
    changes = np.flatnonzero(np.diff(slot)) + 1
    out[f"{prefix}slot_switch_per_min"] = _rate(len(changes), n)
    transitions = slot[changes - 1] * 16 + slot[changes]
    tc = np.bincount(np.clip(transitions[transitions >= 0], 0, 16 * 16 - 1), minlength=256)
    out[f"{prefix}slot_transition_entropy"] = _entropy(tc)


def _inventory_feats(arrays: dict, events: dict, sel: np.ndarray,
                     prefix: str, out: dict) -> None:
    n = max(int(sel.sum()), 1)
    t0, t1 = int(arrays["tick"][np.argmax(sel)]), int(arrays["tick"][len(sel) - 1 - np.argmax(sel[::-1])])
    out[f"{prefix}inv_per_min"] = _rate(len(_event_ticks_in(events, "inventory", (t0, t1))), n)
    cont = events.get("container")
    opens, open_times = 0, []
    if cont is not None and len(cont):
        t = cont[:, 0]
        inside = (t >= t0) & (t <= t1)
        types = cont[inside, 1]
        ts = t[inside]
        opens = int(((types != 255) & (types != 254)).sum())
        open_t = ts[(types != 255) & (types != 254)]
        close_t = ts[types == 255]
        for ot in open_t:
            later = close_t[close_t > ot]
            if later.size:
                open_times.append(int(later[0] - ot))
    out[f"{prefix}container_open_per_min"] = _rate(opens, n)
    out[f"{prefix}container_open_ticks_mean"] = float(np.mean(open_times)) if open_times else 0.0
    out[f"{prefix}piechart_per_min"] = _rate(len(_event_ticks_in(events, "pie_chart", (t0, t1))), n)


def _setup_feats(arrays: dict, sel: np.ndarray, prefix: str, out: dict) -> None:
    rd = arrays["render_distance"][sel].astype(np.float64)
    seen = rd >= 0
    if not seen.any():
        out.update({f"{prefix}rd_first": -1.0, f"{prefix}rd_mean": -1.0, f"{prefix}rd_min": -1.0,
                    f"{prefix}rd_max": -1.0, f"{prefix}rd_changes": 0.0})
        return
    vals = rd[seen]
    out[f"{prefix}rd_first"] = float(vals[0])
    out[f"{prefix}rd_mean"] = float(vals.mean())
    out[f"{prefix}rd_min"] = float(vals.min())
    out[f"{prefix}rd_max"] = float(vals.max())
    out[f"{prefix}rd_changes"] = float((np.diff(vals) != 0).sum())


def compute_run_features(arrays: dict, events: dict, *, snap_mask: bool = True,
                         discont_dilate_ticks: int = 3, snap_dyaw_deg: float = 85.0,
                         snap_neighbor_deg: float = 15.0,
                         extra_ticks_after_discont: int = 1) -> dict[str, float]:
    """One feature row for a whole run: overall (`f_`) and per world (`f<suffix>_`)."""
    cm = camera_mask(arrays, discont_dilate_ticks=discont_dilate_ticks,
                     snap_dyaw_deg=snap_dyaw_deg, snap_neighbor_deg=snap_neighbor_deg,
                     snap_mask=snap_mask)
    sm = speed_mask(arrays, extra_ticks_after_discont=extra_ticks_after_discont)
    world = arrays["world"]
    out: dict[str, float] = {}
    segments = [("", np.ones(len(world), dtype=bool))]
    for wid, suffix in WORLD_SUFFIX.items():
        sel = world == wid
        out[f"visited{suffix}"] = float(sel.any())
        segments.append((suffix, sel))
    tick0 = int(arrays["tick"][0])
    for suffix, sel in segments:
        p = f"f{suffix}_" if suffix else "f_"
        _camera_feats(arrays, sel, cm, p, out)
        _movement_feats(arrays, sel, sm, p, out)
        _action_feats(arrays, events, sel, tick0, p, out)
        _hotbar_feats(arrays, sel, p, out)
        _inventory_feats(arrays, events, sel, p, out)
        _setup_feats(arrays, sel, p, out)
    return out


# feature-name groups for ablation arms (SPEC 9.2/9.3)
def group_of_feature(name: str) -> str:
    n = name.split("_", 2)[-1] if name.startswith("f_") else name
    if n.startswith(("dyaw", "dpitch", "d2yaw", "pitch", "look_write", "n_cam")):
        return "camera"
    if n.startswith(("hspeed", "vspeed", "no_pos_write", "pose", "n_speed")):
        return "movement"
    if n.startswith("pose"):
        return "movement"
    if n.startswith(("swing", "use_start", "blockprog", "attackreset")):
        return "actions"
    if n.startswith("slot"):
        return "hotbar"
    if n.startswith(("inv", "container", "piechart")):
        return "inventory"
    if n.startswith("rd_"):
        return "setup"
    if n.startswith("visited"):
        return "context"
    return "other"


FEATURE_GROUPS = ["camera", "movement", "actions", "hotbar", "inventory", "setup", "context", "other"]
