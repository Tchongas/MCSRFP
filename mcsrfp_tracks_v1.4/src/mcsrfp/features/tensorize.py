"""Per-run float16 tensor cache (SPEC 8.3, S4).

Channels — all position-free and seed-invariant:

continuous (18, float16):
  camera     d_yaw, d_pitch, pitch, look_updated, cam_mask
  movement   hspeed, vspeed, accel, pos_updated, speed_mask
  actions    swing, use, block_progress, attack_reset        (event flags per tick)
  inventory  inventory_flag, container_open, pie_chart_flag  (container_open = state)
  setup      render_distance (time-varying)
categorical (5, int16; -1 stored as -1 and remapped to the 'unknown' index by the
dataset): pose, held_slot, perspective, world, phase_id (8 = none).

Masks: cam_mask / speed_mask are channels; `mask` = their union, stored separately for
the >30%-masked crop rule. All non-mask continuous channels are zeroed at masked ticks
("masked ticks are zero; the mask channels tell the network where").
Cache layout: data/tensors/<manifest_hash>/<run_id>.npz {cont, cat, mask}.
"""
from __future__ import annotations

import numpy as np

from .masks import camera_mask, d_yaw, speed_mask

CONT_CHANNELS = [
    "d_yaw", "d_pitch", "pitch", "look_updated", "cam_mask",
    "hspeed", "vspeed", "accel", "pos_updated", "speed_mask",
    "swing", "use", "blockprog", "attackreset",
    "inv_flag", "container_open", "piechart_flag",
    "render_distance",
]
CAMERA_VELOCITY_IDX = [CONT_CHANNELS.index(c) for c in ("d_yaw", "d_pitch")]
CAT_CHANNELS = ["pose", "held_slot", "perspective", "world", "phase_id"]
# index used by the embedding tables for 'none'/'unseen' (spec: phase index 8 = none)
CAT_UNKNOWN = {"pose": 8, "held_slot": 9, "perspective": 3, "world": 3, "phase_id": 8}
MASK_CH_IDX = [CONT_CHANNELS.index(c) for c in ("cam_mask", "speed_mask")]

# Lean 16-channel subset (drops 7 zero-impact/shortcut channels: pitch, cam_mask,
# use, piechart_flag, render_distance, world, phase_id). Keeps movement pending retrain test.
LEAN_CONT_CHANNELS = [
    "d_yaw", "d_pitch", "look_updated",
    "hspeed", "vspeed", "accel", "pos_updated", "speed_mask",
    "swing", "blockprog", "attackreset",
    "inv_flag", "container_open",
]
LEAN_CAT_CHANNELS = ["pose", "held_slot", "perspective"]
LEAN_CONT_IDX = [CONT_CHANNELS.index(c) for c in LEAN_CONT_CHANNELS]
LEAN_CAT_IDX = [CAT_CHANNELS.index(c) for c in LEAN_CAT_CHANNELS]
LEAN_CAT_VOCAB = [9, 10, 4]


def _event_flags(n: int, tick0: int, events: dict, name: str) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    ev = events.get(name)
    if ev is None or len(ev) == 0:
        return out
    idx = ev[:, 0].astype(np.int64) - tick0
    idx = idx[(idx >= 0) & (idx < n)]
    out[idx] = 1.0
    return out


def _container_open_state(n: int, tick0: int, events: dict) -> np.ndarray:
    """1 between a container-open event (type not 254/255) and the next close (255)."""
    out = np.zeros(n, dtype=np.float32)
    ev = events.get("container")
    if ev is None or len(ev) == 0:
        return out
    state, t_prev = 0.0, 0
    for t, ctype in ev[:, :2]:
        i = int(t) - tick0
        if not (0 <= i < n):
            continue
        if state:
            out[t_prev:i] = 1.0
        if ctype == 255:      # closed
            state, t_prev = 0.0, i
        elif ctype != 254:    # 254 = inventory itself, not a container open
            state, t_prev = 1.0, i
    if state:
        out[t_prev:] = 1.0
    return out


def tensorize_run(arrays: dict, events: dict, *, snap_mask: bool = True,
                  discont_dilate_ticks: int = 3, snap_dyaw_deg: float = 85.0,
                  snap_neighbor_deg: float = 15.0,
                  extra_ticks_after_discont: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cont (T,18) f16, cat (T,5) i16, mask (T,) bool) for one run."""
    n = len(arrays["tick"])
    tick0 = int(arrays["tick"][0])
    cm = camera_mask(arrays, discont_dilate_ticks=discont_dilate_ticks,
                     snap_dyaw_deg=snap_dyaw_deg, snap_neighbor_deg=snap_neighbor_deg,
                     snap_mask=snap_mask)
    sm = speed_mask(arrays, extra_ticks_after_discont=extra_ticks_after_discont)
    mask = cm | sm

    dx, dy, dz = d_yaw(arrays["x"]), d_yaw(arrays["y"]), d_yaw(arrays["z"])
    hspeed = np.hypot(dx, dz)
    accel = np.abs(np.diff(hspeed, prepend=hspeed[:1]))
    cont = np.stack([
        d_yaw(arrays["yaw"]), d_yaw(arrays["pitch"]), arrays["pitch"],
        arrays["look_updated"].astype(np.float32), cm.astype(np.float32),
        hspeed, dy, accel, arrays["pos_updated"].astype(np.float32), sm.astype(np.float32),
        _event_flags(n, tick0, events, "swing"),
        _event_flags(n, tick0, events, "use"),
        _event_flags(n, tick0, events, "block_progress"),
        _event_flags(n, tick0, events, "attack_reset"),
        _event_flags(n, tick0, events, "inventory"),
        _container_open_state(n, tick0, events),
        _event_flags(n, tick0, events, "pie_chart"),
        arrays["render_distance"].astype(np.float32),
    ], axis=1).astype(np.float32)
    # masked ticks are zero in the non-mask continuous channels
    keep = [i for i in range(cont.shape[1]) if i not in MASK_CH_IDX]
    cont[np.ix_(np.flatnonzero(mask), keep)] = 0.0

    cat = np.stack([arrays[c].astype(np.int16) for c in CAT_CHANNELS], axis=1)
    return cont.astype(np.float16), cat, mask


def write_tensor(npz_path, cont: np.ndarray, cat: np.ndarray, mask: np.ndarray) -> None:
    np.savez_compressed(npz_path, cont=cont.astype(np.float16),
                        cat=cat.astype(np.int16), mask=mask.astype(bool))


def load_tensor(npz_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(npz_path) as z:
        return z["cont"], z["cat"], z["mask"]
