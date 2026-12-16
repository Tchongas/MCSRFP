"""Build a per-tick track for ONE player from decoded .rrf records.

Input: an iterable of record dicts as produced by rrf.records.decode_chunk
({"tick", "type_id", "payload", ...}), already filtered to ONE player's chunks and
kept in recording order (never sort: 1-tick regressions are real).

Output: arrays on a 20 Hz grid (forward-filled state), sparse event arrays, a header and
diagnostics. See SPEC.md section 4 and 5.

Angle semantics: the format notes do not say whether yaw/pitch in PLAYER_POSITION_DELTA
(type 14) are deltas or absolute values. On real replays they are absolute (default).
`BuildConfig.angle_mode` still selects the interpretation, and
`validate.diagnose_angle_semantics` re-tests it on any dataset.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import numpy as np

from .angles import nearest_equivalent
from .truncate import QUIT_PAUSE_TICKS, find_quit_tick

BUILDER_VERSION = "0.3.0"
POS_UNIT = 1.0 / 4096.0  # blocks per delta unit
ANGLE_UNIT = 0.01  # degrees per i16 unit

# event name -> (width, {type_id: extractor(payload) -> tuple of ints})
EVENT_SPECS: dict[str, tuple[int, dict[int, Callable[[dict[str, Any]], tuple[int, ...]]]]] = {
    "swing": (1, {18: lambda p: (p["hand"],)}),
    "use": (1, {11: lambda p: (p["flags"],)}),
    "inventory": (4, {64: lambda p: (p["slot"], p["item"], p["count"], p["durability"])}),
    "container": (2, {16: lambda p: (p["container_type"], p["slots"])}),
    "pie_chart": (1, {21: lambda p: (p["count"],)}),
    "block_progress": (1, {28: lambda p: (p["progress"],), 33: lambda p: (p["progress"],)}),
    "portal": (1, {17: lambda p: (p["active"],)}),
    "render_distance": (1, {19: lambda p: (p["distance"],)}),
    "effect": (3, {12: lambda p: (p["effect"], p["amplifier"], p["duration"])}),
    "pause": (1, {7: lambda p: (p["paused"],)}),
    "attack_reset": (1, {20: lambda p: (0,)}),
}

# forward-filled per-tick state channels: name -> (type_id, payload field)
STEP_SPECS: dict[str, tuple[int, str]] = {
    "pose": (5, "pose"),
    "held_slot": (13, "slot"),
    "perspective": (9, "perspective"),
    "health": (10, "health"),
    "render_distance": (19, "distance"),
}

POSE_TYPES = {1, 2, 3, 4, 8, 14, 15}
EVENT_BY_TYPE: dict[int, list[tuple[str, Callable[[dict[str, Any]], tuple[int, ...]]]]] = {}
for _name, (_w, _ex) in EVENT_SPECS.items():
    for _tid, _fn in _ex.items():
        EVENT_BY_TYPE.setdefault(_tid, []).append((_name, _fn))
STEP_BY_TYPE: dict[int, list[tuple[str, str]]] = {}
for _name, (_tid, _field) in STEP_SPECS.items():
    STEP_BY_TYPE.setdefault(_tid, []).append((_name, _field))

USED_TYPES: frozenset[int] = frozenset(POSE_TYPES | set(EVENT_BY_TYPE) | set(STEP_BY_TYPE))

# Records that integrate position/camera state. Only these are clamped when their tick goes
# backwards (see build_track). Events and state channels keep their own stamped tick.
STATE_TYPES: frozenset[int] = frozenset({1, 2, 3, 4, 14, 15})


class EmptyTrackError(ValueError):
    """Raised when a player has no usable pose records (e.g. metadata-only players)."""


@dataclass(frozen=True)
class BuildConfig:
    # Interpretation of yaw/pitch in PLAYER_POSITION_DELTA (type 14). UNVERIFIED default.
    # Measured on real replays (first 5 files, 10 runs): the yaw/pitch fields of type 14 are
    # ABSOLUTE angles. `diagnose_angle_semantics` returned 'absolute' on every run.
    angle_mode: Literal["delta", "absolute"] = "absolute"
    teleport_blocks: float = 10.0  # absolute-record jump above this => discontinuity
    # A player cannot move this fast under their own power (terminal fall speed is ~3.92
    # blocks/tick), so a larger one-tick step is a teleport-like event (pearl, portal, pause in
    # position records) and is flagged in `discont` and `fast_step`.
    max_speed: float = 4.0
    quit_pause_ticks: int = QUIT_PAUSE_TICKS


@dataclass
class TrackResult:
    arrays: dict[str, np.ndarray]
    events: dict[str, np.ndarray]  # each (n, 1 + width); column 0 is the absolute tick
    header: dict[str, Any]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _abs_angles(p: dict[str, Any], yaw: float | None, pitch: float | None) -> tuple[float, float]:
    new_yaw = p["yaw"] * ANGLE_UNIT
    ref = yaw if yaw is not None else 0.0
    return nearest_equivalent(new_yaw, ref), p["pitch"] * ANGLE_UNIT


def _ffill_index(written: np.ndarray) -> np.ndarray:
    """For each position, index of the latest written position at or before it, else -1."""
    idx = np.where(written, np.arange(len(written)), -1)
    return np.maximum.accumulate(idx)


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def build_track(
    records: Iterable[dict[str, Any]],
    cfg: BuildConfig = BuildConfig(),
    last_tick: int | None = None,
) -> TrackResult:
    """Build a track. `last_tick` lets a caller that pre-filtered records supply the
    final tick of the player's whole recording (needed by the quit-pause rule)."""
    collected: list[tuple[int, int, dict[str, Any]]] = []
    max_tick = last_tick
    regressions = 0  # position/camera records stamped earlier than their predecessor
    max_regression = 0
    event_regressions = 0  # events and state channels stamped earlier than the latest seen
    max_event_regression = 0
    prev_state: int | None = None
    prev_event: int | None = None
    for rec in records:
        t = rec["tick"]
        if max_tick is None or t > max_tick:
            max_tick = t
        tid = rec["type_id"]
        if tid in USED_TYPES:
            if tid in STATE_TYPES:
                if prev_state is not None and t < prev_state:
                    # Position/camera records are integrated in recording order, so one stamped
                    # earlier than its predecessor carries the LATER state. Placing it at its
                    # stamped tick would put future state into the past; treat it as happening
                    # at the running tick.
                    regressions += 1
                    max_regression = max(max_regression, prev_state - t)
                    t = prev_state
                prev_state = t
            else:
                # Events and state channels (pose, hotbar slot, ...) keep their own tick: moving
                # a late-written event would corrupt its timing.
                if prev_event is not None and t < prev_event:
                    event_regressions += 1
                    max_event_regression = max(max_event_regression, prev_event - t)
                prev_event = t if prev_event is None else max(prev_event, t)
            collected.append((t, tid, rec["payload"]))
    if not collected or max_tick is None:
        raise EmptyTrackError("no usable records")

    tick0 = min(t for t, _, _ in collected)
    pause_events = [(t, bool(p["paused"])) for t, tid, p in collected if tid == 7]
    quit_tick = find_quit_tick(pause_events, max_tick, cfg.quit_pause_ticks)
    end_tick = max_tick + 1 if quit_tick is None else quit_tick
    n = end_tick - tick0
    if n <= 0:
        raise EmptyTrackError("empty tick range after truncation")

    xs = np.full(n, np.nan)
    ys = np.full(n, np.nan)
    zs = np.full(n, np.nan)
    yaws = np.full(n, np.nan)
    pitches = np.full(n, np.nan)
    worlds = np.full(n, -1, dtype=np.int16)
    pos_flag = np.zeros(n, dtype=bool)
    look_flag = np.zeros(n, dtype=bool)
    discont = np.zeros(n, dtype=bool)
    step_buf: dict[str, list[tuple[int, int]]] = {k: [] for k in STEP_SPECS}
    ev_buf: dict[str, list[tuple[int, ...]]] = {k: [] for k in EVENT_SPECS}

    x = y = z = None
    yaw = pitch = None
    world = -1
    jumps: list[float] = []
    orphan_pos = orphan_angle = n_remove = 0

    for t, tid, p in collected:
        if t >= end_tick:
            continue
        i = t - tick0
        pos_touched = look_touched = False

        if tid in (1, 2, 4):  # absolute position
            nx, ny, nz = p["x"], p["y"], p["z"]
            if x is not None:
                jump = float(np.sqrt((nx - x) ** 2 + (ny - y) ** 2 + (nz - z) ** 2))
                jumps.append(jump)
                if jump > cfg.teleport_blocks or p["world"] != world:
                    discont[i] = True
            if tid == 1:
                discont[i] = True
            x, y, z, world = nx, ny, nz, p["world"]
            pos_touched = True
            if tid in (1, 2):
                yaw, pitch = _abs_angles(p, yaw, pitch)
                look_touched = True
        elif tid == 3:  # absolute look
            world = p["world"]
            yaw, pitch = _abs_angles(p, yaw, pitch)
            look_touched = True
        elif tid in (14, 15):  # deltas
            if x is None:
                orphan_pos += 1
            else:
                x += p["dx"] * POS_UNIT
                y += p["dy"] * POS_UNIT
                z += p["dz"] * POS_UNIT
                pos_touched = True
            if tid == 14:
                if cfg.angle_mode == "absolute":
                    yaw, pitch = _abs_angles(p, yaw, pitch)
                    look_touched = True
                elif yaw is None:
                    orphan_angle += 1
                else:
                    yaw += p["yaw"] * ANGLE_UNIT
                    pitch += p["pitch"] * ANGLE_UNIT
                    look_touched = True
        elif tid == 8:
            n_remove += 1

        if pos_touched or look_touched:
            xs[i] = x if x is not None else np.nan
            ys[i] = y if y is not None else np.nan
            zs[i] = z if z is not None else np.nan
            yaws[i] = yaw if yaw is not None else np.nan
            pitches[i] = pitch if pitch is not None else np.nan
            worlds[i] = world
            pos_flag[i] |= pos_touched
            look_flag[i] |= look_touched

        for name, fld in STEP_BY_TYPE.get(tid, ()):
            step_buf[name].append((i, int(p[fld])))
        for name, extract in EVENT_BY_TYPE.get(tid, ()):
            ev_buf[name].append((t, *(int(v) for v in extract(p))))

    # forward-fill pose snapshots
    written = pos_flag | look_flag
    src = _ffill_index(written)
    ok = src >= 0

    def fill(a: np.ndarray, fill_value: float) -> np.ndarray:
        out = np.full(n, fill_value, dtype=a.dtype)
        out[ok] = a[src[ok]]
        return out

    x_f, y_f, z_f = fill(xs, np.nan), fill(ys, np.nan), fill(zs, np.nan)
    yaw_f, pitch_f = fill(yaws, np.nan), fill(pitches, np.nan)
    world_f = fill(worlds, -1)
    valid = ok & np.isfinite(x_f) & np.isfinite(yaw_f) & np.isfinite(pitch_f)
    if not valid.any():
        raise EmptyTrackError("no tick with a complete pose (position + camera)")
    start = int(np.argmax(valid))
    if not valid[start:].all():
        raise EmptyTrackError("non-finite pose after first valid tick")

    arrays: dict[str, np.ndarray] = {
        "tick": (tick0 + np.arange(n, dtype=np.int64))[start:].astype(np.int32),
        "world": world_f[start:],
        "x": x_f[start:].astype(np.float32),
        "y": y_f[start:].astype(np.float32),
        "z": z_f[start:].astype(np.float32),
        "yaw": yaw_f[start:].astype(np.float32),
        "pitch": pitch_f[start:].astype(np.float32),
        "pos_updated": pos_flag[start:],
        "look_updated": look_flag[start:],
        "discont": discont[start:],
    }
    for name in STEP_SPECS:
        arr = np.full(n, -1, dtype=np.int16)
        wr = np.zeros(n, dtype=bool)
        for i, v in step_buf[name]:
            arr[i] = v
            wr[i] = True
        sidx = _ffill_index(wr)
        out = np.where(sidx >= 0, arr[np.maximum(sidx, 0)], -1).astype(np.int16)
        arrays[name] = out[start:]

    # Post-hoc flags on the final grid. `discont` ends up marking every tick that must not feed
    # velocity features: abs-record jumps and spawns (set above), ANY world change (also when it
    # arrives through a look record), and one-tick steps faster than cfg.max_speed (`fast_step`).
    n_kept = len(arrays["tick"])
    xyz = np.stack([arrays["x"], arrays["y"], arrays["z"]], axis=1).astype(np.float64)
    step = np.zeros(n_kept)
    step[1:] = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    world_change = np.zeros(n_kept, dtype=bool)
    world_change[1:] = arrays["world"][1:] != arrays["world"][:-1]
    fast = (step > cfg.max_speed) & ~arrays["discont"] & ~world_change
    arrays["discont"] = arrays["discont"] | world_change | fast
    arrays["fast_step"] = fast

    events = {
        name: np.asarray(ev_buf[name], dtype=np.int32).reshape(-1, 1 + EVENT_SPECS[name][0])
        for name in EVENT_SPECS
    }

    header = {
        "builder_version": BUILDER_VERSION,
        "angle_mode": cfg.angle_mode,
        "tick_start": int(tick0 + start),
        "tick_end": int(end_tick),
        "n_ticks_raw": int(max_tick - tick0 + 1),
        "n_ticks_kept": int(n - start),
        "quit": quit_tick is not None,
        "quit_tick": None if quit_tick is None else int(quit_tick),
        "n_records_used": len(collected),
        "tick_regressions": int(regressions),
        "max_regression_ticks": int(max_regression),
        "event_regressions": int(event_regressions),
        "max_event_regression_ticks": int(max_event_regression),
        "n_world_change": int(world_change.sum()),
        "n_fast_step": int(fast.sum()),
        "n_discont": int(arrays["discont"].sum()),
        "orphan_delta_pos": int(orphan_pos),
        "orphan_delta_angle": int(orphan_angle),
        "n_player_remove": int(n_remove),
    }
    diagnostics = {
        "abs_pos_jump_blocks": _quantiles(jumps),
        "n_discontinuities": int(arrays["discont"].sum()),
    }
    return TrackResult(arrays=arrays, events=events, header=header, diagnostics=diagnostics)


def save_npz(result: TrackResult, path: Path, extra_meta: dict[str, Any] | None = None) -> None:
    """Write a track as compressed NPZ (atomic). Events are stored as `ev_<name>`."""
    path = Path(path)
    meta = {**result.header, **(extra_meta or {})}
    payload: dict[str, Any] = dict(result.arrays)
    payload.update({f"ev_{k}": v for k, v in result.events.items()})
    payload["meta"] = np.array(json.dumps(meta, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **payload)
    tmp.replace(path)


def load_track(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Return (arrays, events, meta) from a track NPZ."""
    with np.load(Path(path), allow_pickle=False) as z:
        arrays, events = {}, {}
        for key in z.files:
            if key == "meta":
                continue
            if key.startswith("ev_"):
                events[key[3:]] = z[key]
            else:
                arrays[key] = z[key]
        meta = json.loads(str(z["meta"]))
    return arrays, events, meta
