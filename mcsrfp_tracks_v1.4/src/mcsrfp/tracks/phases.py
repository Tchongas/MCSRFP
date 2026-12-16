"""Game phases from timelines.json.

timelines.json is a list of {uuid, type, time (ms), data?: [x, y, z]} for ALL players of a
match, unordered. uuid has no dashes. `time` is milliseconds; tick = time / 50.

Phase rule: a phase starts at the FIRST occurrence of its start event (advancements fire
once). The phase of a tick is the highest phase id whose start event has fired by then, so
phases are monotone and a missing start event just skips that phase.

| id | name                 | starts at                                    |
|----|----------------------|----------------------------------------------|
| 0  | overworld_early      | start of the run                             |
| 1  | nether_early         | story.enter_the_nether                       |
| 2  | bastion              | nether.find_bastion (runs until the fortress, so it also includes the trip) |
| 3  | fortress             | nether.find_fortress (until the portal home) |
| 4  | overworld_travel     | projectelo.timeline.blind_travel             |
| 5  | stronghold           | story.follow_ender_eye (entering the stronghold) |
| 6  | end                  | story.enter_the_end                          |
| 7  | finished             | projectelo.timeline.dragon_death             |

Heuristic, not ground truth: advancements are not perfect segment markers (for example
nether.loot_bastion can fire at the start or the end of the bastion visit), so v1 uses
only the events above.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

PHASE_NAMES = [
    "overworld_early",
    "nether_early",
    "bastion",
    "fortress",
    "overworld_travel",
    "stronghold",
    "end",
    "finished",
]

BOUNDARY_EVENTS: dict[str, int] = {
    "story.enter_the_nether": 1,
    "nether.find_bastion": 2,
    "nether.find_fortress": 3,
    "projectelo.timeline.blind_travel": 4,
    "story.follow_ender_eye": 5,
    "story.enter_the_end": 6,
    "projectelo.timeline.dragon_death": 7,
}

# Dimension where the player is when the event fires. Only events that can happen in ONE
# dimension are listed. Left out on purpose, because they can fire elsewhere: story.lava_bucket
# and husbandry.root (nether lava, eating in the nether), story.root, story.iron_tools,
# nether.obtain_crying_obsidian (ruined portals exist in the overworld), and portal events
# (their coordinates and world flip within one tick). story.mine_stone and story.smelt_iron were
# listed too, but on 80 real runs they fired at world 1 in 8 runs while story.follow_ender_eye
# said world 0 every time: players who enter the nether very early get stone and iron later.
# The overworld is therefore anchored by follow_ender_eye and by the first tick of the run
# (every match starts in the overworld).
EVENT_DIMENSION: dict[str, str] = {
    "story.follow_ender_eye": "overworld",
    "nether.find_bastion": "nether",
    "nether.distract_piglin": "nether",
    "nether.loot_bastion": "nether",
    "nether.find_fortress": "nether",
    "nether.obtain_blaze_rod": "nether",
    "projectelo.timeline.dragon_death": "end",
}

# Events whose `data` coordinates are not a reliable "player block position now".
POSITION_EXCLUDED = {
    "story.enter_the_nether",
    "nether.root",
    "story.enter_the_end",
    "end.root",
    "projectelo.timeline.blind_travel",
    "projectelo.timeline.dragon_death",
    # carries 2 data values, not xyz (seen in 831.rrf to 836.rrf)
    "projectelo.timeline.complete",
}


def normalize_uuid(u: str) -> str:
    """Lowercase, no dashes. Timelines use 32 hex chars; the decoder prints dashed UUIDs."""
    return str(u).replace("-", "").lower()


def load_timelines(source: str | Path | bytes) -> list[dict[str, Any]]:
    """Load timelines.json from a path or raw bytes."""
    if isinstance(source, (bytes, bytearray)):
        return json.loads(source)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def player_events(timelines: Iterable[dict[str, Any]], player_uuid: str) -> list[dict[str, Any]]:
    """Events of one player, sorted by time (stable)."""
    uid = normalize_uuid(player_uuid)
    evs = [e for e in timelines if normalize_uuid(e["uuid"]) == uid]
    return sorted(evs, key=lambda e: e["time"])


def event_tick(time_ms: float, offset_ticks: int = 0) -> int:
    return int(round(time_ms / 50.0)) + offset_ticks


def boundary_ticks(events: Sequence[dict[str, Any]], offset_ticks: int = 0) -> list[tuple[int, int]]:
    """[(tick, phase_id)] for the first occurrence of each boundary event, sorted by tick."""
    first: dict[str, float] = {}
    for e in events:
        if e["type"] in BOUNDARY_EVENTS and (e["type"] not in first or e["time"] < first[e["type"]]):
            first[e["type"]] = e["time"]
    out = [(event_tick(t, offset_ticks), BOUNDARY_EVENTS[name]) for name, t in first.items()]
    return sorted(out)


def monotone_violation_details(events: Sequence[dict[str, Any]]) -> list[tuple[str, str, int]]:
    """Boundary events that fire AFTER an event of a higher phase, as
    (earlier_event, later_event, dt_ms), with dt_ms the time between them.
    Example: ("nether.find_fortress", "nether.find_bastion", 61000) when the fortress was found
    first. The phase assignment ignores the later event (phases never go backwards), so its
    stretch of the run is labelled with the higher phase. A tiny dt_ms (a few ms) means two
    events fired together, for example a bastion right at the portal, and is harmless: the
    lower phase is simply skipped."""
    seen = sorted(
        (e["time"], e["type"], BOUNDARY_EVENTS[e["type"]]) for e in events if e["type"] in BOUNDARY_EVENTS
    )
    best_pid, best_name, best_time = -1, "", 0
    out: list[tuple[str, str, int]] = []
    for t, name, pid in seen:
        if pid < best_pid:
            out.append((best_name, name, int(t - best_time)))
        elif pid > best_pid:
            best_pid, best_name, best_time = pid, name, t
    return out


def monotone_violations(events: Sequence[dict[str, Any]]) -> int:
    """Number of out-of-order boundary events. Expected to be 0 on nearly all real runs."""
    return len(monotone_violation_details(events))


def phase_ids(ticks: np.ndarray, events: Sequence[dict[str, Any]], offset_ticks: int = 0) -> np.ndarray:
    """Per-tick phase id (int8) for the given absolute ticks. Monotone non-decreasing if
    `ticks` is increasing."""
    ticks = np.asarray(ticks)
    bounds = boundary_ticks(events, offset_ticks)
    if not bounds:
        return np.zeros(len(ticks), dtype=np.int8)
    bt = np.array([b[0] for b in bounds], dtype=np.int64)
    bp = np.maximum.accumulate(np.array([b[1] for b in bounds], dtype=np.int64))
    idx = np.searchsorted(bt, ticks, side="right") - 1
    return np.where(idx >= 0, bp[np.maximum(idx, 0)], 0).astype(np.int8)


def _position_errors(arrays: dict[str, np.ndarray], events: Sequence[dict[str, Any]], offset_ticks: int) -> list[float]:
    ticks = arrays["tick"]
    first = int(ticks[0])
    errs: list[float] = []
    for e in events:
        if e["type"] in POSITION_EXCLUDED or len(e.get("data") or ()) != 3:
            continue
        i = event_tick(e["time"], offset_ticks) - first
        if not 0 <= i < len(ticks):
            continue
        ex, _, ez = e["data"]
        dx = abs(int(np.floor(arrays["x"][i])) - ex)
        dz = abs(int(np.floor(arrays["z"][i])) - ez)
        errs.append(float(max(dx, dz)))
    return errs


def estimate_offset(
    arrays: dict[str, np.ndarray],
    events: Sequence[dict[str, Any]],
    max_shift: int = 100,
) -> dict[str, Any]:
    """Check that timeline timestamps line up with the track.

    For events whose coordinates are the player's block position at that moment, compare
    them with the track position at tick = time/50 + shift. Returns the median error (blocks,
    Chebyshev on x/z) at shift 0 and at the best shift in [-max_shift, max_shift]. A good
    alignment has a small median error at shift 0 and best_shift == 0. If best_shift is
    clearly nonzero with a much lower error, the replay clock and the timeline clock differ.
    """
    base = _position_errors(arrays, events, 0)
    if len(base) < 3:
        return {"n_events": len(base), "median_err_at_0": None, "best_shift": None, "median_err_best": None}
    best_shift, best_err = 0, float(np.median(base))
    for s in range(-max_shift, max_shift + 1):
        errs = _position_errors(arrays, events, s)
        if len(errs) >= 3 and np.median(errs) < best_err:
            best_shift, best_err = s, float(np.median(errs))
    return {
        "n_events": len(base),
        "median_err_at_0": float(np.median(base)),
        "best_shift": int(best_shift),
        "median_err_best": float(best_err),
    }


def infer_world_ids(
    arrays: dict[str, np.ndarray], events: Sequence[dict[str, Any]], offset_ticks: int = 0
) -> dict[str, Any]:
    """Which raw `world` value does each dimension use? Majority vote over events whose
    dimension is known. Returns {dimension: {"world": id or None on a tie, "agree", "n", "votes", "tie", "minority"}}."""
    ticks = arrays["tick"]
    first = int(ticks[0])
    votes: dict[str, dict[int, int]] = {}
    seen: dict[str, list[tuple[str, int]]] = {}
    for e in events:
        dim = EVENT_DIMENSION.get(e["type"])
        if dim is None:
            continue
        i = event_tick(e["time"], offset_ticks) - first
        if not 0 <= i < len(ticks):
            continue
        w = int(arrays["world"][i])
        votes.setdefault(dim, {}).setdefault(w, 0)
        votes[dim][w] += 1
        seen.setdefault(dim, []).append((e["type"], w))
    # anchor: the run starts in the overworld
    w0 = int(arrays["world"][0])
    votes.setdefault("overworld", {}).setdefault(w0, 0)
    votes["overworld"][w0] += 1
    seen.setdefault("overworld", []).append(("run_start", w0))
    out: dict[str, Any] = {}
    for dim, v in votes.items():
        top = max(v.values())
        winners = [w for w, c in v.items() if c == top]
        tie = len(winners) > 1
        world = None if tie else winners[0]
        out[dim] = {
            "world": world,
            "agree": top,
            "n": sum(v.values()),
            "votes": {str(w): c for w, c in sorted(v.items())},
            "tie": tie,
            "minority": [name for name, w in seen[dim] if world is not None and w != world][:5],
        }
    return out
