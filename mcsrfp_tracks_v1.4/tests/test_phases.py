import json
from pathlib import Path

import numpy as np

from mcsrfp.tracks.phases import (
    BOUNDARY_EVENTS,
    PHASE_NAMES,
    estimate_offset,
    event_tick,
    infer_world_ids,
    load_timelines,
    monotone_violations,
    normalize_uuid,
    phase_ids,
    player_events,
)

FIXTURE = Path(__file__).parent / "fixtures" / "timelines_sample.json"
WINNER = "7d320034571e405a9b6889104489a3c4"
LOSER = "0d0f007a376a462299bf23f2f713b0e5"


def test_uuid_normalization():
    assert normalize_uuid("7d320034-571e-405a-9b68-89104489a3c4") == WINNER


def test_real_sample_events_sorted_and_monotone():
    tl = load_timelines(FIXTURE)
    for uid in (WINNER, LOSER):
        ev = player_events(tl, uid)
        assert ev and [e["time"] for e in ev] == sorted(e["time"] for e in ev)
        assert monotone_violations(ev) == 0
    # dashed form finds the same events
    assert len(player_events(tl, "7d320034-571e-405a-9b68-89104489a3c4")) == len(player_events(tl, WINNER))


def test_real_sample_phase_boundaries():
    ev = player_events(load_timelines(FIXTURE), WINNER)
    ticks = np.arange(0, 570000 // 50 + 20)
    ph = phase_ids(ticks, ev)
    assert np.all(np.diff(ph) >= 0)  # monotone
    # timeline ms are NOT multiples of 50, so the module rounds to the nearest tick
    for ms, expected in [(113605, 1), (149822, 2), (318829, 3), (377026, 4), (470473, 5), (514876, 6), (567135, 7)]:
        t = event_tick(ms)
        assert ph[t - 1] == expected - 1 and ph[t] == expected, (ms, ph[t - 1], ph[t])
    assert ph[0] == 0
    assert set(np.unique(ph)) == set(range(len(PHASE_NAMES)))


def test_loser_never_reaches_finished():
    ev = player_events(load_timelines(FIXTURE), LOSER)
    ph = phase_ids(np.arange(0, 570000 // 50), ev)
    assert ph.max() == 6


def test_missing_boundary_skips_phase():
    ev = [
        {"uuid": "a", "type": "story.enter_the_nether", "time": 1000},
        {"uuid": "a", "type": "nether.find_fortress", "time": 3000},  # no find_bastion
    ]
    ph = phase_ids(np.arange(0, 100), ev)
    assert ph[19] == 0 and ph[20] == 1 and ph[60] == 3 and 2 not in set(ph)


def test_no_boundaries_all_zero():
    assert phase_ids(np.arange(10), []).tolist() == [0] * 10


def _arrays(n=200, world=0):
    return {
        "tick": np.arange(n, dtype=np.int32),
        "x": np.arange(n, dtype=np.float32),  # x == tick
        "z": np.zeros(n, dtype=np.float32),
        "world": np.full(n, world, dtype=np.int16),
    }


def test_estimate_offset_detects_known_shift():
    # events were stamped with a clock 10 ticks (500 ms) behind the track
    ev = [
        {"uuid": "a", "type": "story.mine_stone", "time": (t - 10) * 50, "data": [t, 60, 0]}
        for t in (30, 60, 90, 120, 150)
    ]
    r = estimate_offset(_arrays(), ev)
    assert r["median_err_at_0"] == 10.0
    assert r["best_shift"] == 10 and r["median_err_best"] == 0.0


def test_estimate_offset_too_few_events():
    r = estimate_offset(_arrays(), [{"uuid": "a", "type": "story.mine_stone", "time": 0, "data": [0, 0, 0]}])
    assert r["best_shift"] is None


def test_estimate_offset_skips_complete_and_short_data():
    # projectelo.timeline.complete carries 2 data values, not xyz; events without exactly
    # 3 data values must be skipped instead of crashing the position diagnostic
    ev = [
        {"uuid": "a", "type": "story.mine_stone", "time": t * 50, "data": [t, 60, 0]}
        for t in (30, 60, 90)
    ]
    ev.append({"uuid": "a", "type": "projectelo.timeline.complete", "time": 5000, "data": [1, 2]})
    ev.append({"uuid": "a", "type": "story.mine_stone", "time": 7000, "data": [10, 60]})
    r = estimate_offset(_arrays(), ev)
    assert r["n_events"] == 3 and r["median_err_at_0"] == 0.0 and r["best_shift"] == 0


def test_infer_world_ids():
    arr = _arrays(world=3)
    ev = [
        {"uuid": "a", "type": "nether.find_bastion", "time": 1000, "data": [0, 0, 0]},
        {"uuid": "a", "type": "nether.find_fortress", "time": 2000, "data": [0, 0, 0]},
    ]
    r = infer_world_ids(arr, ev)
    assert r["nether"]["world"] == 3 and r["nether"]["agree"] == 2 and r["nether"]["n"] == 2
    assert r["nether"]["votes"] == {"3": 2} and r["nether"]["tie"] is False and r["nether"]["minority"] == []


def test_infer_world_ids_reports_ties_and_minority():
    arr = _arrays(world=1)
    arr["world"][100:] = 0
    ev = [
        {"uuid": "a", "type": "nether.find_bastion", "time": 1000, "data": [0, 0, 0]},    # tick 20 -> world 1
        {"uuid": "a", "type": "nether.loot_bastion", "time": 2000, "data": [0, 0, 0]},    # tick 40 -> world 1
        {"uuid": "a", "type": "nether.find_fortress", "time": 6000, "data": [0, 0, 0]},   # tick 120 -> world 0
    ]
    r = infer_world_ids(arr, ev)["nether"]
    assert r["world"] == 1 and r["votes"] == {"0": 1, "1": 2} and r["minority"] == ["nether.find_fortress"]
    # tie: one vote each
    r = infer_world_ids(arr, ev[:1] + ev[2:])["nether"]
    assert r["tie"] is True and r["world"] is None


def test_overworld_is_anchored_by_run_start_and_follow_ender_eye():
    arr = _arrays(world=0)
    arr["world"][100:] = 1
    ev = [{"uuid": "a", "type": "story.mine_stone", "time": 6000, "data": [0, 0, 0]}]  # tick 120 -> world 1, ignored
    r = infer_world_ids(arr, ev)["overworld"]
    assert r["world"] == 0 and r["votes"] == {"0": 1} and r["minority"] == []
    ev.append({"uuid": "a", "type": "story.follow_ender_eye", "time": 7000, "data": [0, 0, 0]})  # tick 140 -> world 1
    r = infer_world_ids(arr, ev)["overworld"]
    assert r["tie"] is True and r["minority"] == []


def test_dimension_tags_exclude_ambiguous_events():
    from mcsrfp.tracks.phases import EVENT_DIMENSION

    for name in ("story.lava_bucket", "husbandry.root", "story.iron_tools", "nether.obtain_crying_obsidian",
                 "story.mine_stone", "story.smelt_iron"):
        assert name not in EVENT_DIMENSION


def test_boundary_table_consistent():
    assert sorted(BOUNDARY_EVENTS.values()) == list(range(1, len(PHASE_NAMES)))


def test_monotone_violation_details_names_the_pair():
    from mcsrfp.tracks.phases import monotone_violation_details

    ev = [
        {"uuid": "a", "type": "nether.find_fortress", "time": 1000},
        {"uuid": "a", "type": "nether.find_bastion", "time": 2000},  # bastion found AFTER the fortress
    ]
    assert monotone_violation_details(ev) == [("nether.find_fortress", "nether.find_bastion", 1000)]
    assert monotone_violation_details(list(reversed(ev))) == [("nether.find_fortress", "nether.find_bastion", 1000)]
    assert monotone_violation_details([]) == []
    # bastion at the portal: the two events fire within a few ms, so the gap is tiny
    tie = [
        {"uuid": "a", "type": "nether.find_bastion", "time": 129776},
        {"uuid": "a", "type": "story.enter_the_nether", "time": 129779},
    ]
    assert monotone_violation_details(tie) == [("nether.find_bastion", "story.enter_the_nether", 3)]
    # ... and the phase assignment simply skips nether_early
    ph = phase_ids(np.arange(2600, 2610), tie)  # 129776 ms rounds to tick 2596
    assert set(ph.tolist()) == {2}
    assert phase_ids(np.arange(2590, 2595), tie).tolist() == [0] * 5
