import numpy as np
import pytest

from mcsrfp.tracks import (
    BuildConfig,
    EmptyTrackError,
    build_track,
    diagnose_angle_semantics,
    load_track,
    save_npz,
    validate_track,
)


def R(tick, type_id, **payload):
    return {"tick": tick, "type_id": type_id, "payload": payload}


def spawn(tick=0, x=0.0, y=64.0, z=0.0, yaw=0, pitch=0, world=0):
    return R(tick, 1, world=world, x=x, y=y, z=z, yaw=yaw, pitch=pitch)


def dpos(tick, dx=0, dy=0, dz=0):
    return R(tick, 15, dx=dx, dy=dy, dz=dz)


def dpos_look(tick, dx=0, dy=0, dz=0, yaw=0, pitch=0):
    return R(tick, 14, dx=dx, dy=dy, dz=dz, yaw=yaw, pitch=pitch)


def look(tick, yaw, pitch, world=0):
    return R(tick, 3, world=world, yaw=yaw, pitch=pitch)


def test_delta_integration_units():
    res = build_track([spawn(0), dpos(5, dx=4096, dz=-2048)])
    a = res.arrays
    assert len(a["tick"]) == 6
    assert a["x"][5] == pytest.approx(1.0)
    assert a["z"][5] == pytest.approx(-0.5)


def test_forward_fill_and_flags():
    res = build_track([spawn(0), dpos(10, dx=4096)])
    a = res.arrays
    assert np.all(a["x"][:10] == 0.0)
    assert a["x"][10] == pytest.approx(1.0)
    assert list(np.flatnonzero(a["pos_updated"])) == [0, 10]
    assert list(np.flatnonzero(a["look_updated"])) == [0]


def test_yaw_unwrap_across_180():
    recs = [
        spawn(0, yaw=17900),  # 179.00 deg
        dpos_look(1, yaw=300),  # +3.00 deg -> 182.00 (continuous)
        look(2, yaw=-17800, pitch=0),  # absolute -178.00 == 182.00 mod 360
        dpos_look(3, yaw=-100),  # -1.00 deg -> 181.00
    ]
    y = build_track(recs, BuildConfig(angle_mode="delta")).arrays["yaw"]
    assert np.allclose(y, [179.0, 182.0, 182.0, 181.0])


def test_absolute_angle_mode():
    cfg = BuildConfig(angle_mode="absolute")
    res = build_track([spawn(0, yaw=0), dpos_look(1, yaw=1000, pitch=500)], cfg)
    assert res.arrays["yaw"][1] == pytest.approx(10.0)
    assert res.arrays["pitch"][1] == pytest.approx(5.0)


def test_tick_regression_counted_and_order_kept():
    res = build_track([spawn(10), dpos(11, dx=4096), dpos(10, dx=8192)])
    assert res.header["tick_regressions"] == 1
    assert len(res.arrays["tick"]) == 2


def test_pause_truncation_unclosed():
    recs = [spawn(0), R(100, 7, paused=1), dpos(800)]
    res = build_track(recs)
    assert res.header["quit"] is True
    assert len(res.arrays["tick"]) == 100
    assert res.arrays["tick"][-1] == 99


def test_pause_closed_or_short_not_truncated():
    closed = build_track([spawn(0), R(100, 7, paused=1), R(150, 7, paused=0), dpos(800)])
    assert closed.header["quit"] is False
    short = build_track([spawn(0), R(100, 7, paused=1), dpos(500)])
    assert short.header["quit"] is False


def test_last_tick_override_for_prefiltered_records():
    res = build_track([spawn(0), R(100, 7, paused=1)], last_tick=900)
    assert res.header["quit"] is True


def test_orphan_delta_before_spawn():
    res = build_track([dpos(0, dx=4096), spawn(1)])
    assert res.header["orphan_delta_pos"] == 1
    assert res.arrays["tick"][0] == 1


def test_empty_track_raises():
    with pytest.raises(EmptyTrackError):
        build_track([R(0, 40, x=0)])  # entity record only
    with pytest.raises(EmptyTrackError):
        build_track([dpos(0), dpos(1)])  # deltas with no anchor


def test_discontinuities():
    recs = [
        spawn(0),
        R(1, 2, world=0, x=100.0, y=64.0, z=0.0, yaw=0, pitch=0),  # big jump
        R(2, 2, world=1, x=100.1, y=64.0, z=0.0, yaw=0, pitch=0),  # world change
        R(3, 4, world=1, x=100.2, y=64.0, z=0.0),  # small move
    ]
    d = build_track(recs).arrays["discont"]
    assert list(d) == [True, True, True, False]


def test_events_and_step_channels():
    recs = [spawn(0), R(3, 13, slot=4), R(5, 18, hand=0), R(6, 64, slot=2, item=300, count=1, durability=0, variant=0, b=0, enchantments=[])]
    res = build_track(recs + [dpos(12)])
    a = res.arrays
    assert a["held_slot"][2] == -1 and a["held_slot"][3] == 4 and a["held_slot"][11] == 4
    assert res.events["swing"].tolist() == [[5, 0]]
    assert res.events["inventory"].tolist() == [[6, 2, 300, 1, 0]]


def test_diagnose_angle_semantics():
    absolute, delta = [], []
    for k in range(40):
        t = 2 * k
        absolute += [look(t, 5000 + k, 3000 + k), dpos_look(t + 1, yaw=5001 + k, pitch=3001 + k)]
        delta += [look(t, 5000, 3000), dpos_look(t + 1, yaw=3, pitch=-2)]
    assert diagnose_angle_semantics(absolute)["verdict"] == "absolute"
    assert diagnose_angle_semantics(delta)["verdict"] == "delta"
    assert diagnose_angle_semantics([spawn(0)])["verdict"] == "insufficient"


def test_validate_flags_pitch_out_of_range():
    res = build_track([spawn(0, pitch=8000), dpos_look(1, pitch=2000)], BuildConfig(angle_mode="delta"))  # 80 -> 100 deg
    v = validate_track(res)
    assert "pitch_out_of_range" in v["warnings"]


def test_fast_step_is_flagged_and_masked():
    res = build_track([spawn(0), dpos(1), dpos(5, dx=int(4096 * 7))])  # 7 blocks in one tick
    a = res.arrays
    assert a["fast_step"][5] and a["discont"][5]
    assert not a["fast_step"][:5].any()
    assert res.header["n_fast_step"] == 1
    v = validate_track(res)
    assert v["n_fast_steps"] == 1 and "many_fast_steps" not in v["warnings"]


def test_many_fast_steps_warns():
    recs = [spawn(0)] + [dpos(t, dx=int(4096 * 7.9) * (1 if t % 2 else -1)) for t in range(1, 14)]
    assert "many_fast_steps" in validate_track(build_track(recs))["warnings"]


def test_npz_round_trip(tmp_path):
    res = build_track([spawn(0), dpos_look(1, dx=4096, yaw=100), R(2, 18, hand=0), dpos(3)])
    path = tmp_path / "run.npz"
    save_npz(res, path, {"run_id": "abc"})
    arrays, events, meta = load_track(path)
    for k, v in res.arrays.items():
        assert np.array_equal(arrays[k], v)
    assert events["swing"].tolist() == [[2, 0]]
    assert meta["run_id"] == "abc" and meta["builder_version"]


def test_default_angle_mode_is_absolute():
    # measured on real replays: type-14 yaw/pitch are absolute angles
    assert BuildConfig().angle_mode == "absolute"
    res = build_track([spawn(0, yaw=0), dpos_look(1, yaw=1000, pitch=500)])
    assert res.arrays["yaw"][1] == pytest.approx(10.0)
    assert res.arrays["pitch"][1] == pytest.approx(5.0)


def test_absolute_yaw_unwrap_continuity():
    # absolute angles that wrap through +/-180 must stay continuous after unwrapping
    recs = [spawn(0, yaw=17900), dpos_look(1, yaw=-17900), dpos_look(2, yaw=-17700)]
    y = build_track(recs).arrays["yaw"]
    assert np.allclose(y, [179.0, 181.0, 183.0])


def test_validate_separates_teleport_yaw_from_flicks():
    # portal-like exit: world change, far jump, 180-degree rotation in one tick (all marked discont)
    recs = [
        spawn(0, yaw=0),
        R(1, 2, world=1, x=12.5, y=64.0, z=7.5, yaw=18000, pitch=0),
        dpos_look(2, yaw=18010),
        dpos_look(3, yaw=18020),
    ]
    v = validate_track(build_track(recs))
    assert v["max_abs_dyaw_deg"] == pytest.approx(180.0)
    assert v["max_abs_dyaw_at_discont_deg"] == pytest.approx(180.0)
    assert v["max_abs_dyaw_nondiscont_deg"] == pytest.approx(0.1, abs=1e-3)
    assert v["n_dyaw_ge90_nondiscont"] == 0


def test_validate_reports_speed_examples_with_gap():
    # 8 blocks in one tick, 5 ticks after the previous position write, falling 3 blocks
    res = build_track([spawn(0), dpos(5, dx=int(4096 * 7), dy=-int(4096 * 3))])
    v = validate_track(res)
    assert v["n_fast_steps"] == 1
    ex = v["fast_step_examples"][0]
    assert ex["gap_ticks"] == 5 and ex["dy"] == pytest.approx(-3.0) and ex["pos_updated"] is True


def test_regression_is_clamped_to_running_tick():
    # a look record stamped 2 ticks EARLIER than its predecessor carries later state
    res = build_track([spawn(0), dpos(10, dx=4096), look(8, yaw=100, pitch=0)])
    a = res.arrays
    assert res.header["tick_regressions"] == 1 and res.header["max_regression_ticks"] == 2
    assert a["x"][8] == pytest.approx(0.0) and a["x"][10] == pytest.approx(1.0)  # no future state in the past
    assert a["look_updated"][10] and not a["look_updated"][8]


def test_world_change_via_look_record_is_flagged():
    res = build_track([spawn(0, world=0), dpos(1), look(3, yaw=100, pitch=0, world=1), dpos(4)])
    d = res.arrays["discont"]
    assert d[3] and res.header["n_world_change"] == 1
    assert not d[1] and not d[2]


def test_yaw_jump_near_discontinuity_is_not_counted_as_far():
    # rotation arrives one tick after the flagged position jump (portal-like)
    recs = [
        spawn(0, yaw=0),
        dpos(1), dpos(2), dpos(3), dpos(4), dpos(5), dpos(6), dpos(7), dpos(8),
        R(9, 2, world=1, x=60.0, y=64.0, z=0.0, yaw=0, pitch=0),  # flagged jump at tick 9
        look(10, yaw=9000, pitch=0, world=1),  # 90-degree rotation one tick later
        dpos_look(11, yaw=9010),
    ]
    v = validate_track(build_track(recs))
    assert v["n_dyaw_ge90_nondiscont"] == 1  # not on a discont tick itself ...
    assert v["n_dyaw_ge90_far"] == 0  # ... but within the +/-3 tick margin
    assert v["big_yaw_examples"] == []


def test_yaw_jump_far_from_teleports_is_reported():
    recs = [spawn(0, yaw=0)] + [dpos(t) for t in range(1, 12)] + [look(12, yaw=-12000, pitch=0), dpos(13)]
    v = validate_track(build_track(recs))
    assert v["n_dyaw_ge90_far"] == 1
    assert v["big_yaw_examples"][0]["tick"] == 12 and v["big_yaw_examples"][0]["dyaw"] == pytest.approx(-120.0)


def test_events_keep_their_own_tick_when_stamped_earlier():
    # a swing stamped 6 ticks earlier than the previous swing must NOT be moved to the running tick.
    # (Event regressions are counted against earlier EVENTS, not against position records.)
    res = build_track([spawn(0), dpos(12), R(10, 18, hand=0), R(4, 18, hand=1), dpos(14)])
    assert res.events["swing"].tolist() == [[10, 0], [4, 1]]
    assert res.header["event_regressions"] == 1 and res.header["max_event_regression_ticks"] == 6
    assert res.header["tick_regressions"] == 0


def test_state_and_event_regressions_are_counted_separately():
    recs = [spawn(0), dpos(20), look(15, yaw=100, pitch=0), R(9, 13, slot=3), dpos(25)]
    res = build_track(recs)
    assert res.header["tick_regressions"] == 1 and res.header["max_regression_ticks"] == 5
    assert res.header["event_regressions"] == 0  # held slot is the first non-state record
    assert res.arrays["held_slot"][9 - 0] == 3  # kept at its own tick
