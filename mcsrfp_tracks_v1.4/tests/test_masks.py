import numpy as np

from mcsrfp.features.masks import (
    camera_mask,
    discontinuity_mask,
    isolated_snaps,
    n_masked,
    speed_mask,
)


def _arrays(yaw, discont=None):
    n = len(yaw)
    return {
        "yaw": np.asarray(yaw, dtype=np.float32),
        "discont": np.zeros(n, dtype=bool) if discont is None else np.asarray(discont, bool),
    }


def test_portal_style_snap_is_masked_by_discont_dilation():
    # a 180-deg rotation inside a dimension change: discont covers it, +/-3 ticks too
    discont = np.zeros(40, bool)
    discont[20] = True
    yaw = np.zeros(40)
    yaw[21:] = 180.0  # one-tick 180 rotation at tick 21 (d_yaw index 21)
    m = camera_mask(_arrays(yaw, discont), discont_dilate_ticks=3)
    assert m[21] and m[17] and m[23]
    assert not m[16] and not m[24]
    assert n_masked(m) == 7  # the snap tick is already inside the dilation


def test_isolated_90_degree_snap_is_masked():
    yaw = np.zeros(60)
    yaw[30:] = 90.0  # one isolated 90-deg snap at index 30
    a = _arrays(yaw)
    assert isolated_snaps(a["yaw"])[30]
    assert isolated_snaps(a["yaw"]).sum() == 1
    assert camera_mask(a, snap_mask=True)[30]
    # and it is NOT masked when the snap rule is off (no_snap_mask arm)
    assert not camera_mask(a, snap_mask=False)[30]


def test_ramped_flick_is_not_masked():
    # a real flick spreads over several ticks: +40,+40,+40 deg
    yaw = np.zeros(60)
    yaw[30:32] = 40.0
    yaw[32:] = 80.0
    a = _arrays(yaw)
    # d_yaw = 40 at 30, 40 at 31, 40 at 32: each below the snap threshold anyway,
    # but the point is: a flick at >=85 spread over ticks is not 'isolated'
    yaw2 = np.zeros(60)
    yaw2[30:31] = 45.0
    yaw2[31:32] = 90.0
    yaw2[32:] = 130.0
    a2 = _arrays(yaw2)
    assert not isolated_snaps(a2["yaw"])[30]
    assert not isolated_snaps(a2["yaw"])[31]
    assert not isolated_snaps(a2["yaw"])[32]
    assert isolated_snaps(a2["yaw"]).sum() == 0


def test_snap_next_to_another_snap_is_not_isolated():
    yaw = np.zeros(60)
    yaw[30:31] = 90.0
    yaw[31:] = 0.0  # second 90-deg rotation back at 31
    s = isolated_snaps(_arrays(yaw)["yaw"])
    assert not s[30] and not s[31]


def test_speed_mask_marks_discont_and_next_tick():
    discont = np.zeros(20, bool)
    discont[5] = True
    discont[19] = True  # edge: no next tick
    m = speed_mask(_arrays(np.zeros(20), discont))
    assert m[5] and m[6] and m[19] and m.sum() == 3
    assert not m[7] and not m[4]


def test_masks_report_n_masked():
    a = _arrays(np.zeros(10), np.array([True] + [False] * 9))
    assert n_masked(discontinuity_mask(a)) == 1
    assert n_masked(camera_mask(a, discont_dilate_ticks=3)) == 4
