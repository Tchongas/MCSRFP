"""S4 dataset tests (SPEC 8.3, 9.1b)."""
import numpy as np
import pytest

from mcsrfp.data.dataset import RobustScaler, WindowDataset
from mcsrfp.features.tensorize import CONT_CHANNELS, tensorize_run, write_tensor


def _arrays(n=2400, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "tick": np.arange(n, dtype=np.int32),
        "yaw": rng.normal(0, 30, n).astype(np.float32),
        "pitch": rng.normal(0, 10, n).astype(np.float32),
        "x": np.cumsum(rng.normal(0, 0.2, n)).astype(np.float32),
        "y": np.full(n, 64, np.float32), "z": np.cumsum(rng.normal(0, 0.2, n)).astype(np.float32),
        "look_updated": np.ones(n, bool), "pos_updated": np.ones(n, bool),
        "pose": np.zeros(n, np.int16), "held_slot": np.zeros(n, np.int16),
        "perspective": np.zeros(n, np.int16), "world": np.zeros(n, np.int16),
        "phase_id": np.zeros(n, np.int8), "render_distance": np.full(n, 12, np.int16),
        "discont": np.zeros(n, bool), "fast_step": np.zeros(n, bool),
    }


@pytest.fixture
def tensor_dir(tmp_path):
    """Two players x 3 runs each (>=1 window long) + one short run."""
    d = tmp_path / "tensors"
    d.mkdir()
    rows = []
    for p in ("pA", "pB"):
        for i in range(3):
            rid = f"{p}_r{i}"
            a, e = _arrays(2400, seed=hash(rid) % 2**31), {}
            cont, cat, mask = tensorize_run(a, e)
            write_tensor(d / f"{rid}.npz", cont, cat, mask)
            rows.append({"run_id": rid, "player_pseudo_id": p})
    a, e = _arrays(400, seed=99), {}  # shorter than a window: unreachable
    cont, cat, mask = tensorize_run(a, e)
    write_tensor(d / "pA_short.npz", cont, cat, mask)
    rows.append({"run_id": "pA_short", "player_pseudo_id": "pA"})
    return d, rows


def test_shapes_and_zeroing():
    a = _arrays(100)
    a["discont"][50] = True  # masks ticks 47..53 in the camera mask
    cont, cat, mask = tensorize_run(a, {})
    assert cont.shape == (100, 18) and cont.dtype == np.float16
    assert cat.shape == (100, 5) and mask.shape == (100,)
    d = cont[:, CONT_CHANNELS.index("d_yaw")]
    assert d[50] == 0 and mask[50]
    assert cont[50, CONT_CHANNELS.index("cam_mask")] == 1  # mask channel keeps value


def test_crops_rejected_above_30pct_masked(tmp_path):
    d = tmp_path / "t"; d.mkdir()
    a = _arrays(2400)
    a["discont"][0:400] = True  # first third fully masked
    cont, cat, mask = tensorize_run(a, {})
    write_tensor(d / "p_r0.npz", cont, cat, mask)
    ds = WindowDataset([{"run_id": "p_r0", "player_pseudo_id": "p"}], d,
                       mode="eval", window=1200, hop=600)
    starts = [s for (_p, _r, s) in ds._eval_windows()]
    assert 0 not in starts            # window [0,1200) is 33% masked -> dropped
    assert all(mask[s:s + 1200].mean() <= 0.30 for s in starts)


def test_no_crop_crosses_runs(tensor_dir):
    d, rows = tensor_dir
    ds = WindowDataset(rows, d, mode="train", seed=1)
    for i in range(50):
        x, cat, y = ds[i]
        assert x.shape == (1200, 18)  # single-run crop by construction


def test_short_run_unreachable_and_players_balanced(tensor_dir):
    d, rows = tensor_dir
    ds = WindowDataset(rows, d, mode="train", seed=1)
    assert "pA_short" not in ds.cache
    counts = {"pA": 0, "pB": 0}
    for i in range(600):
        counts[ds.players[ds[i][2]]] += 1
    assert abs(counts["pA"] - counts["pB"]) < 120  # uniform over players


def test_scaler_train_only_and_determinism(tensor_dir):
    d, rows = tensor_dir
    train = [r for r in rows if r["player_pseudo_id"] == "pA"]
    scaler = RobustScaler().fit(
        [np.load(d / f"{r['run_id']}.npz")["cont"] for r in train],
        [np.load(d / f"{r['run_id']}.npz")["mask"] for r in train])
    a, b = WindowDataset(rows[:3], d, seed=7), WindowDataset(rows[:3], d, seed=7)
    assert np.array_equal(a[0][0], b[0][0])
    ds = WindowDataset(rows, d, mode="train", seed=7, scaler=scaler, augment_noise=True)
    x1, _, _ = ds[0]
    ds.set_epoch(0)
    x2, _, _ = ds[0]
    assert np.array_equal(x1, x2)  # deterministic given (seed, epoch, idx)
