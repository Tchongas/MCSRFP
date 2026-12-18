"""Window dataset for M1 (SPEC 8.3, 9.1b, S4).

- train mode: random 1200-tick crops, uniform over players then runs then start
  positions; crops with >30% masked ticks are rejected (re-sampled, bounded retries).
  Epoch length = number of non-overlapping windows in the training set
  (sum of T // window over runs).
- eval mode: fixed windows, hop 600, dropping windows above the masked fraction.
- RobustScaler (median / IQR) is fitted on the fold's TRAINING runs only, over unmasked
  ticks, and applied when a batch is built (raw float16 stays in the cache).
- Augmentation (training only, both off by default for the first overfit test):
  gaussian noise sigma 0.02 in scaled units; camera-velocity scaling x U[0.8, 1.25]
  (`sens_scale_aug` arm).
- Deterministic given a seed: sampling uses a per-epoch Generator(seed + epoch).
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading

import numpy as np

from ..features.tensorize import CAMERA_VELOCITY_IDX, CAT_CHANNELS, CAT_UNKNOWN, load_tensor

WINDOW = 1200
HOP = 600
MAX_MASKED_FRAC = 0.30


class RobustScaler:
    """Median / IQR per continuous channel, fit on unmasked ticks of given tensors."""

    def __init__(self):
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None

    def fit(self, conts: list[np.ndarray], masks: list[np.ndarray],
            max_ticks: int = 2_000_000) -> "RobustScaler":
        total = sum(int((~m).sum()) for m in masks)
        stride = max(1, total // max_ticks)
        vals = [c[~m][::stride].astype(np.float32) for c, m in zip(conts, masks) if (~m).any()]
        X = np.concatenate(vals, axis=0)
        del vals
        self.median_ = np.median(X, axis=0)
        q25, q75 = np.percentile(X, [25, 75], axis=0)
        self.iqr_ = np.maximum(q75 - q25, 1e-3)
        return self

    def transform(self, cont: np.ndarray) -> np.ndarray:
        return ((cont.astype(np.float32) - self.median_) / self.iqr_).astype(np.float32)


class WindowDataset:
    """Random-crop training dataset or fixed-window eval dataset over cached tensors.

    `run_rows`: iterable of dicts/records with run_id, player_pseudo_id; the caller is
    responsible for passing only runs allowed for the mode (train = fold train runs,
    eval = whatever is being embedded). Tensor files live under
    tensors_dir/<run_id>.npz.
    """

    def __init__(self, run_rows, tensors_dir, *, mode: str = "train",
                 window: int = WINDOW, hop: int = HOP,
                 max_masked_frac: float = MAX_MASKED_FRAC,
                 scaler: RobustScaler | None = None, seed: int = 42,
                 augment_noise: bool = False, augment_sens: bool = False,
                 max_cache: int | None = None):
        assert mode in ("train", "eval")
        self.mode, self.window, self.hop = mode, window, hop
        self.max_masked_frac = max_masked_frac
        self.scaler = scaler or RobustScaler()
        self.seed = seed
        self.augment_noise = augment_noise
        self.augment_sens = augment_sens
        self.epoch = 0
        self.tensors_dir = Path(tensors_dir)
        self.max_cache = max_cache

        self.players: list[str] = []
        self.runs: dict[str, list[str]] = {}
        self.run_lengths: dict[str, int] = {}
        self.cache: OrderedDict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()
        for r in run_rows:
            rid, pid = r["run_id"], r["player_pseudo_id"]
            p = self.tensors_dir / f"{rid}.npz"
            if max_cache is not None and "n_ticks_kept" in r:
                n_ticks = int(r["n_ticks_kept"])
                if n_ticks < window or not p.exists():
                    continue
                self.run_lengths[rid] = n_ticks
                self.runs.setdefault(pid, []).append(rid)
            else:
                try:
                    t = load_tensor(p)
                except FileNotFoundError:
                    continue
                if len(t[0]) < window:
                    continue  # runs shorter than a window can never be sampled
                self.run_lengths[rid] = len(t[0])
                self.cache[rid] = t
                if max_cache is not None and len(self.cache) > max_cache:
                    self.cache.popitem(last=False)
                self.runs.setdefault(pid, []).append(rid)
        self.players = sorted(self.runs)
        self._train_len = sum(self.run_lengths[rid] // self.window
                              for p in self.players for rid in self.runs[p])

    def _get(self, rid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            if rid in self.cache:
                if self.max_cache is not None:
                    self.cache.move_to_end(rid)
                return self.cache[rid]
        t = load_tensor(self.tensors_dir / f"{rid}.npz")
        with self._lock:
            self.cache[rid] = t
            if self.max_cache is not None and len(self.cache) > self.max_cache:
                self.cache.popitem(last=False)
        return t

    def raw_item(self, _idx: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Fast raw (float16 cont, int16 cat, label) slice for GPU-side scaling/aug."""
        rng = np.random.default_rng((self.seed, self.epoch, _idx))
        for _ in range(64):
            pi = int(rng.integers(len(self.players)))
            pid = self.players[pi]
            rlist = self.runs[pid]
            rid = rlist[int(rng.integers(len(rlist)))]
            cont, cat, mask = self._get(rid)
            n = len(cont)
            if n < self.window:
                continue
            start = int(rng.integers(n - self.window + 1))
            if mask[start:start + self.window].mean() <= self.max_masked_frac:
                return cont[start:start + self.window], cat[start:start + self.window], pi
        rid = self.runs[self.players[0]][0]
        cont, cat, _ = self._get(rid)
        return cont[:self.window], cat[:self.window], 0

    # ---- sizes ----
    def _eval_windows(self):
        out = []
        for pid in self.players:
            for rid in self.runs[pid]:
                cont, cat, mask = self._get(rid)
                for s in range(0, len(cont) - self.window + 1, self.hop):
                    if mask[s:s + self.window].mean() <= self.max_masked_frac:
                        out.append((pid, rid, s))
        return out

    def __len__(self) -> int:
        if self.mode == "eval":
            return len(self._eval_windows())
        return self._train_len

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    # ---- batch building ----
    def _crop(self, pid: str, rid: str, start: int, rng: np.random.Generator):
        cont, cat, mask = self._get(rid)
        w = cont[start:start + self.window]
        if mask[start:start + self.window].mean() > self.max_masked_frac:
            return None
        x = self.scaler.transform(w) if self.scaler.median_ is not None \
            else w.astype(np.float32)
        if self.mode == "train":
            if self.augment_noise:
                x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
            if self.augment_sens:
                x[:, CAMERA_VELOCITY_IDX] *= rng.uniform(0.8, 1.25)
        return x, cat[start:start + self.window].copy(), self.players.index(pid)

    def __getitem__(self, _idx):
        rng = np.random.default_rng((self.seed, self.epoch, _idx))
        if self.mode == "eval":
            pid, rid, s = self._eval_windows()[_idx]
            item = self._crop(pid, rid, s, rng)
            return item if item is not None else self.__getitem__(( _idx + 1) % len(self))
        for _ in range(64):
            pid = self.players[rng.integers(len(self.players))]
            rid = self.runs[pid][rng.integers(len(self.runs[pid]))]
            cont, _, _ = self._get(rid)
            n = len(cont)
            if n < self.window:
                continue
            item = self._crop(pid, rid, int(rng.integers(n - self.window + 1)), rng)
            if item is not None:
                return item
        # extremely masked run pool: fall back to a fixed first window of any run
        rid = self.runs[self.players[0]][0]
        return self._crop(self.players[0], rid, 0, rng) or (
            np.zeros((self.window, 18), np.float32), self._get(rid)[1][:self.window], 0)

    # ---- helpers ----
    @staticmethod
    def remap_cat(cat: np.ndarray) -> np.ndarray:
        """Map raw categorical values (-1 = unseen) to embedding indices."""
        out = cat.copy()
        for j, c in enumerate(CAT_CHANNELS):
            unk = CAT_UNKNOWN[c]
            col = out[:, j]
            col[col < 0] = unk
            col[col > unk] = unk  # unknown real value -> 'other' bucket too
        return out
