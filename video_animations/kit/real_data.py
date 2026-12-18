"""15. Real Replay Track Loader — feed actual MCSR 20 Hz telemetry into Manim plots."""

from pathlib import Path
from typing import Dict, Optional
import numpy as np


DEFAULT_TRACKS_DIR = Path(r"E:\TCC data\mcsrfp_tracks_v1.4\data\tracks")


def load_track_snippet(
    track_path: Optional[Path] = None,
    start_tick: int = 1000,
    n_ticks: int = 200,
) -> Dict[str, np.ndarray]:
    """Load real 20 Hz d_yaw, speed, and held_slot from a built .npz track (with synthetic fallback)."""
    path = Path(track_path) if track_path else None
    if path is None and DEFAULT_TRACKS_DIR.exists():
        candidates = sorted(DEFAULT_TRACKS_DIR.glob("*.npz"))
        if candidates:
            path = candidates[0]

    if path is not None and path.exists():
        data = np.load(path, allow_pickle=False)
        yaw = data["yaw"].astype(np.float32)
        x = data["x"].astype(np.float32)
        z = data["z"].astype(np.float32)
        held = data["held_slot"].astype(np.int32)

        t0 = min(start_tick, max(0, len(yaw) - n_ticks - 2))
        t1 = min(len(yaw), t0 + n_ticks + 1)

        d_yaw = np.diff(yaw[t0:t1])
        d_yaw = np.clip(d_yaw, -45.0, 45.0) / 45.0

        dx = np.diff(x[t0:t1])
        dz = np.diff(z[t0:t1])
        speed = np.hypot(dx, dz)
        speed = np.clip(speed, 0.0, 0.6) / 0.6

        t = np.arange(len(d_yaw), dtype=np.float32) / 20.0
        return {
            "t": t,
            "d_yaw": d_yaw,
            "speed": speed,
            "held_slot": held[t0 : t0 + len(d_yaw)],
            "source": str(path.name),
        }

    # Synthetic fallback if no .npz track is available
    t = np.arange(n_ticks, dtype=np.float32) / 20.0
    d_yaw = 0.6 * np.sin(2.5 * t) + 0.3 * np.sin(7.0 * t)
    speed = 0.55 + 0.3 * np.sin(1.4 * t)
    held = np.array([(i // 25) % 9 for i in range(n_ticks)], dtype=np.int32)
    return {"t": t, "d_yaw": d_yaw, "speed": speed, "held_slot": held, "source": "synthetic"}
