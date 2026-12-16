"""Angle helpers. Yaw is handled in degrees; replay values are i16 hundredths of a degree."""
from __future__ import annotations

import numpy as np


def wrap180(x):
    """Wrap angle(s) in degrees to [-180, 180)."""
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


def nearest_equivalent(angle: float, reference: float) -> float:
    """Return angle + 360*k, choosing k so the result is closest to reference.

    Used when an absolute yaw arrives while we hold an unwrapped running yaw:
    keeps the series continuous instead of jumping by 360 degrees.
    """
    return angle + 360.0 * round((reference - angle) / 360.0)


def wrap_diff(a) -> np.ndarray:
    """Per-step difference of a possibly-wrapped angle series, wrap-safe. First element is 0."""
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return a.copy()
    return wrap180(np.diff(a, prepend=a[:1]))


def angular_velocity(angle_unwrapped) -> np.ndarray:
    """Per-step difference of an already-unwrapped series. First element is 0."""
    a = np.asarray(angle_unwrapped, dtype=np.float64)
    if a.size == 0:
        return a.copy()
    return np.diff(a, prepend=a[:1])
