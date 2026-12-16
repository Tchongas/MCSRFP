"""Spectator-tail truncation (docs/replay-format.md, 'Quit pauses')."""
from __future__ import annotations

from typing import Sequence

QUIT_PAUSE_TICKS = 600  # 30 s at 20 ticks/s


def find_quit_tick(
    pause_events: Sequence[tuple[int, bool]],
    last_tick: int,
    min_ticks: int = QUIT_PAUSE_TICKS,
) -> int | None:
    """Return the tick where behaviour should be cut, or None.

    pause_events: (tick, paused) in recording order. The pause is "unclosed" when the
    final PAUSE record is True. Its start is the earliest tick of the trailing run of
    True records. It counts as a quit when it lasts >= min_ticks to the end of the replay.
    """
    start: int | None = None
    for tick, paused in reversed(pause_events):
        if paused:
            start = tick
        else:
            break
    if start is None:
        return None
    return start if last_tick - start >= min_ticks else None
