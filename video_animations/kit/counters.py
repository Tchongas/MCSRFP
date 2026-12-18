"""6. Animated Counters, Progress Bars, and Similarity Meters."""

from typing import Optional, Tuple
from manim import *
from manim.utils.rate_functions import ease_out_cubic
from .theme import PALETTE, FONTS


def animated_counter(
    start: float = 0.0,
    end: float = 100.0,
    prefix: str = "",
    suffix: str = "%",
    decimals: int = 1,
    font_size: int = 48,
    color: str = PALETTE.emerald,
) -> Tuple[ValueTracker, VGroup]:
    """Return (tracker, container_group). Moving container_group keeps the counter anchored."""
    tracker = ValueTracker(start)
    anchor = Dot(ORIGIN, radius=0.001, fill_opacity=0, stroke_opacity=0)

    def _fmt():
        val = tracker.get_value()
        txt = f"{prefix}{val:.{decimals}f}{suffix}" if decimals > 0 else f"{prefix}{int(round(val))}{suffix}"
        t = Text(txt, font=FONTS["mono"], font_size=font_size, color=color, weight=BOLD)
        t.move_to(anchor.get_center())
        return t

    mobj = always_redraw(_fmt)
    return tracker, VGroup(anchor, mobj)


def similarity_meter(
    label: str,
    target_value: float = 0.93,
    color: str = PALETTE.rose,
    width: float = 5.4,
    height: float = 0.28,
    threshold: Optional[float] = 0.75,
) -> Tuple[VGroup, ValueTracker]:
    """Sleek horizontal similarity bar with animated fill, percentage readout, and optional threshold tick."""
    tracker = ValueTracker(0.0)

    lbl = Text(label, font=FONTS["heading"], font_size=20, color=PALETTE.text, weight=MEDIUM)
    track = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=height / 2,
        fill_color=PALETTE.surface_alt,
        fill_opacity=1.0,
        stroke_color=PALETTE.border,
        stroke_width=1.5,
    )

    def _make_fill():
        v = max(0.0, min(1.0, tracker.get_value()))
        w = max(height, width * v)
        bar = RoundedRectangle(
            width=w,
            height=height,
            corner_radius=height / 2,
            fill_color=color,
            fill_opacity=0.0 if v <= 0.005 else 0.95,
            stroke_width=0,
        )
        bar.align_to(track, LEFT)
        bar.set_y(track.get_y())
        return bar

    fill = always_redraw(_make_fill)

    def _make_pct():
        pct = int(round(tracker.get_value() * 100))
        t = Text(f"{pct}%", font=FONTS["mono"], font_size=22, color=color, weight=BOLD)
        t.next_to(track, RIGHT, buff=0.28)
        return t

    pct_txt = always_redraw(_make_pct)

    lbl.next_to(track, UP, aligned_edge=LEFT, buff=0.14)
    parts = [lbl, track, fill, pct_txt]

    if threshold is not None:
        tx = track.get_left()[0] + width * threshold
        tick = Line(
            [tx, track.get_bottom()[1] - 0.08, 0],
            [tx, track.get_top()[1] + 0.08, 0],
            color=PALETTE.amber,
            stroke_width=2.5,
        )
        parts.append(tick)

    group = VGroup(*parts)
    group.target_value = target_value
    return group, tracker


def animate_meter(tracker: ValueTracker, value: float, run_time: float = 1.1) -> Animation:
    """Animate a similarity_meter tracker smoothly to its target value."""
    return tracker.animate(run_time=run_time, rate_func=ease_out_cubic).set_value(value)
