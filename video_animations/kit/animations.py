"""5. Smooth Motion Presets — snappy YouTube-style entrances and accents."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic, ease_out_back


def pop_in(mobj: Mobject, run_time: float = 0.55) -> Animation:
    """Snappy scale-up + fade-in with subtle overshoot."""
    return FadeIn(mobj, scale=0.82, run_time=run_time, rate_func=ease_out_back)


def slide_in(
    mobj: Mobject,
    direction=UP,
    distance: float = 0.35,
    run_time: float = 0.6,
) -> Animation:
    """Clean directional slide + fade with cubic ease-out."""
    return FadeIn(mobj, shift=direction * distance, run_time=run_time, rate_func=ease_out_cubic)


def stagger_in(
    group: VGroup,
    direction=UP,
    distance: float = 0.25,
    lag_ratio: float = 0.12,
    run_time: float = 0.9,
) -> Animation:
    """Staggered entrance for lists, cards, or clusters."""
    return LaggedStart(
        *[slide_in(m, direction=direction, distance=distance, run_time=run_time * 0.65) for m in group],
        lag_ratio=lag_ratio,
        run_time=run_time,
    )


def pulse_ring(
    center,
    color: str = "#38bdf8",
    start_radius: float = 0.12,
    end_radius: float = 0.85,
    run_time: float = 0.9,
) -> Animation:
    """Expanding radar ring that fades out — great for highlighting a match or event."""
    ring = Circle(radius=start_radius, color=color, stroke_width=3.5).move_to(center)
    return Succession(
        FadeIn(ring, run_time=0.05),
        ring.animate(run_time=run_time, rate_func=ease_out_cubic)
        .scale(end_radius / start_radius)
        .set_stroke(opacity=0),
        FadeOut(ring, run_time=0.01),
    )


def smooth_wipe_out(mobj: Mobject, direction=DOWN, distance: float = 0.25, run_time: float = 0.45) -> Animation:
    """Clean exit transition."""
    return FadeOut(mobj, shift=direction * distance, run_time=run_time, rate_func=ease_out_cubic)
