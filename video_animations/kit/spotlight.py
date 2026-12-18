"""13. Spotlight & Attention Helpers — dim background, pointer callouts, and focus boxes."""

from typing import Iterable, List
from manim import *
from .theme import PALETTE, FONTS
from .cards import pill_badge


def dim_except(
    all_items: Iterable[Mobject],
    keep: Iterable[Mobject],
    dim_opacity: float = 0.16,
    run_time: float = 0.5,
) -> List[Animation]:
    """Return animations that fade everything in `all_items` except those in `keep`."""
    keep_set = set(keep)
    return [
        m.animate(run_time=run_time).set_opacity(1.0 if m in keep_set else dim_opacity)
        for m in all_items
    ]


def pointer_callout(
    target_point,
    text: str,
    direction=UR,
    length: float = 0.9,
    color: str = PALETTE.amber,
    font_size: int = 16,
) -> VGroup:
    """Clean dot + angled leader line + pill label pointing at a specific feature."""
    dot = Dot(target_point, color=color, radius=0.065)
    elbow = target_point + normalize(direction) * length
    line = Line(target_point, elbow, color=color, stroke_width=2.2)
    badge = pill_badge(text, color=color, font_size=font_size, mono=False)
    badge.next_to(elbow, RIGHT if direction[0] >= 0 else LEFT, buff=0.1)
    return VGroup(dot, line, badge)


def highlight_box(
    mobj: Mobject,
    color: str = PALETTE.amber,
    buff: float = 0.16,
    corner_radius: float = 0.14,
) -> RoundedRectangle:
    """Glowing rounded focus box around any mobject."""
    return RoundedRectangle(
        width=mobj.width + 2 * buff,
        height=mobj.height + 2 * buff,
        corner_radius=corner_radius,
        fill_color=color,
        fill_opacity=0.08,
        stroke_color=color,
        stroke_width=2.6,
    ).move_to(mobj.get_center())
