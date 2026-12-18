"""4. Layout & Composition Helpers — auto-fit, split screens, and grids."""

from typing import Sequence, Tuple
from manim import *


def auto_fit(
    mobj: Mobject,
    max_width: float = 12.4,
    max_height: float = 6.6,
) -> Mobject:
    """Scale down a mobject only if it exceeds the given bounds."""
    if mobj.width > max_width:
        mobj.scale_to_fit_width(max_width)
    if mobj.height > max_height:
        mobj.scale_to_fit_height(max_height)
    return mobj


def split_screen(
    left: Mobject,
    right: Mobject,
    ratio: float = 0.46,
    total_width: float = 12.6,
    gap: float = 0.5,
    y_offset: float = -0.2,
) -> Tuple[Mobject, Mobject]:
    """Place two mobjects side-by-side with controlled width budgets and clean centering."""
    left_w = (total_width - gap) * ratio
    right_w = (total_width - gap) * (1.0 - ratio)

    auto_fit(left, max_width=left_w, max_height=5.8)
    auto_fit(right, max_width=right_w, max_height=5.8)

    left_x = -total_width / 2 + left_w / 2
    right_x = total_width / 2 - right_w / 2

    left.move_to([left_x, y_offset, 0])
    right.move_to([right_x, y_offset, 0])
    return left, right


def card_grid(
    items: Sequence[Mobject],
    cols: int = 2,
    buff_x: float = 0.4,
    buff_y: float = 0.35,
) -> VGroup:
    """Arrange cards or mobjects into a balanced grid."""
    grid = VGroup(*items).arrange_in_grid(
        cols=cols,
        buff=(buff_x, buff_y),
        cell_alignment=ORIGIN,
    )
    return grid


def safe_frame(margin_x: float = 0.7, margin_y: float = 0.5) -> Rectangle:
    """Invisible reference rectangle representing the YouTube title-safe area."""
    return Rectangle(
        width=config.frame_width - 2 * margin_x,
        height=config.frame_height - 2 * margin_y,
        stroke_opacity=0,
        fill_opacity=0,
    )
