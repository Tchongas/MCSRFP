"""8. Stylized Data & Signal Plots — glowing waves, player clusters, and bar comparisons."""

from typing import Callable, List, Sequence, Tuple
import numpy as np
from manim import *
from .theme import PALETTE, FONTS
from .cards import glass_card


def signal_strip(
    label: str,
    fn: Callable[[float], float],
    color: str = PALETTE.cyan,
    x_max: float = 8.0,
    width: float = 8.2,
    height: float = 1.15,
    step_mode: bool = False,
) -> Tuple[VGroup, VMobject, Axes]:
    """Create a sleek time-series signal track with label, subtle axes, and glowing curve."""
    ax = Axes(
        x_range=[0, x_max, 1],
        y_range=[-1.2, 1.2, 1],
        x_length=width,
        y_length=height,
        axis_config={"color": PALETTE.border, "stroke_width": 1.6, "include_ticks": False},
        tips=False,
    )
    lbl = Text(label, font=FONTS["heading"], font_size=19, color=color, weight=BOLD)
    lbl.next_to(ax, LEFT, buff=0.35)

    if step_mode:
        xs = np.linspace(0, x_max, 140)
        pts = [ax.c2p(x, fn(x)) for x in xs]
        curve = VMobject(color=color, stroke_width=3.0)
        curve.set_points_as_corners(pts)
    else:
        curve = ax.plot(fn, x_range=[0, x_max, 0.04], color=color, stroke_width=3.2)

    return VGroup(lbl, ax), curve, ax


def cluster_cloud(
    plane: NumberPlane,
    center: Tuple[float, float],
    points: Sequence[Tuple[float, float]],
    label: str,
    color: str = PALETTE.cyan,
    radius: float = 0.72,
    label_dir=UP,
) -> VGroup:
    """Stylized player cluster: soft translucent halo, inner dots, centroid crosshair, and label."""
    c_pt = plane.c2p(*center)
    halo = Circle(
        radius=radius,
        color=color,
        stroke_width=2.0,
        fill_color=color,
        fill_opacity=0.13,
    ).move_to(c_pt)
    dots = VGroup(*[Dot(plane.c2p(x, y), color=color, radius=0.075) for x, y in points])
    centroid = Dot(c_pt, color=WHITE, radius=0.055)
    lbl = Text(label, font=FONTS["heading"], font_size=18, color=color, weight=BOLD)
    lbl.next_to(halo, label_dir, buff=0.12)
    return VGroup(halo, dots, centroid, lbl)


def bar_comparison(
    items: Sequence[Tuple[str, float, str]],
    max_val: float = 100.0,
    bar_width: float = 4.6,
    bar_height: float = 0.34,
    suffix: str = "%",
) -> VGroup:
    """Clean horizontal bar comparison chart with aligned tracks wrapped in a dark card."""
    rows = VGroup()
    for i, (name, val, col) in enumerate(items):
        y = -i * (bar_height + 0.28)
        track = RoundedRectangle(
            width=bar_width,
            height=bar_height,
            corner_radius=bar_height / 2,
            fill_color=PALETTE.surface_alt,
            fill_opacity=1.0,
            stroke_width=0,
        ).move_to([0, y, 0])

        fill_w = max(bar_height, bar_width * max(0.0, min(1.0, val / max_val)))
        fill = RoundedRectangle(
            width=fill_w,
            height=bar_height,
            corner_radius=bar_height / 2,
            fill_color=col,
            fill_opacity=0.92 if val > 0 else 0.0,
            stroke_width=0,
        ).align_to(track, LEFT).set_y(y)

        lbl = Text(name, font=FONTS["body"], font_size=18, color=PALETTE.text)
        lbl.next_to(track, LEFT, buff=0.32)

        val_txt = Text(f"{val:.1f}{suffix}", font=FONTS["mono"], font_size=18, color=col, weight=BOLD)
        val_txt.next_to(track, RIGHT, buff=0.25)

        rows.add(VGroup(lbl, track, fill, val_txt))

    return glass_card(rows, padding_x=0.45, padding_y=0.35)
