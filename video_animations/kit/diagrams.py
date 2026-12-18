"""7. Flowcharts, Pipeline Nodes, Glowing Connectors, and Signal Pulses."""

from typing import List, Optional, Sequence, Tuple
from manim import *
from .theme import PALETTE, FONTS
from .cards import glass_card


def flow_node(
    title: str,
    subtitle: Optional[str] = None,
    accent: str = PALETTE.cyan,
    min_width: float = 2.3,
    min_height: float = 1.0,
) -> VGroup:
    """Clean rounded node for pipeline / architecture diagrams."""
    t = Text(title, font=FONTS["heading"], font_size=22, color=PALETTE.text, weight=BOLD)
    if subtitle:
        s = Text(subtitle, font=FONTS["body"], font_size=14, color=PALETTE.muted)
        inner = VGroup(t, s).arrange(DOWN, buff=0.08)
    else:
        inner = t
    return glass_card(
        inner,
        padding_x=0.32,
        padding_y=0.22,
        accent=accent,
        min_width=min_width,
        min_height=min_height,
    )


def connect_nodes(
    src: Mobject,
    dst: Mobject,
    color: str = PALETTE.border_bright,
    curved: bool = False,
    angle: float = 0.35,
    buff: float = 0.14,
) -> Mobject:
    """Connect two nodes with a clean arrow (straight or curved)."""
    if curved:
        return CurvedArrow(
            src.get_right() + RIGHT * buff,
            dst.get_left() + LEFT * buff,
            angle=angle,
            color=color,
            stroke_width=2.8,
            tip_length=0.18,
        )
    return Arrow(
        src.get_right(),
        dst.get_left(),
        buff=buff,
        color=color,
        stroke_width=2.8,
        max_tip_length_to_length_ratio=0.16,
    )


def pipeline_row(
    specs: Sequence[Tuple[str, Optional[str], str]],
    buff: float = 0.85,
) -> Tuple[VGroup, VGroup]:
    """Build a horizontal pipeline from [(title, subtitle, accent), ...]. Returns (nodes, arrows)."""
    nodes = VGroup(*[flow_node(t, s, accent=c) for t, s, c in specs]).arrange(RIGHT, buff=buff)
    arrows = VGroup(*[connect_nodes(nodes[i], nodes[i + 1], color=specs[i][2]) for i in range(len(nodes) - 1)])
    return nodes, arrows


def animate_signal_pulse(
    arrow: Mobject,
    color: str = PALETTE.cyan,
    run_time: float = 0.7,
) -> Animation:
    """Send a glowing dot traveling along a connector arrow."""
    dot = Dot(color=color, radius=0.08)
    glow = Dot(color=color, radius=0.18, fill_opacity=0.28)
    packet = VGroup(glow, dot)
    return Succession(
        FadeIn(packet, run_time=0.05),
        MoveAlongPath(packet, arrow, run_time=run_time),
        FadeOut(packet, run_time=0.08),
    )
