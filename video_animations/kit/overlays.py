"""9. YouTube & Minecraft Overlay Elements — lower thirds, chapter cards, screen frames, toasts."""

from typing import Optional
from manim import *
from .theme import PALETTE, FONTS
from .cards import glass_card, pill_badge


def lower_third(
    title: str,
    subtitle: Optional[str] = None,
    accent: str = PALETTE.cyan,
) -> VGroup:
    """Clean broadcast-style lower-third anchored to bottom-left."""
    bar = RoundedRectangle(
        width=0.09,
        height=0.78 if subtitle else 0.48,
        corner_radius=0.04,
        fill_color=accent,
        fill_opacity=1.0,
        stroke_width=0,
    )
    t = Text(title, font=FONTS["heading"], font_size=24, color=PALETTE.text, weight=BOLD)
    if subtitle:
        s = Text(subtitle, font=FONTS["body"], font_size=16, color=PALETTE.muted)
        txt = VGroup(t, s).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
    else:
        txt = t
    row = VGroup(bar, txt).arrange(RIGHT, buff=0.22)
    card = glass_card(row, padding_x=0.3, padding_y=0.2, border_color=PALETTE.border, corner_radius=0.14)
    card.to_corner(DL, buff=0.55)
    return card


def screen_frame(
    label: str = "Minecraft Gameplay",
    width: float = 5.6,
    accent: str = PALETTE.border_bright,
    chroma_fill: Optional[str] = None,
) -> VGroup:
    """16:9 stylized video frame placeholder where gameplay can be dropped in an editor."""
    height = width * 9 / 16
    frame = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=0.16,
        fill_color=chroma_fill if chroma_fill else "#05070c",
        fill_opacity=1.0,
        stroke_color=accent,
        stroke_width=2.2,
    )
    badge = pill_badge(label, color=accent if accent != PALETTE.border_bright else PALETTE.cyan, font_size=14)
    badge.next_to(frame.get_top(), DOWN, buff=0.18).align_to(frame, LEFT).shift(RIGHT * 0.2)
    return VGroup(frame, badge)


def alert_toast(
    message: str,
    level: str = "danger",
    edge=DOWN,
    corner=None,
    buff: float = 0.4,
) -> VGroup:
    """Crisp floating notification toast (levels: 'danger', 'success', 'info')."""
    styles = {
        "danger": ("ALERTA", PALETTE.rose),
        "success": ("OK", PALETTE.emerald),
        "info": ("INFO", PALETTE.cyan),
    }
    tag, col = styles.get(level, ("INFO", PALETTE.cyan))
    badge = pill_badge(tag, color=col, font_size=14)
    msg = Text(message, font=FONTS["heading"], font_size=20, color=PALETTE.text, weight=MEDIUM)
    row = VGroup(badge, msg).arrange(RIGHT, buff=0.22)
    toast = glass_card(row, padding_x=0.35, padding_y=0.2, accent=col, corner_radius=0.14)
    if corner is not None:
        toast.to_corner(corner, buff=buff)
    else:
        toast.to_edge(edge, buff=buff)
    return toast
