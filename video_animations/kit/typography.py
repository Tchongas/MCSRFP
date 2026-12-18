"""2. Handcrafted Minecraft & Editorial Typography — real Minecraft fonts + hard pixel shadows."""

from typing import Dict, Optional
from manim import *
from .theme import PALETTE, FONTS


def mc_text(
    text: str,
    size: int = 26,
    color: str = PALETTE.text,
    font: str = FONTS["pixel"],
    shadow: bool = True,
    shadow_offset: float = 0.045,
    t2c: Optional[Dict[str, str]] = None,
    line_spacing: float = 1.2,
) -> Mobject:
    """Authentic Minecraft-style text with crisp hard drop shadow (2px down-right look)."""
    kwargs = dict(font=font, font_size=size, color=color, line_spacing=line_spacing)
    if t2c:
        kwargs["t2c"] = t2c
    main = Text(text, **kwargs)
    if not shadow:
        return main

    sh = Text(text, font=font, font_size=size, color=PALETTE.shadow, line_spacing=line_spacing)
    sh.shift(DOWN * shadow_offset + RIGHT * shadow_offset)
    return VGroup(sh, main)


def styled_text(
    text: str,
    size: int = 24,
    color: str = PALETTE.text,
    weight: str = NORMAL,
    font: str = FONTS["body"],
    shadow: bool = False,
    t2c: Optional[Dict[str, str]] = None,
    line_spacing: float = 1.2,
) -> Mobject:
    """Clean readable body text (Bahnschrift) with optional hard shadow."""
    kwargs = dict(font=font, font_size=size, color=color, weight=weight, line_spacing=line_spacing)
    if t2c:
        kwargs["t2c"] = t2c
    main = Text(text, **kwargs)
    if not shadow:
        return main
    sh = Text(text, font=font, font_size=size, color=PALETTE.shadow, weight=weight, line_spacing=line_spacing)
    sh.set_opacity(0.65).shift(DOWN * 0.035 + RIGHT * 0.035)
    return VGroup(sh, main)


def mono_label(
    text: str,
    size: int = 18,
    color: str = PALETTE.gold,
    weight: str = NORMAL,
) -> Mobject:
    """Crisp Minecraft-font label for numbers, ticks, and scores."""
    return mc_text(text, size=size, color=color, font=FONTS["pixel"], shadow=True, shadow_offset=0.03)


def highlight_text(
    text: str,
    highlights: Dict[str, str],
    size: int = 26,
    base_color: str = PALETTE.text,
    weight: str = NORMAL,
    font: str = FONTS["body"],
) -> Text:
    """Color specific substrings inside a sentence for visual emphasis."""
    return Text(text, font=font, font_size=size, color=base_color, weight=weight, t2c=highlights)


def title_block(
    title: str,
    subtitle: Optional[str] = None,
    kicker: Optional[str] = None,
    accent: str = PALETTE.gold,
    align=LEFT,
    title_size: int = 38,
) -> VGroup:
    """Minecraft Ten display title with optional pixel kicker and clean body subtitle."""
    items = []
    if kicker:
        items.append(mc_text(kicker.upper(), size=15, color=accent, font=FONTS["pixel"], shadow=True, shadow_offset=0.025))

    items.append(mc_text(title, size=title_size, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05))

    if subtitle:
        items.append(Text(subtitle, font=FONTS["body"], font_size=20, color=PALETTE.muted))

    return VGroup(*items).arrange(DOWN, aligned_edge=align, buff=0.14)
