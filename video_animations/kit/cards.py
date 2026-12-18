"""3. Tactile Minecraft Stone/Deepslate Panels — chiseled bevels, inset slots, and clean tags."""

from typing import Optional
from manim import *
from .theme import PALETTE, FONTS
from .typography import mc_text


def mc_panel(
    content: Mobject,
    padding_x: float = 0.38,
    padding_y: float = 0.3,
    inset: bool = False,
    fill_color: Optional[str] = None,
    accent: Optional[str] = None,
    min_width: float = 0.0,
    min_height: float = 0.0,
) -> VGroup:
    """Authentic Minecraft beveled stone/deepslate panel (crisp square corners, 3D chisel bevel)."""
    w = max(content.width + 2 * padding_x, min_width)
    h = max(content.height + 2 * padding_y, min_height)

    bg_col = fill_color if fill_color else (PALETTE.slot_bg if inset else PALETTE.surface)
    top_left_col = PALETTE.bevel_dark if inset else PALETTE.bevel_light
    bot_right_col = PALETTE.bevel_light if inset else PALETTE.bevel_dark

    # Outer 1px black pixel border
    outer = Rectangle(
        width=w + 0.08,
        height=h + 0.08,
        fill_color=PALETTE.bevel_dark,
        fill_opacity=1.0,
        stroke_width=0,
    )
    body = Rectangle(
        width=w,
        height=h,
        fill_color=bg_col,
        fill_opacity=1.0,
        stroke_width=0,
    )

    # 3D bevel edges (top + left light, bottom + right dark — inverted if inset)
    tl = body.get_corner(UL)
    tr = body.get_corner(UR)
    bl = body.get_corner(DL)
    br = body.get_corner(DR)

    top_edge = Line(tl, tr, color=top_left_col, stroke_width=3.2)
    left_edge = Line(tl, bl, color=top_left_col, stroke_width=3.2)
    bot_edge = Line(bl, br, color=bot_right_col, stroke_width=3.2)
    right_edge = Line(tr, br, color=bot_right_col, stroke_width=3.2)

    content.move_to(body.get_center())
    parts = [outer, body, top_edge, left_edge, bot_edge, right_edge]

    if accent:
        # Subtle left vertical mineral strip (instead of glowing neon top bar)
        strip = Rectangle(
            width=0.07,
            height=h - 0.14,
            fill_color=accent,
            fill_opacity=1.0,
            stroke_width=0,
        ).align_to(body, LEFT).shift(RIGHT * 0.06)
        parts.append(strip)

    parts.append(content)
    return VGroup(*parts)


# Backward-compatible alias so existing scenes automatically get the handcrafted Minecraft look
def glass_card(
    content: Mobject,
    padding_x: float = 0.38,
    padding_y: float = 0.3,
    accent: Optional[str] = None,
    fill_color: Optional[str] = None,
    fill_opacity: float = 1.0,
    border_color: str = PALETTE.border,
    corner_radius: float = 0.0,
    min_width: float = 0.0,
    min_height: float = 0.0,
) -> VGroup:
    return mc_panel(
        content,
        padding_x=padding_x,
        padding_y=padding_y,
        inset=False,
        fill_color=fill_color,
        accent=accent,
        min_width=min_width,
        min_height=min_height,
    )


def pill_badge(
    text: str,
    color: str = PALETTE.gold,
    font_size: int = 14,
    mono: bool = True,
) -> VGroup:
    """Crisp blocky Minecraft tag (no generic rounded SaaS pill)."""
    lbl = mc_text(
        text,
        size=font_size,
        color=color,
        font=FONTS["pixel"] if mono else FONTS["body"],
        shadow=True,
        shadow_offset=0.025,
    )
    box = Rectangle(
        width=lbl.width + 0.32,
        height=lbl.height + 0.18,
        fill_color=PALETTE.slot_bg,
        fill_opacity=1.0,
        stroke_color=color,
        stroke_width=1.8,
    )
    lbl.move_to(box.get_center())
    return VGroup(box, lbl)


def stat_card(
    value: str,
    label: str,
    sublabel: Optional[str] = None,
    accent: str = PALETTE.emerald,
    min_width: float = 3.2,
) -> VGroup:
    """Minecraft-styled metric card with display number and chiseled bevel."""
    val_txt = mc_text(value, size=44, color=accent, font=FONTS["display"], shadow=True, shadow_offset=0.05)
    lbl_txt = Text(label, font=FONTS["body"], font_size=20, color=PALETTE.text)
    items = [val_txt, lbl_txt]
    if sublabel:
        items.append(Text(sublabel, font=FONTS["body"], font_size=15, color=PALETTE.muted))
    inner = VGroup(*items).arrange(DOWN, buff=0.1)
    return mc_panel(inner, padding_x=0.45, padding_y=0.32, accent=accent, min_width=min_width)


def callout_banner(
    text: str,
    accent: str = PALETTE.gold,
    tag: Optional[str] = None,
    font_size: int = 20,
) -> VGroup:
    """Clean Minecraft-styled callout bar."""
    parts = []
    if tag:
        parts.append(pill_badge(tag, color=accent, font_size=13))
    parts.append(Text(text, font=FONTS["body"], font_size=font_size, color=PALETTE.text))
    row = VGroup(*parts).arrange(RIGHT, buff=0.25)
    return mc_panel(row, padding_x=0.38, padding_y=0.2, accent=accent)
