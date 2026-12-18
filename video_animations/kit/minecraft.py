"""11. Authentic Minecraft UI Widgets — beveled hotbar, XP bar, blocky player markers, chips, phases."""

from typing import Optional, Sequence, Tuple
from manim import *
from manim.utils.rate_functions import ease_out_cubic
from .theme import PALETTE, FONTS
from .typography import mc_text
from .cards import mc_panel, pill_badge


def mc_player_marker(color: str = PALETTE.diamond, size: float = 0.2) -> VGroup:
    """Crisp blocky Minecraft-style square marker with dark outline and top-left pixel highlight."""
    outer = Square(side_length=size + 0.05, fill_color=PALETTE.bevel_dark, fill_opacity=1.0, stroke_width=0)
    body = Square(side_length=size, fill_color=color, fill_opacity=1.0, stroke_width=0)
    hi = Square(side_length=size * 0.34, fill_color=WHITE, fill_opacity=0.35, stroke_width=0)
    hi.align_to(body, UL).shift(DR * 0.02)
    return VGroup(outer, body, hi)


def xp_progress_bar(
    tracker: ValueTracker,
    max_val: float = 30.0,
    width: float = 4.35,
    height: float = 0.22,
    segments: int = 15,
    color: str = PALETTE.emerald,
) -> VGroup:
    """Classic Minecraft segmented XP bar driven by a ValueTracker."""
    track = Rectangle(
        width=width,
        height=height,
        fill_color=PALETTE.slot_bg,
        fill_opacity=1.0,
        stroke_color=PALETTE.bevel_dark,
        stroke_width=2.5,
    )

    def _make_fill():
        frac = max(0.0, min(1.0, tracker.get_value() / max_val))
        w = width * frac
        if w <= 0.02:
            return VGroup()
        bar = Rectangle(
            width=w,
            height=height - 0.05,
            fill_color=color,
            fill_opacity=1.0,
            stroke_width=0,
        ).align_to(track, LEFT).set_y(track.get_y())
        # Subtle top highlight strip like MC XP bar
        top_hi = Rectangle(
            width=w,
            height=(height - 0.05) * 0.35,
            fill_color=WHITE,
            fill_opacity=0.25,
            stroke_width=0,
        ).align_to(bar, UL)
        return VGroup(bar, top_hi)

    fill = always_redraw(_make_fill)

    # Segment divider ticks
    ticks = VGroup()
    for i in range(1, segments):
        x = track.get_left()[0] + width * (i / segments)
        ticks.add(
            Line(
                [x, track.get_bottom()[1], 0],
                [x, track.get_top()[1], 0],
                color=PALETTE.bevel_dark,
                stroke_width=1.6,
            )
        )
    ticks.set_z_index(2)

    return VGroup(track, fill, ticks)


def hotbar_widget(
    active_slot: int = 0,
    labels: Optional[Sequence[str]] = None,
    slot_size: float = 0.62,
    accent: str = PALETTE.gold,
) -> Tuple[VGroup, Rectangle, VGroup]:
    """Authentic square beveled 9-slot Minecraft hotbar."""
    slots = VGroup()
    for i in range(9):
        sq = Rectangle(
            width=slot_size,
            height=slot_size,
            fill_color=PALETTE.slot_bg,
            fill_opacity=1.0,
            stroke_color=PALETTE.border,
            stroke_width=1.6,
        )
        num = Text(str(i + 1), font=FONTS["pixel"], font_size=11, color=PALETTE.subtle)
        num.move_to(sq.get_corner(UL) + DR * 0.13)
        parts = [sq, num]
        if labels and i < len(labels) and labels[i]:
            lbl = mc_text(labels[i], size=12, color=PALETTE.text, font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
            lbl.move_to(sq.get_center() + DOWN * 0.04)
            parts.append(lbl)
        slots.add(VGroup(*parts))

    slots.arrange(RIGHT, buff=0.06)

    selector = Rectangle(
        width=slot_size + 0.08,
        height=slot_size + 0.08,
        fill_opacity=0,
        stroke_color=accent,
        stroke_width=3.5,
    ).move_to(slots[active_slot].get_center())

    outer = mc_panel(VGroup(slots, selector), padding_x=0.14, padding_y=0.14, inset=False)
    return outer, selector, slots


def animate_slot_switch(
    selector: Rectangle,
    slots: VGroup,
    target_slot: int,
    run_time: float = 0.25,
) -> Animation:
    """Snappy hotbar slot switch animation."""
    return selector.animate(run_time=run_time, rate_func=ease_out_cubic).move_to(slots[target_slot].get_center())


def player_avatar_chip(
    name: str,
    color: str = PALETTE.diamond,
    tag: Optional[str] = None,
    tag_color: Optional[str] = None,
    boxed: bool = False,
) -> VGroup:
    """Clean Minecraft-head icon + player name + optional tag (open by default — no box-in-box clutter!)."""
    head_bg = Square(side_length=0.44, fill_color=PALETTE.bevel_dark, fill_opacity=1.0, stroke_width=0)
    head = Square(side_length=0.38, fill_color=color, fill_opacity=0.85, stroke_width=0)
    eye_l = Square(side_length=0.075, fill_color=PALETTE.bevel_dark, fill_opacity=1, stroke_width=0).move_to(head.get_center() + LEFT * 0.085 + UP * 0.03)
    eye_r = Square(side_length=0.075, fill_color=PALETTE.bevel_dark, fill_opacity=1, stroke_width=0).move_to(head.get_center() + RIGHT * 0.085 + UP * 0.03)
    avatar = VGroup(head_bg, head, eye_l, eye_r)

    name_txt = mc_text(name, size=19, color=PALETTE.text, font=FONTS["pixel"], shadow=True, shadow_offset=0.03)
    row_items = [avatar, name_txt]
    if tag:
        row_items.append(
            Text(tag, font=FONTS["body"], font_size=15, color=tag_color or PALETTE.muted)
        )

    row = VGroup(*row_items).arrange(RIGHT, buff=0.22)
    if boxed:
        return mc_panel(row, padding_x=0.24, padding_y=0.14, accent=color)
    return row


def timeline_phases_bar(
    active_index: Optional[int] = None,
    phases: Sequence[str] = ("Overworld", "Nether", "Bastion", "Fortress", "Stronghold", "End"),
    accent: str = PALETTE.gold,
) -> VGroup:
    """Horizontal blocky MCSR speedrun phase progression bar."""
    pills = VGroup()
    for i, name in enumerate(phases):
        is_active = active_index is not None and i == active_index
        is_done = active_index is not None and i < active_index
        col = accent if is_active else (PALETTE.emerald if is_done else PALETTE.border)
        txt = mc_text(
            name,
            size=13,
            color=PALETTE.text if (is_active or is_done) else PALETTE.muted,
            font=FONTS["pixel"],
            shadow=True,
            shadow_offset=0.02,
        )
        box = Rectangle(
            width=txt.width + 0.3,
            height=0.4,
            fill_color=PALETTE.surface if is_active else PALETTE.slot_bg,
            fill_opacity=1.0,
            stroke_color=col,
            stroke_width=2.2 if is_active else 1.4,
        )
        txt.move_to(box.get_center())
        pills.add(VGroup(box, txt))

    pills.arrange(RIGHT, buff=0.14)
    return pills
