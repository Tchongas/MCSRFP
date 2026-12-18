"""14. Chapter Cards & Side-by-Side VS Dividers."""

from manim import *
from .theme import PALETTE, FONTS
from .cards import pill_badge
from .animations import pop_in, slide_in, smooth_wipe_out


def play_chapter_intro(
    scene: Scene,
    number: str,
    title: str,
    subtitle: str = "",
    accent: str = PALETTE.cyan,
    hold: float = 1.1,
):
    """Play a punchy full-screen chapter title card and clear it cleanly."""
    badge = pill_badge(f"PARTE {number}", color=accent, font_size=16)
    t = Text(title, font=FONTS["heading"], font_size=46, color=PALETTE.text, weight=BOLD)
    items = [badge, t]
    if subtitle:
        items.append(Text(subtitle, font=FONTS["body"], font_size=22, color=PALETTE.muted))
    group = VGroup(*items).arrange(DOWN, buff=0.22)

    scene.play(pop_in(badge, run_time=0.4), slide_in(t, direction=UP, run_time=0.55))
    if subtitle:
        scene.play(slide_in(items[2], direction=UP, run_time=0.4))
    scene.wait(hold)
    scene.play(smooth_wipe_out(group, direction=UP, run_time=0.45))


def vs_divider(
    height: float = 5.4,
    accent: str = PALETTE.rose,
) -> VGroup:
    """Vertical center divider with a crisp 'VS' badge for side-by-side comparisons."""
    line = Line(UP * (height / 2), DOWN * (height / 2), color=PALETTE.border_bright, stroke_width=2.0)
    badge = pill_badge("VS", color=accent, font_size=18)
    badge.move_to(ORIGIN)
    return VGroup(line, badge)
