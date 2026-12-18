"""1. Handcrafted Minecraft Deepslate & Mineral Design System (zero AI-slop neon glass)."""

from dataclasses import dataclass
from manim import *


@dataclass(frozen=True)
class Palette:
    # Deepslate & Stone surfaces (warm charcoal, not Tailwind slate-950)
    bg: str = "#161619"
    surface: str = "#222227"
    surface_alt: str = "#19191e"
    slot_bg: str = "#131317"

    # Classic Minecraft bevel edges (light top/left, dark bottom/right)
    bevel_light: str = "#52555e"
    bevel_dark: str = "#0b0b0e"
    border: str = "#383a42"
    border_bright: str = "#6b6f7a"

    # High-legibility text
    text: str = "#f0f0f2"
    muted: str = "#a6a9b2"
    subtle: str = "#6d717d"
    shadow: str = "#0a0a0d"

    # Minecraft Mineral Accents (used purposefully, not as neon wallpaper)
    diamond: str = "#4aedd9"
    gold: str = "#ffaa00"
    emerald: str = "#4ade80"
    redstone: str = "#f25555"
    amethyst: str = "#c084fc"
    copper: str = "#e8844f"

    # Aliases for backward compatibility with existing scenes
    cyan: str = "#4aedd9"
    blue: str = "#55aaff"
    indigo: str = "#7b8cff"
    violet: str = "#c084fc"
    amber: str = "#ffaa00"
    orange: str = "#e8844f"
    rose: str = "#f25555"
    red: str = "#f25555"


PALETTE = Palette()

FONTS = {
    "display": "Minecraft Ten",   # Bold Minecraft title font (installed on Windows)
    "pixel": "Minecraft",         # Classic Minecraft UI font (installed on Windows)
    "heading": "Minecraft Ten",
    "body": "Bahnschrift",        # Clean, crisp readable body font
    "mono": "Minecraft",
    "condensed": "Bahnschrift",
}


def apply_theme(scene: Scene, dot_grid: bool = True, grid_opacity: float = 0.08):
    """Apply warm deepslate background and optional subtle stone-block grid."""
    scene.camera.background_color = PALETTE.bg
    if dot_grid:
        bg = make_block_grid_bg(opacity=grid_opacity)
        scene.add(bg)
        return bg
    return None


def make_block_grid_bg(
    step: float = 0.8,
    color: str = PALETTE.border,
    opacity: float = 0.08,
) -> VGroup:
    """Subtle Minecraft block-grid lines (replaces generic SaaS dot matrix)."""
    lines = VGroup()
    for x in [i * step for i in range(-9, 10)]:
        lines.add(Line([x, -4.5, 0], [x, 4.5, 0], color=color, stroke_width=1.0, stroke_opacity=opacity))
    for y in [i * step for i in range(-5, 6)]:
        lines.add(Line([-7.5, y, 0], [7.5, y, 0], color=color, stroke_width=1.0, stroke_opacity=opacity))
    lines.set_z_index(-10)
    return lines


# Alias for backward compatibility
make_dot_grid_bg = make_block_grid_bg
