"""Scene 07 (Voiceover-Ready): Ablation Study — Which gameplay data actually identifies a player."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    slide_in,
)


class AblationRanking(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        title = Text("O que importa?", font=FONTS["display"], font_size=38, color=PALETTE.text)
        title.to_corner(UL, buff=0.52)

        subtitle = Text("Impacto quando removemos cada dado", font=FONTS["pixel"], font_size=14, color=PALETTE.muted)
        subtitle.next_to(title, DOWN, aligned_edge=LEFT, buff=0.14)

        self.play(slide_in(title, direction=DOWN, run_time=0.8), FadeIn(subtitle, run_time=0.8))
        self.wait(1.6)

        # Real 60-epoch 23-channel ablation numbers from FINDINGS.md (dEER when removed/shuffled)
        items = [
            ("Camera (giro)", 92.9, PALETTE.diamond),
            ("Hotbar", 31.0, PALETTE.gold),
            ("Cliques / Ataque", 13.7, PALETTE.emerald),
            ("Inventario / Baus", 7.7, PALETTE.amethyst),
            ("F3 Pie Chart", 0.1, PALETTE.subtle),
            ("Render Distance", 0.0, PALETTE.subtle),
            ("Movimento", 0.0, PALETTE.subtle),
        ]

        bar_max_w = 7.0
        bar_h = 0.36
        start_y = 1.65
        row_step = 0.76
        track_left_x = -1.65

        for i, (label, val, col) in enumerate(items):
            y = start_y - i * row_step

            lbl = Text(label, font=FONTS["pixel"], font_size=16, color=PALETTE.text if val > 1.0 else PALETTE.muted)
            lbl.move_to([track_left_x - 0.35 - lbl.width / 2, y, 0])

            track = Rectangle(
                width=bar_max_w,
                height=bar_h,
                fill_color=PALETTE.slot_bg,
                fill_opacity=1.0,
                stroke_color=PALETTE.border,
                stroke_width=1.4,
            ).move_to([track_left_x + bar_max_w / 2, y, 0])

            target_w = max(0.06, bar_max_w * (val / 100.0)) if val > 0 else 0.04
            fill = Rectangle(
                width=0.04,
                height=bar_h - 0.06,
                fill_color=col,
                fill_opacity=0.95 if val > 0 else 0.35,
                stroke_width=0,
            ).align_to(track, LEFT).shift(RIGHT * 0.03).set_y(y)

            val_txt = Text(f"+{val:.1f}%", font=FONTS["pixel"], font_size=16, color=col if val > 1.0 else PALETTE.muted)
            val_txt.next_to(track, RIGHT, buff=0.3)

            self.play(FadeIn(VGroup(lbl, track), run_time=0.35))
            self.play(
                fill.animate.stretch_to_fit_width(target_w, about_edge=LEFT),
                FadeIn(val_txt, run_time=0.45),
                run_time=0.85 if val > 5 else 0.45,
                rate_func=ease_out_cubic,
            )
            self.wait(1.0 if i < 4 else 0.5)

        self.wait(5.0)
