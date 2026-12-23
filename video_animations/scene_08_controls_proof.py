"""Scene 08 (Voiceover-Ready): Controls & Robustness — Proving the model isn't cheating."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    slide_in,
)


class ControlsProof(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        title = Text("Testes de Controle", font=FONTS["display"], font_size=38, color=PALETTE.text)
        title.to_corner(UL, buff=0.52)

        subtitle = Text("Taxa de acerto (Rank-1) em 33.493 partidas", font=FONTS["pixel"], font_size=14, color=PALETTE.muted)
        subtitle.next_to(title, DOWN, aligned_edge=LEFT, buff=0.14)

        self.play(slide_in(title, direction=DOWN, run_time=0.8), FadeIn(subtitle, run_time=0.8))
        self.wait(1.8)

        # Real 60-epoch S6 control numbers from FINDINGS.md
        controls = [
            ("Modelo Completo", 99.95, PALETTE.emerald),
            ("Sem Render Distance", 99.96, PALETTE.diamond),
            ("Sensibilidade 0.5x - 2x", 99.96, PALETTE.gold),
            ("Tempo Embaralhado", 0.44, PALETTE.redstone),
        ]

        bar_max_w = 6.6
        bar_h = 0.52
        start_y = 1.25
        row_step = 1.18
        track_left_x = -1.25

        for label, val, col in controls:
            y = start_y - controls.index((label, val, col)) * row_step

            lbl = Text(label, font=FONTS["pixel"], font_size=17, color=PALETTE.text)
            lbl.move_to([track_left_x - 0.35 - lbl.width / 2, y, 0])

            track = Rectangle(
                width=bar_max_w,
                height=bar_h,
                fill_color=PALETTE.slot_bg,
                fill_opacity=1.0,
                stroke_color=PALETTE.border,
                stroke_width=1.6,
            ).move_to([track_left_x + bar_max_w / 2, y, 0])

            target_w = max(0.08, bar_max_w * (val / 100.0))
            fill = Rectangle(
                width=0.06,
                height=bar_h - 0.08,
                fill_color=col,
                fill_opacity=0.95,
                stroke_width=0,
            ).align_to(track, LEFT).shift(RIGHT * 0.04).set_y(y)

            val_txt = Text(f"{val:.2f}%", font=FONTS["pixel"], font_size=20, color=col)
            val_txt.next_to(track, RIGHT, buff=0.32)

            self.play(FadeIn(VGroup(lbl, track), run_time=0.45))
            self.play(
                fill.animate.stretch_to_fit_width(target_w, about_edge=LEFT),
                FadeIn(val_txt, run_time=0.5),
                run_time=1.15,
                rate_func=ease_out_cubic,
            )
            self.wait(1.8)

        self.wait(5.0)
