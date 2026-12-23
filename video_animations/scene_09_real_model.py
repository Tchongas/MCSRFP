"""Scene 09 (Voiceover-Ready): Real Model Specs — clean open 3x2 grid, zero clutter."""

from manim import *

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    slide_in,
)


class RealModelSpecs(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        title = Text("Modelo Real", font=FONTS["display"], font_size=40, color=PALETTE.text)
        title.to_corner(UL, buff=0.55)

        self.play(slide_in(title, direction=DOWN, run_time=0.85))
        self.wait(1.4)

        specs = [
            ("33.493", "Partidas reais", PALETTE.diamond),
            ("625", "Jogadores", PALETTE.gold),
            ("230 mil", "Parametros", PALETTE.amethyst),
            ("64D", "Mapa de estilos", PALETTE.copper),
            ("99.95%", "Acerto (Rank-1)", PALETTE.emerald),
            ("0.64%", "Taxa de erro (EER)", PALETTE.emerald),
        ]

        # Open 3 columns x 2 rows layout — no clunky boxes, just crisp mineral accent bars + big numbers
        col_xs = [-4.1, 0.0, 4.1]
        row_ys = [0.95, -1.45]

        for idx, (val, label, col) in enumerate(specs):
            cx = col_xs[idx % 3]
            ry = row_ys[idx // 3]

            bar = Rectangle(width=0.95, height=0.07, fill_color=col, fill_opacity=1.0, stroke_width=0)
            val_txt = Text(val, font=FONTS["display"], font_size=46, color=col)
            lbl_txt = Text(label, font=FONTS["pixel"], font_size=15, color=PALETTE.muted)

            item = VGroup(bar, val_txt, lbl_txt).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
            item.move_to([cx, ry, 0])

            self.play(slide_in(item, direction=UP, distance=0.28, run_time=0.7))
            self.wait(1.4)

        self.wait(5.0)
