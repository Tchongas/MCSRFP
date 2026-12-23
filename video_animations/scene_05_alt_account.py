"""Scene 05 (Voiceover-Ready): Exact Scene-2 Pesos layout — Alt Account -> PESOS -> Player 1 (Banido)."""

from manim import *

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_panel,
    pill_badge,
    pop_in,
    slide_in,
    mc_player_marker,
)
from scene_04_new_player import (
    _base_players,
    make_clean_player_row,
    make_trained_weights_column,
    make_converging_lines,
    play_match_through_weights,
    build_existing_map_group,
)


class AltAccount(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        map_w, map_h = 6.5, 5.8
        map_center = RIGHT * 3.25 + DOWN * 0.1

        plane = NumberPlane(
            x_range=[-4.2, 4.2, 1],
            y_range=[-3.2, 3.2, 1],
            x_length=map_w - 0.4,
            y_length=map_h - 0.4,
            background_line_style={"stroke_color": "#262830", "stroke_width": 1.2},
            axis_config={"stroke_color": "#3d404d", "stroke_width": 1.8},
        )
        map_panel = mc_panel(
            plane,
            padding_x=0.2,
            padding_y=0.2,
            inset=True,
            fill_color=PALETTE.slot_bg,
        ).move_to(map_center)

        title = Text("Conta Alt", font=FONTS["display"], font_size=36, color=PALETTE.text)
        title.to_corner(UL, buff=0.48)

        players = _base_players()
        w_center = LEFT * 1.95 + DOWN * 0.15

        rows = VGroup(*[
            make_clean_player_row(
                p["name"],
                p["color"],
                tag="BANIDO" if i == 0 else None,
                tag_color=PALETTE.redstone,
            )
            for i, p in enumerate(players)
        ])
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        rows.move_to(LEFT * 5.45 + DOWN * 0.15)

        weights_group, weights_nums = make_trained_weights_column(w_center)
        lines = make_converging_lines(rows, [p["color"] for p in players], w_center)
        w_arrow = Arrow(w_center + RIGHT * 1.05, map_panel.get_left() + LEFT * 0.1, color=PALETTE.muted, stroke_width=2.8)
        existing_group = build_existing_map_group(plane, players)

        self.play(
            slide_in(title, direction=DOWN, run_time=0.8),
            FadeIn(map_panel, run_time=0.9),
            FadeIn(rows, run_time=0.9),
            Create(lines, lag_ratio=0.06, run_time=0.9),
            FadeIn(VGroup(weights_group, w_arrow), run_time=0.9),
            FadeIn(existing_group, run_time=1.0),
        )
        self.wait(2.2)

        alt_row = make_clean_player_row("Conta Nova", PALETTE.redstone)
        alt_row.next_to(rows, DOWN, aligned_edge=LEFT, buff=0.28)
        alt_line = Line(alt_row.get_right() + RIGHT * 0.14, w_center + LEFT * 1.05, color=PALETTE.redstone, stroke_width=2.0)

        self.play(slide_in(alt_row, direction=RIGHT, run_time=0.7), Create(alt_line, run_time=0.6))
        self.wait(0.8)

        start_pt = alt_row.get_right() + RIGHT * 0.14
        alt_pts = [
            (-2.62, 1.88),
            (-2.78, 1.74),
            (-2.54, 1.94),
            (-2.70, 1.80),
            (-2.58, 1.70),
        ]
        for x, y in alt_pts:
            m = mc_player_marker(color=PALETTE.redstone, size=0.18)
            play_match_through_weights(self, m, start_pt, w_center, weights_nums, plane.c2p(x, y))

        self.wait(0.8)

        c_a = plane.c2p(*players[0]["center"])
        alert_frame = Square(side_length=1.18, color=PALETTE.redstone, stroke_width=2.8).move_to(c_a)
        match_tag = pill_badge("MESMA PESSOA", color=PALETTE.redstone, font_size=12)
        match_tag.next_to(alert_frame, DOWN, buff=0.1)

        self.play(Create(alert_frame), pop_in(match_tag), run_time=0.9)
        self.play(Indicate(alert_frame, color=PALETTE.redstone, scale_factor=1.06), run_time=0.9)
        self.wait(4.5)
