"""Scene 06 (Voiceover-Ready): Exact Scene-2 Pesos layout — Account Sharing -> PESOS -> 2nd Identity."""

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


class AccountSharing(Scene):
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

        title = Text("Conta Compartilhada", font=FONTS["display"], font_size=30, color=PALETTE.text)
        title.to_corner(UL, buff=0.48)

        players = _base_players()
        w_center = LEFT * 1.95 + DOWN * 0.15

        rows = VGroup(*[make_clean_player_row(p["name"], p["color"]) for p in players])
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
        self.wait(2.0)

        p2_start = rows[1].get_right() + RIGHT * 0.14

        normal_b_pts = [(2.32, 1.68), (2.26, 1.54)]
        for x, y in normal_b_pts:
            m = mc_player_marker(color=PALETTE.gold, size=0.18)
            play_match_through_weights(self, m, p2_start, w_center, weights_nums, plane.c2p(x, y))

        self.wait(1.4)

        shared_pts = [
            (-0.14, -1.90),
            (0.16, -2.04),
            (-0.04, -1.78),
            (0.20, -1.86),
            (-0.18, -2.06),
        ]
        shared_center = (0.0, -1.94)

        for x, y in shared_pts:
            m = mc_player_marker(color=PALETTE.gold, size=0.18)
            outline = Square(side_length=0.25, color=PALETTE.redstone, stroke_width=2.0)
            pair = VGroup(m, outline)
            play_match_through_weights(self, pair, p2_start, w_center, weights_nums, plane.c2p(x, y))

        self.wait(0.8)

        c_b = plane.c2p(*players[1]["center"])
        c_sh = plane.c2p(*shared_center)

        sh_frame = DashedVMobject(Square(side_length=1.04, color=PALETTE.redstone, stroke_width=2.0), num_dashes=16).move_to(c_sh)
        sh_fill = Square(side_length=1.04, fill_color=PALETTE.redstone, fill_opacity=0.07, stroke_width=0).move_to(c_sh)
        sh_lbl = pill_badge("2a IDENTIDADE", color=PALETTE.redstone, font_size=11)
        sh_lbl.next_to(sh_frame, DOWN, buff=0.1)

        link = DashedLine(c_b + DOWN * 0.58 + LEFT * 0.3, c_sh + UP * 0.55 + RIGHT * 0.3, color=PALETTE.gold, stroke_width=2.0)

        self.play(Create(link), FadeIn(VGroup(sh_fill, sh_frame)), pop_in(sh_lbl), run_time=1.0)
        self.wait(4.5)
