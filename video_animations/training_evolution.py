"""Training Evolution Scene (7 Players, Organic Map, Voiceover-Ready): Gradual, slow, ultra-clean."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic, linear

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_text,
    mc_panel,
    pill_badge,
    pop_in,
    slide_in,
    stagger_in,
    mc_player_marker,
    xp_progress_bar,
    player_avatar_chip,
)
from kit.players_data import get_seven_players


class TrainingEvolution(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        map_w, map_h = 8.3, 6.2
        map_center = RIGHT * 2.25 + DOWN * 0.02

        plane = NumberPlane(
            x_range=[-4.2, 4.2, 1],
            y_range=[-3.2, 3.2, 1],
            x_length=map_w - 0.45,
            y_length=map_h - 0.45,
            background_line_style={"stroke_color": "#262830", "stroke_width": 1.2},
            axis_config={"stroke_color": "#3d404d", "stroke_width": 1.8},
        )
        map_panel = mc_panel(
            plane,
            padding_x=0.22,
            padding_y=0.22,
            inset=True,
            fill_color=PALETTE.slot_bg,
        ).move_to(map_center)

        title = mc_text("Treino", size=38, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05)
        title.to_corner(UL, buff=0.52)

        epoch_tracker = ValueTracker(0.0)
        xp_bar = xp_progress_bar(epoch_tracker, max_val=30.0, width=3.8, height=0.22, segments=15, color=PALETTE.emerald)
        xp_bar.next_to(title, DOWN, aligned_edge=LEFT, buff=0.62)

        def _make_epoch_label():
            ep = int(round(epoch_tracker.get_value()))
            col = PALETTE.emerald if ep >= 30 else PALETTE.gold
            t = mc_text(f"Epoca {ep:02d} / 30", size=16, color=col, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            t.next_to(xp_bar, UP, aligned_edge=LEFT, buff=0.12)
            return t

        epoch_label = always_redraw(_make_epoch_label)

        players_spec = get_seven_players()

        def _interp(p0, p1, alpha):
            return (p0[0] + (p1[0] - p0[0]) * alpha, p0[1] + (p1[1] - p0[1]) * alpha)

        chips = VGroup(
            *[player_avatar_chip(p["name"], color=p["color"], boxed=False) for p in players_spec]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        chips.scale(0.8)
        chips.next_to(xp_bar, DOWN, aligned_edge=LEFT, buff=0.38)

        # STAGE 0: INTRO + RANDOM SCATTERED MATCHES (Epoch 0)
        self.play(
            slide_in(title, direction=DOWN, run_time=0.9),
            FadeIn(xp_bar, run_time=0.9),
            FadeIn(map_panel, run_time=1.0),
        )
        self.add(epoch_label)
        self.play(stagger_in(chips, direction=RIGHT, lag_ratio=0.1, run_time=1.0))

        marker_groups = [
            VGroup(*[mc_player_marker(color=p["color"], size=0.17).move_to(plane.c2p(x, y)) for x, y in p["s0"]])
            for p in players_spec
        ]

        self.play(*[FadeIn(g, scale=0.4, lag_ratio=0.06) for g in marker_groups], run_time=1.8)
        self.wait(3.2)

        def _move_to_alpha(alpha: float):
            anims = []
            for p, g in zip(players_spec, marker_groups):
                for m, pt0, pt1 in zip(g, p["s0"], p["pts"]):
                    nx, ny = _interp(pt0, pt1, alpha)
                    anims.append(m.animate.move_to(plane.c2p(nx, ny)))
            return anims

        # STAGE 1: PULL SAME PLAYER TOGETHER (Epochs 0 -> 14, smooth continuous motion)
        p_a0 = marker_groups[0][0].get_center()
        p_a3 = marker_groups[0][3].get_center()
        mid_a = (p_a0 + p_a3) / 2

        pull_line = DashedLine(p_a0, p_a3, color=PALETTE.diamond, stroke_width=2.5)
        arr_a1 = Arrow(p_a0, mid_a + (p_a0 - mid_a) * 0.22, color=PALETTE.diamond, buff=0.2, stroke_width=3.2)
        arr_a2 = Arrow(p_a3, mid_a + (p_a3 - mid_a) * 0.22, color=PALETTE.diamond, buff=0.2, stroke_width=3.2)
        pull_lbl = pill_badge("PUXA", color=PALETTE.diamond, font_size=14)
        pull_lbl.move_to(mid_a + UP * 0.42)

        self.play(Create(pull_line), GrowArrow(arr_a1), GrowArrow(arr_a2), pop_in(pull_lbl), run_time=1.0)
        self.wait(1.6)

        self.play(
            FadeOut(VGroup(pull_line, arr_a1, arr_a2, pull_lbl), run_time=0.6),
            *_move_to_alpha(0.62),
            epoch_tracker.animate.set_value(14),
            run_time=6.5,
            rate_func=linear,
        )

        # STAGE 2: QUICK PAUSE TO SHOW EMPURRA BETWEEN TWO NEIGHBORING CLUSTERS (Epoch 14)
        p1_ref = plane.c2p(*_interp(players_spec[0]["s0"][1], players_spec[0]["pts"][1], 0.62))
        p7_ref = plane.c2p(*_interp(players_spec[6]["s0"][0], players_spec[6]["pts"][0], 0.62))
        mid_17 = (p1_ref + p7_ref) / 2
        dir_17 = normalize(p7_ref - p1_ref)

        push_line = DashedLine(p1_ref, p7_ref, color=PALETTE.redstone, stroke_width=2.5)
        arr_push_l = Arrow(p1_ref, p1_ref - dir_17 * 0.85, color=PALETTE.redstone, buff=0.16, stroke_width=3.2)
        arr_push_r = Arrow(p7_ref, p7_ref + dir_17 * 0.85, color=PALETTE.redstone, buff=0.16, stroke_width=3.2)
        push_lbl = pill_badge("EMPURRA", color=PALETTE.redstone, font_size=14)
        push_lbl.move_to(mid_17 + DOWN * 0.48)

        self.play(Create(push_line), GrowArrow(arr_push_l), GrowArrow(arr_push_r), pop_in(push_lbl), run_time=0.85)
        self.wait(1.2)

        # STAGE 3: SMOOTH FINAL CONVERGENCE (Epochs 14 -> 30)
        self.play(
            FadeOut(VGroup(push_line, arr_push_l, arr_push_r, push_lbl), run_time=0.5),
            *_move_to_alpha(1.0),
            epoch_tracker.animate.set_value(30),
            run_time=7.0,
            rate_func=ease_out_cubic,
        )

        territories = VGroup()
        for p in players_spec:
            c_pt = plane.c2p(*p["center"])
            frame = DashedVMobject(Square(side_length=1.12, color=p["color"], stroke_width=1.8), num_dashes=18).move_to(c_pt)
            fill = Square(side_length=1.12, fill_color=p["color"], fill_opacity=0.06, stroke_width=0).move_to(c_pt)
            lbl = mc_text(p["name"], size=12, color=p["color"], font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
            lbl.next_to(frame, p["lbl_dir"], buff=0.09)
            territories.add(VGroup(fill, frame, lbl))

        self.play(FadeIn(territories, lag_ratio=0.14, run_time=1.4))
        self.wait(5.0)
