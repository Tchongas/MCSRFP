"""Training Evolution Scene (Voiceover-Ready): Minimal titles/labels only, generous pacing."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic, smooth

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_text,
    title_block,
    mc_panel,
    pill_badge,
    pop_in,
    slide_in,
    stagger_in,
    mc_player_marker,
    xp_progress_bar,
    player_avatar_chip,
)


class TrainingEvolution(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        # ------------------------------------------------------------------
        # 1. PERSISTENT 2D MAP (Right side — chiseled inset deepslate panel, NEVER removed)
        # ------------------------------------------------------------------
        map_w, map_h = 8.1, 6.2
        map_center = RIGHT * 2.35 + DOWN * 0.05

        plane = NumberPlane(
            x_range=[-4.2, 4.2, 1],
            y_range=[-3.2, 3.2, 1],
            x_length=map_w - 0.5,
            y_length=map_h - 0.8,
            background_line_style={"stroke_color": "#262830", "stroke_width": 1.2},
            axis_config={"stroke_color": "#3d404d", "stroke_width": 1.8},
        )
        map_panel = mc_panel(
            plane,
            padding_x=0.25,
            padding_y=0.4,
            inset=True,
            fill_color=PALETTE.slot_bg,
        ).move_to(map_center)

        map_title = mc_text("Mapa de Estilos", size=17, color=PALETTE.muted, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
        map_title.next_to(map_panel.get_top(), DOWN, buff=0.14).align_to(map_panel, LEFT).shift(RIGHT * 0.25)

        epoch_tracker = ValueTracker(0)

        def _make_epoch_readout():
            ep = int(round(epoch_tracker.get_value()))
            col = PALETTE.emerald if ep >= 30 else PALETTE.gold
            t = mc_text(f"Epoca {ep:02d}/30", size=16, color=col, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            t.next_to(map_panel.get_top(), DOWN, buff=0.14).align_to(map_panel, RIGHT).shift(LEFT * 0.25)
            return t

        epoch_readout = always_redraw(_make_epoch_readout)

        # ------------------------------------------------------------------
        # 2. LEFT SIDE — Ultra-clean titles & legend only (no explanation paragraphs)
        # ------------------------------------------------------------------
        header = title_block(
            "Treino",
            kicker="METRIC LEARNING",
            accent=PALETTE.gold,
            title_size=40,
        )
        header.to_corner(UL, buff=0.6)

        xp_bar = xp_progress_bar(epoch_tracker, max_val=30.0, width=3.9, height=0.24, segments=15, color=PALETTE.emerald)
        xp_bar.next_to(header, DOWN, aligned_edge=LEFT, buff=0.42)

        players_spec = [
            {
                "name": "Jogador A",
                "color": PALETTE.diamond,
                "s0": [(-2.4, 1.8), (1.1, 0.3), (-0.4, -1.6), (2.2, 1.9), (-1.5, -0.4), (0.3, 1.2)],
                "s1": [(-2.2, 1.6), (-0.7, 0.8), (-1.3, 0.2), (-0.4, 1.5), (-1.8, 0.6), (-1.0, 1.2)],
                "s2": [(-2.6, 1.5), (-1.9, 1.2), (-2.3, 0.8), (-1.7, 1.7), (-2.8, 1.0), (-2.1, 1.6)],
                "s3": [(-2.45, 1.45), (-2.15, 1.28), (-2.35, 1.05), (-2.05, 1.55), (-2.62, 1.18), (-2.25, 1.52)],
                "center": (-2.31, 1.34),
            },
            {
                "name": "Jogador B",
                "color": PALETTE.gold,
                "s0": [(2.5, -1.1), (-1.4, 1.9), (0.5, -1.9), (-2.3, -1.3), (1.7, 0.9), (-0.3, 0.1)],
                "s1": [(1.8, 0.5), (0.6, 1.2), (1.2, 0.1), (0.4, 0.4), (1.9, 1.1), (0.9, 0.7)],
                "s2": [(2.4, 1.3), (1.8, 1.6), (2.2, 0.8), (1.7, 1.1), (2.7, 1.5), (2.1, 1.2)],
                "s3": [(2.32, 1.32), (2.05, 1.48), (2.22, 1.02), (1.98, 1.18), (2.52, 1.38), (2.18, 1.24)],
                "center": (2.21, 1.27),
            },
            {
                "name": "Jogador C",
                "color": PALETTE.emerald,
                "s0": [(-0.3, 2.0), (2.7, 0.5), (-2.8, -0.6), (1.2, -0.5), (-0.9, 0.8), (1.9, -2.0)],
                "s1": [(-0.2, -0.5), (0.8, -1.0), (-0.9, -1.1), (0.5, -1.4), (-0.4, -0.9), (0.3, -1.7)],
                "s2": [(0.0, -1.3), (0.5, -1.6), (-0.6, -1.5), (0.3, -1.9), (-0.3, -1.2), (0.1, -1.8)],
                "s3": [(-0.02, -1.42), (0.28, -1.58), (-0.32, -1.55), (0.18, -1.78), (-0.18, -1.32), (0.05, -1.68)],
                "center": (0.0, -1.55),
            },
        ]

        chips = VGroup(
            *[player_avatar_chip(p["name"], color=p["color"], boxed=False) for p in players_spec]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        chips.next_to(xp_bar, DOWN, aligned_edge=LEFT, buff=0.65)

        # ------------------------------------------------------------------
        # STAGE 0: INTRO + RANDOM SCATTERED MATCHES (Epoch 0)
        # ------------------------------------------------------------------
        self.play(
            slide_in(header, direction=DOWN, run_time=0.8),
            FadeIn(xp_bar, run_time=0.8),
            FadeIn(map_panel, run_time=0.9),
            FadeIn(map_title, run_time=0.9),
        )
        self.add(epoch_readout)
        self.play(stagger_in(chips, direction=RIGHT, lag_ratio=0.18, run_time=1.0))

        marker_groups = []
        for p in players_spec:
            g = VGroup(*[mc_player_marker(color=p["color"], size=0.22).move_to(plane.c2p(x, y)) for x, y in p["s0"]])
            marker_groups.append(g)

        self.play(
            *[FadeIn(g, scale=0.4, lag_ratio=0.08) for g in marker_groups],
            run_time=1.6,
        )
        self.wait(3.2)  # Room for voiceover: "No começo, tudo misturado..."

        # ------------------------------------------------------------------
        # STAGE 1: PULL SAME PLAYER TOGETHER (Epochs 0 -> 8)
        # ------------------------------------------------------------------
        p_a0 = marker_groups[0][0].get_center()
        p_a3 = marker_groups[0][3].get_center()
        mid_a = (p_a0 + p_a3) / 2

        pull_line = DashedLine(p_a0, p_a3, color=PALETTE.diamond, stroke_width=2.6)
        arr_a1 = Arrow(p_a0, mid_a + (p_a0 - mid_a) * 0.22, color=PALETTE.diamond, buff=0.22, stroke_width=3.5)
        arr_a2 = Arrow(p_a3, mid_a + (p_a3 - mid_a) * 0.22, color=PALETTE.diamond, buff=0.22, stroke_width=3.5)
        pull_lbl = pill_badge("PUXA", color=PALETTE.diamond, font_size=14)
        pull_lbl.move_to(mid_a + UP * 0.44)

        self.play(Create(pull_line), GrowArrow(arr_a1), GrowArrow(arr_a2), pop_in(pull_lbl), run_time=1.1)
        self.wait(1.8)  # Voiceover explains pulling same-player matches

        anims_s1 = [
            m.animate.move_to(plane.c2p(tx, ty))
            for p, g in zip(players_spec, marker_groups)
            for m, (tx, ty) in zip(g, p["s1"])
        ]
        self.play(
            FadeOut(VGroup(pull_line, arr_a1, arr_a2, pull_lbl), run_time=0.5),
            *anims_s1,
            epoch_tracker.animate.set_value(8),
            run_time=4.0,
            rate_func=smooth,
        )
        self.wait(2.2)

        # ------------------------------------------------------------------
        # STAGE 2: PUSH DIFFERENT PLAYERS APART (Epochs 8 -> 18)
        # ------------------------------------------------------------------
        p_a_close = marker_groups[0][3].get_center()
        p_b_close = marker_groups[1][1].get_center()
        mid_ab = (p_a_close + p_b_close) / 2
        dir_ab = normalize(p_b_close - p_a_close)

        push_line = DashedLine(p_a_close, p_b_close, color=PALETTE.redstone, stroke_width=2.6)
        arr_push_l = Arrow(p_a_close, p_a_close - dir_ab * 1.0, color=PALETTE.redstone, buff=0.18, stroke_width=3.5)
        arr_push_r = Arrow(p_b_close, p_b_close + dir_ab * 1.0, color=PALETTE.redstone, buff=0.18, stroke_width=3.5)
        push_lbl = pill_badge("EMPURRA", color=PALETTE.redstone, font_size=14)
        push_lbl.move_to(mid_ab + UP * 0.55)

        self.play(Create(push_line), GrowArrow(arr_push_l), GrowArrow(arr_push_r), pop_in(push_lbl), run_time=1.1)
        self.wait(1.8)  # Voiceover explains pushing different players apart

        anims_s2 = [
            m.animate.move_to(plane.c2p(tx, ty))
            for p, g in zip(players_spec, marker_groups)
            for m, (tx, ty) in zip(g, p["s2"])
        ]
        self.play(
            FadeOut(VGroup(push_line, arr_push_l, arr_push_r, push_lbl), run_time=0.5),
            *anims_s2,
            epoch_tracker.animate.set_value(18),
            run_time=4.2,
            rate_func=smooth,
        )
        self.wait(2.2)

        # ------------------------------------------------------------------
        # STAGE 3: CONVERGENCE & TERRITORIES (Epochs 18 -> 30)
        # ------------------------------------------------------------------
        anims_s3 = [
            m.animate.move_to(plane.c2p(tx, ty))
            for p, g in zip(players_spec, marker_groups)
            for m, (tx, ty) in zip(g, p["s3"])
        ]
        self.play(*anims_s3, epoch_tracker.animate.set_value(30), run_time=4.0, rate_func=ease_out_cubic)

        territories = VGroup()
        for p in players_spec:
            c_pt = plane.c2p(*p["center"])
            frame = DashedVMobject(
                Square(side_length=1.48, color=p["color"], stroke_width=2.2),
                num_dashes=24,
            ).move_to(c_pt)
            fill = Square(side_length=1.48, fill_color=p["color"], fill_opacity=0.07, stroke_width=0).move_to(c_pt)
            lbl = mc_text(p["name"], size=15, color=p["color"], font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            lbl.next_to(frame, UP if p["center"][1] > 0 else DOWN, buff=0.14)
            territories.add(VGroup(fill, frame, lbl))

        self.play(FadeIn(territories, lag_ratio=0.2, run_time=1.2))
        self.wait(4.5)  # Long clean hold at the end for voiceover wrap-up
