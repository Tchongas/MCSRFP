"""Scene 02 (Voiceover-Ready): Aligned Replays + Bigger Hotbar -> Animated Numeros Matrix -> 6 Players x 5 Weights."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic, linear, smooth
import numpy as np

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_text,
    mc_panel,
    slide_in,
    hotbar_widget,
    mc_player_marker,
)


def _make_smooth_telemetry(n_pts: int = 180):
    t = np.linspace(0.0, 9.0, n_pts)
    cam_deg = (
        14.0 * np.sin(0.85 * t + 0.4)
        + 8.5 * np.cos(1.7 * t - 0.3)
        + 4.5 * np.sin(0.35 * t + 1.1)
    )
    cam_norm = np.clip(cam_deg / 28.0, -0.95, 0.95)
    spd_val = 0.56 + 0.18 * np.sin(0.95 * t + 0.2) + 0.11 * np.cos(1.85 * t + 0.9)
    spd_norm = np.clip(spd_val, 0.22, 0.92)

    slot_schedule = [0, 0, 1, 1, 4, 4, 2, 2, 0, 5, 5, 1, 3, 3, 0]
    held = np.array([slot_schedule[min(len(slot_schedule) - 1, int(i * len(slot_schedule) / n_pts))] for i in range(n_pts)])
    return t, cam_deg, cam_norm, spd_val, spd_norm, held


def _player_block(name: str, color: str, vals_str: str) -> VGroup:
    head = mc_player_marker(color=color, size=0.21)
    lbl = mc_text(name, size=15, color=PALETTE.text, font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
    top = VGroup(head, lbl).arrange(RIGHT, buff=0.14)
    nums = mc_text(vals_str, size=13, color=color, font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
    return VGroup(top, nums).arrange(DOWN, aligned_edge=LEFT, buff=0.07)


class ExtractReplays(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True, grid_opacity=0.07)

        t_arr, cam_deg, cam_norm, spd_val, spd_norm, held = _make_smooth_telemetry(n_pts=180)
        t_max = float(t_arr[-1])
        n_pts = len(t_arr)

        # ==================================================================
        # STEP 1: SMOOTH GRAPHS + BIGGER ALIGNED HOTBAR + LIVE NUMBERS
        # ==================================================================
        title = mc_text("Replays", size=38, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05)
        title.to_corner(UL, buff=0.52)

        self.play(slide_in(title, direction=DOWN, run_time=0.8))
        self.wait(0.8)

        ax_w, ax_h = 7.1, 1.35
        ax_cam = Axes(
            x_range=[0, t_max, 1],
            y_range=[-1.1, 1.1, 1],
            x_length=ax_w,
            y_length=ax_h,
            axis_config={"color": "#383a42", "stroke_width": 1.6, "include_ticks": False},
            tips=False,
        ).move_to(LEFT * 0.35 + UP * 1.1)

        ax_spd = Axes(
            x_range=[0, t_max, 1],
            y_range=[0.0, 1.1, 0.5],
            x_length=ax_w,
            y_length=ax_h,
            axis_config={"color": "#383a42", "stroke_width": 1.6, "include_ticks": False},
            tips=False,
        ).move_to(LEFT * 0.35 + DOWN * 0.72)

        # Bigger Hotbar matching the exact width & x-center of the axes above!
        hb_slot_size = 0.68
        hb, static_selector, slots = hotbar_widget(
            active_slot=int(held[0]),
            labels=None,
            slot_size=hb_slot_size,
            accent=PALETTE.gold,
        )
        hb.scale_to_fit_width(ax_w)
        hb.move_to([ax_cam.get_x(), -2.55, 0])
        static_selector.set_stroke(opacity=0)

        # All 3 left labels cleanly right-aligned to the exact same x column!
        label_right_x = ax_cam.get_left()[0] - 0.32
        lbl_cam = mc_text("Camera", size=16, color=PALETTE.diamond, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
        lbl_cam.move_to([label_right_x - lbl_cam.width / 2, ax_cam.get_y(), 0])

        lbl_spd = mc_text("Velocidade", size=16, color=PALETTE.emerald, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
        lbl_spd.move_to([label_right_x - lbl_spd.width / 2, ax_spd.get_y(), 0])

        lbl_hb = mc_text("Hotbar", size=16, color=PALETTE.gold, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
        lbl_hb.move_to([label_right_x - lbl_hb.width / 2, hb.get_y(), 0])

        cam_pts = [ax_cam.c2p(float(t), float(y)) for t, y in zip(t_arr, cam_norm)]
        cam_curve = VMobject(color=PALETTE.diamond, stroke_width=3.0).set_points_smoothly(cam_pts)

        spd_pts = [ax_spd.c2p(float(t), float(y)) for t, y in zip(t_arr, spd_norm)]
        spd_curve = VMobject(color=PALETTE.emerald, stroke_width=3.0).set_points_smoothly(spd_pts)

        tick_tracker = ValueTracker(0.0)
        sel_w = slots[0].width + 0.08
        sel_h = slots[0].height + 0.08

        def _live_selector():
            idx = max(0, min(n_pts - 1, int(tick_tracker.get_value())))
            s = int(held[idx])
            return Rectangle(
                width=sel_w,
                height=sel_h,
                fill_opacity=0,
                stroke_color=PALETTE.gold,
                stroke_width=3.6,
            ).move_to(slots[s].get_center())

        def _live_cam_num():
            idx = max(0, min(n_pts - 1, int(tick_tracker.get_value())))
            val = float(cam_deg[idx])
            t = mc_text(f"{val:+5.1f}", size=20, color=PALETTE.diamond, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            t.move_to([4.65, ax_cam.get_y(), 0])
            return t

        def _live_spd_num():
            idx = max(0, min(n_pts - 1, int(tick_tracker.get_value())))
            val = float(spd_val[idx])
            t = mc_text(f"{val:5.2f}", size=20, color=PALETTE.emerald, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            t.move_to([4.65, ax_spd.get_y(), 0])
            return t

        def _live_slot_num():
            idx = max(0, min(n_pts - 1, int(tick_tracker.get_value())))
            s = int(held[idx]) + 1
            t = mc_text(f"Slot {s}", size=18, color=PALETTE.gold, font=FONTS["pixel"], shadow=True, shadow_offset=0.025)
            t.move_to([4.65, hb.get_y(), 0])
            return t

        live_selector = always_redraw(_live_selector)
        live_cam_num = always_redraw(_live_cam_num)
        live_spd_num = always_redraw(_live_spd_num)
        live_slot_num = always_redraw(_live_slot_num)

        self.play(
            FadeIn(VGroup(ax_cam, lbl_cam, ax_spd, lbl_spd), run_time=0.9),
            slide_in(VGroup(hb, lbl_hb), direction=UP, run_time=0.9),
        )
        self.add(live_selector, live_cam_num, live_spd_num, live_slot_num)
        self.wait(0.8)

        scanline = DashedLine(
            start=ax_cam.c2p(0, 1.1),
            end=ax_spd.c2p(0, 0.0),
            color=PALETTE.text,
            stroke_width=1.8,
            dash_length=0.1,
        )
        self.add(scanline)

        self.play(
            Create(cam_curve),
            Create(spd_curve),
            scanline.animate.shift(RIGHT * ax_w),
            tick_tracker.animate.set_value(n_pts - 1),
            run_time=9.5,
            rate_func=linear,
        )
        self.play(FadeOut(scanline, run_time=0.4))
        self.wait(1.4)

        self.remove(live_selector, live_cam_num, live_spd_num, live_slot_num)
        f_sel = _live_selector()
        f_cam = _live_cam_num()
        f_spd = _live_spd_num()
        f_slt = _live_slot_num()
        self.add(f_sel, f_cam, f_spd, f_slt)

        graphs_off = VGroup(
            ax_cam, lbl_cam, cam_curve,
            ax_spd, lbl_spd, spd_curve,
            hb, lbl_hb, f_sel,
        )
        live_nums = VGroup(f_cam, f_spd, f_slt)

        # ==================================================================
        # STEP 2: ANIMATED TIMELINE NUMBERS MATRIX (t1..t6 + column sweep!)
        # ==================================================================
        col_headers = ["t1", "t2", "t3", "t4", "t5", "t6"]
        cam_vals = ["+10.2", "+19.4", "+14.8", "-15.1", "-11.6", "+16.3"]
        spd_vals = [" 0.58", " 0.72", " 0.64", " 0.45", " 0.69", " 0.81"]
        slt_vals = ["  1  ", "  2  ", "  5  ", "  3  ", "  6  ", "  2  "]

        col_x = [-2.5, -0.9, 0.7, 2.3, 3.9, 5.5]
        y_hdr, y_cam, y_spd, y_slt = 1.35, 0.45, -0.55, -1.55

        row_lbls = VGroup(
            mc_text("Camera", size=18, color=PALETTE.diamond, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([-4.65, y_cam, 0]),
            mc_text("Vel.", size=18, color=PALETTE.emerald, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([-4.65, y_spd, 0]),
            mc_text("Hotbar", size=18, color=PALETTE.gold, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([-4.65, y_slt, 0]),
        )

        # Subtle horizontal divider under t1..t6 headers
        hdr_line = Line([-5.6, 0.95, 0], [6.2, 0.95, 0], color=PALETTE.border, stroke_width=1.6)

        columns = VGroup()
        for cx, h, cv, sv, hv in zip(col_x, col_headers, cam_vals, spd_vals, slt_vals):
            col_g = VGroup(
                mc_text(h, size=14, color=PALETTE.muted, font=FONTS["pixel"], shadow=True, shadow_offset=0.02).move_to([cx, y_hdr, 0]),
                mc_text(cv, size=19, color=PALETTE.diamond, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([cx, y_cam, 0]),
                mc_text(sv, size=19, color=PALETTE.emerald, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([cx, y_spd, 0]),
                mc_text(hv, size=19, color=PALETTE.gold, font=FONTS["pixel"], shadow=True, shadow_offset=0.025).move_to([cx, y_slt, 0]),
            )
            columns.add(col_g)

        title_num = mc_text("Numeros", size=38, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05)
        title_num.to_corner(UL, buff=0.52)

        # Slide graphs off-left, bring in row labels + header line
        self.play(
            graphs_off.animate.shift(LEFT * 15.0),
            FadeOut(live_nums, shift=LEFT * 3.0),
            FadeIn(VGroup(row_lbls, hdr_line), shift=LEFT * 2.5),
            Transform(title, title_num),
            run_time=1.5,
            rate_func=ease_out_cubic,
        )
        self.remove(graphs_off)

        # Stagger-reveal each time column t1 -> t6 (feels alive, like sampling ticks!)
        self.play(
            LaggedStart(*[FadeIn(c, shift=DOWN * 0.25) for c in columns], lag_ratio=0.22),
            run_time=2.0,
        )
        self.wait(2.4)

        full_matrix_group = VGroup(row_lbls, hdr_line, columns)

        # ==================================================================
        # STEP 3: 1 PLAYER -> +5 PLAYERS -> 5 BIG WEIGHTS (1.00) -> ORGANIC CLUSTERS
        # ==================================================================
        players_spec = [
            {
                "name": "Player 1",
                "color": PALETTE.gold,
                "vals": "-14.2  0.71  2",
                "s0": [(0.2, 0.5), (-0.5, -0.2), (0.8, -0.4), (-0.3, 0.8), (0.5, 0.1)],
                "s1": [(2.35, 1.85), (2.05, 1.62), (2.48, 1.48), (1.92, 1.95), (2.22, 1.72)],
            },
            {
                "name": "Player 2",
                "color": PALETTE.emerald,
                "vals": "+18.5  0.44  5",
                "s0": [(-0.6, -0.5), (0.6, 0.3), (-0.1, -0.8), (0.9, 0.7), (-0.8, 0.2)],
                "s1": [(-2.45, -1.65), (-2.12, -1.88), (-2.58, -1.95), (-2.05, -1.48), (-2.32, -1.75)],
            },
            {
                "name": "Player 3",
                "color": PALETTE.diamond,
                "vals": "+14.8  0.64  5",
                "s0": [(-0.3, 0.6), (0.4, -0.3), (-0.7, 0.1), (0.2, 0.9), (-0.2, -0.4)],
                "s1": [(-1.95, 1.75), (-1.62, 1.52), (-2.15, 1.42), (-1.75, 1.92), (-1.88, 1.60)],
            },
            {
                "name": "Player 4",
                "color": PALETTE.amethyst,
                "vals": "-19.1  0.63  3",
                "s0": [(0.5, -0.6), (-0.2, 0.3), (0.7, 0.6), (-0.6, -0.7), (0.1, 0.2)],
                "s1": [(1.55, -1.95), (1.28, -1.72), (1.72, -1.62), (1.42, -2.12), (1.58, -1.80)],
            },
            {
                "name": "Player 5",
                "color": PALETTE.copper,
                "vals": "+12.8  0.39  4",
                "s0": [(-0.7, 0.2), (0.2, -0.7), (-0.4, 0.7), (0.6, -0.1), (-0.5, -0.3)],
                "s1": [(-2.65, 0.22), (-2.38, -0.05), (-2.72, -0.18), (-2.32, 0.32), (-2.52, 0.08)],
            },
            {
                "name": "Player 6",
                "color": PALETTE.blue,
                "vals": " -8.4  0.82  1",
                "s0": [(0.4, 0.7), (-0.3, -0.6), (0.8, 0.1), (-0.8, 0.5), (0.0, -0.2)],
                "s1": [(0.45, 0.65), (0.18, 0.42), (0.62, 0.35), (0.25, 0.78), (0.42, 0.52)],
            },
        ]

        all_blocks = VGroup(*[_player_block(p["name"], p["color"], p["vals"]) for p in players_spec])
        all_blocks.arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        all_blocks.move_to(LEFT * 5.45 + DOWN * 0.35)

        orig_block = all_blocks[2]
        extra_blocks = VGroup(all_blocks[0], all_blocks[1], all_blocks[3], all_blocks[4], all_blocks[5])

        w_center = LEFT * 2.15 + DOWN * 0.15
        w_tracker = ValueTracker(0.0)
        w_start = [1.00, 1.00, 1.00, 1.00, 1.00]
        w_end = [0.76, -0.48, 0.35, -0.82, 0.54]

        def _live_weights():
            a = w_tracker.get_value()
            ws = [s + (e - s) * a for s, e in zip(w_start, w_end)]
            col = PALETTE.text if a < 0.05 else (PALETTE.gold if a < 0.9 else PALETTE.emerald)
            hdr_col = PALETTE.gold if a < 0.9 else PALETTE.emerald
            g = VGroup(
                mc_text("PESOS", size=26, color=hdr_col, font=FONTS["display"], shadow=True, shadow_offset=0.035),
                *[
                    mc_text(f"{w:+5.2f}", size=30, color=col, font=FONTS["pixel"], shadow=True, shadow_offset=0.035)
                    for w in ws
                ],
            ).arrange(DOWN, buff=0.28)
            g.move_to(w_center)
            return g

        live_weights = always_redraw(_live_weights)

        plane = NumberPlane(
            x_range=[-3.5, 3.5, 1],
            y_range=[-3.0, 3.0, 1],
            x_length=6.4,
            y_length=5.65,
            background_line_style={"stroke_color": "#262830", "stroke_width": 1.1},
            axis_config={"stroke_color": "#3d404d", "stroke_width": 1.6},
        )
        map_panel = mc_panel(plane, padding_x=0.22, padding_y=0.22, inset=True, fill_color=PALETTE.slot_bg)
        map_panel.move_to(RIGHT * 3.15 + DOWN * 0.04)

        title_mod = mc_text("Pesos", size=38, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05)
        title_mod.to_corner(UL, buff=0.52)

        w_line_orig = Line(orig_block.get_right() + RIGHT * 0.14, w_center + LEFT * 1.05, color=PALETTE.diamond, stroke_width=2.2)
        eq_arrow = Arrow(w_center + RIGHT * 1.05, map_panel.get_left() + LEFT * 0.1, color=PALETTE.muted, stroke_width=3.0)

        self.play(
            full_matrix_group.animate.shift(LEFT * 14.0),
            FadeIn(orig_block, shift=LEFT * 1.5),
            FadeIn(map_panel, shift=LEFT * 1.5),
            Transform(title, title_mod),
            run_time=1.6,
            rate_func=ease_out_cubic,
        )
        self.remove(full_matrix_group)

        self.play(
            FadeIn(live_weights, shift=UP * 0.25),
            Create(w_line_orig),
            GrowArrow(eq_arrow),
            run_time=1.1,
        )

        dot_groups = [
            VGroup(*[mc_player_marker(color=p["color"], size=0.20).move_to(plane.c2p(x, y)) for x, y in p["s0"]])
            for p in players_spec
        ]
        self.play(FadeIn(dot_groups[2], scale=0.4, lag_ratio=0.12, run_time=1.0))
        self.wait(1.6)

        extra_lines = VGroup(*[
            Line(all_blocks[i].get_right() + RIGHT * 0.14, w_center + LEFT * 1.05, color=players_spec[i]["color"], stroke_width=1.6, stroke_opacity=0.68)
            for i in (0, 1, 3, 4, 5)
        ])
        extra_dots = [dot_groups[i] for i in (0, 1, 3, 4, 5)]

        self.play(
            FadeIn(extra_blocks, lag_ratio=0.12, run_time=1.4),
            Create(extra_lines, lag_ratio=0.1, run_time=1.4),
        )
        self.play(*[FadeIn(g, scale=0.4, lag_ratio=0.06) for g in extra_dots], run_time=1.3)
        self.wait(2.2)

        move_anims = [
            m.animate.move_to(plane.c2p(tx, ty))
            for p, g in zip(players_spec, dot_groups)
            for m, (tx, ty) in zip(g, p["s1"])
        ]

        self.play(
            w_tracker.animate.set_value(1.0),
            *move_anims,
            run_time=7.5,
            rate_func=smooth,
        )
        self.wait(4.5)
