"""Scene 04 (Voiceover-Ready): Exact Scene-2 Pesos layout — aligned players, converging lines, crisp text."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_text,
    mc_panel,
    slide_in,
    mc_player_marker,
)
from kit.players_data import get_seven_players


def _base_players():
    """Shared organic 7-player layout (imported by Scenes 04, 05, 06)."""
    return get_seven_players()


def make_clean_player_row(name: str, color: str, tag: str = None, tag_color: str = None) -> VGroup:
    """Crisp, zero-double-text player row matching Scene 2's clean style."""
    head = mc_player_marker(color=color, size=0.20)
    lbl = Text(name, font=FONTS["pixel"], font_size=15, color=PALETTE.text)
    items = [head, lbl]
    if tag:
        items.append(Text(tag, font=FONTS["pixel"], font_size=11, color=tag_color or PALETTE.redstone))
    return VGroup(*items).arrange(RIGHT, buff=0.14)


def make_trained_weights_column(center):
    """Crisp, open, borderless PESOS column matching Scene 2 (zero double-text shadow)."""
    vals = ["+0.76", "-0.48", "+0.35", "-0.82", "+0.54"]
    hdr = Text("PESOS", font=FONTS["display"], font_size=24, color=PALETTE.emerald)
    nums = VGroup(*[
        Text(v, font=FONTS["pixel"], font_size=26, color=PALETTE.emerald)
        for v in vals
    ]).arrange(DOWN, buff=0.26)
    g = VGroup(hdr, nums).arrange(DOWN, buff=0.28).move_to(center)
    return g, nums


def make_converging_lines(rows: VGroup, players_colors, w_center):
    """Subtle colored lines from every player row converging into PESOS (just like Scene 2)."""
    return VGroup(*[
        Line(
            row.get_right() + RIGHT * 0.14,
            w_center + LEFT * 1.05,
            color=col,
            stroke_width=1.6,
            stroke_opacity=0.68,
        )
        for row, col in zip(rows, players_colors)
    ])


def play_match_through_weights(scene: Scene, marker: Mobject, start_pt, weights_center, weights_nums, target_pt):
    """Animate a match square: Player -> Open PESOS (exact 1.00 return bounce!) -> 2D Map."""
    marker.move_to(start_pt)
    scene.play(FadeIn(marker, scale=0.45, run_time=0.25))
    scene.play(marker.animate.move_to(weights_center), run_time=0.55, rate_func=ease_out_cubic)
    scene.play(
        Indicate(weights_nums, color=PALETTE.gold, scale_factor=1.08, run_time=0.38, rate_func=there_and_back),
        marker.animate(run_time=0.85, rate_func=ease_out_cubic).move_to(target_pt),
    )
    scene.wait(0.35)


def build_existing_map_group(plane: NumberPlane, players):
    """Build crisp existing 7-player territories on the 2D map (no double-text shadows)."""
    existing_group = VGroup()
    for p in players:
        markers = VGroup(*[mc_player_marker(color=p["color"], size=0.16).move_to(plane.c2p(x, y)) for x, y in p["pts"]])
        c_pt = plane.c2p(*p["center"])
        frame = DashedVMobject(Square(side_length=1.04, color=p["color"], stroke_width=1.6), num_dashes=16).move_to(c_pt)
        fill = Square(side_length=1.04, fill_color=p["color"], fill_opacity=0.06, stroke_width=0).move_to(c_pt)
        lbl = Text(p["name"], font=FONTS["pixel"], font_size=11, color=p["color"])
        lbl.next_to(frame, p["lbl_dir"], buff=0.08)
        existing_group.add(VGroup(fill, frame, markers, lbl))
    return existing_group


class NewPlayerAccount(Scene):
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

        title = Text("Conta Nova", font=FONTS["display"], font_size=36, color=PALETTE.text)
        title.to_corner(UL, buff=0.48)

        players = _base_players()
        # Vertically aligned with PESOS center (y = -0.15)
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
        self.wait(2.2)

        new_color = "#f472b6"
        new_pts = [
            (-0.16, -1.92),
            (0.16, -2.06),
            (-0.04, -1.78),
            (0.20, -1.86),
            (-0.18, -2.08),
            (0.04, -1.95),
        ]
        new_center = (0.0, -1.94)

        new_row = make_clean_player_row("Novo Jogador", new_color)
        new_row.next_to(rows, DOWN, aligned_edge=LEFT, buff=0.28)
        new_line = Line(new_row.get_right() + RIGHT * 0.14, w_center + LEFT * 1.05, color=new_color, stroke_width=2.0)

        self.play(slide_in(new_row, direction=RIGHT, run_time=0.7), Create(new_line, run_time=0.6))
        self.wait(0.8)

        start_pt = new_row.get_right() + RIGHT * 0.14
        for x, y in new_pts:
            m = mc_player_marker(color=new_color, size=0.18)
            play_match_through_weights(self, m, start_pt, w_center, weights_nums, plane.c2p(x, y))

        self.wait(0.8)

        c_new = plane.c2p(*new_center)
        new_frame = DashedVMobject(Square(side_length=1.04, color=new_color, stroke_width=2.0), num_dashes=16).move_to(c_new)
        new_fill = Square(side_length=1.04, fill_color=new_color, fill_opacity=0.08, stroke_width=0).move_to(c_new)
        new_lbl = Text("Novo Jogador", font=FONTS["pixel"], font_size=11, color=new_color)
        new_lbl.next_to(new_frame, DOWN, buff=0.08)

        self.play(FadeIn(VGroup(new_fill, new_frame, new_lbl), run_time=1.0))
        self.wait(4.5)
