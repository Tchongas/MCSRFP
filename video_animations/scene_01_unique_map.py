"""Scene 01 (Voiceover-Ready, 7 Players, Organic Map): Unique styles + Conta Nova from (0,0)."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic

from kit import (
    PALETTE,
    FONTS,
    apply_theme,
    mc_text,
    mc_panel,
    pill_badge,
    pop_in,
    slide_in,
    mc_player_marker,
    player_avatar_chip,
)
from kit.players_data import get_seven_players


class UniqueBehaviorMap(Scene):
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

        title = mc_text("Estilos", size=38, color=PALETTE.text, font=FONTS["display"], shadow=True, shadow_offset=0.05)
        title.to_corner(UL, buff=0.52)

        players = get_seven_players()
        chips = VGroup(
            *[player_avatar_chip(p["name"], color=p["color"], boxed=False) for p in players]
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        chips.scale(0.82)
        chips.next_to(title, DOWN, aligned_edge=LEFT, buff=0.42)

        self.play(slide_in(title, direction=DOWN, run_time=0.9), FadeIn(map_panel, run_time=1.0))
        self.wait(2.2)

        territories = VGroup()
        # First 3 players: reveal normally one by one
        for chip, p in zip(chips[:3], players[:3]):
            markers = VGroup(*[mc_player_marker(color=p["color"], size=0.17).move_to(plane.c2p(x, y)) for x, y in p["pts"]])
            c_pt = plane.c2p(*p["center"])
            frame = DashedVMobject(Square(side_length=1.12, color=p["color"], stroke_width=1.8), num_dashes=18).move_to(c_pt)
            fill = Square(side_length=1.12, fill_color=p["color"], fill_opacity=0.06, stroke_width=0).move_to(c_pt)
            lbl = mc_text(p["name"], size=12, color=p["color"], font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
            lbl.next_to(frame, p["lbl_dir"], buff=0.09)
            terr = VGroup(fill, frame, lbl)
            territories.add(terr)

            self.play(slide_in(chip, direction=RIGHT, run_time=0.5))
            self.play(FadeIn(markers, scale=0.4, lag_ratio=0.12, run_time=1.1))
            self.play(FadeIn(terr, run_time=0.5))
            self.wait(1.0)

        # Remaining 4 players (Players 4-7): pop in quickly at the same time!
        rest_chips = VGroup(*chips[3:])
        rest_markers = VGroup()
        rest_terrs = VGroup()
        for p in players[3:]:
            m = VGroup(*[mc_player_marker(color=p["color"], size=0.17).move_to(plane.c2p(x, y)) for x, y in p["pts"]])
            c_pt = plane.c2p(*p["center"])
            frame = DashedVMobject(Square(side_length=1.12, color=p["color"], stroke_width=1.8), num_dashes=18).move_to(c_pt)
            fill = Square(side_length=1.12, fill_color=p["color"], fill_opacity=0.06, stroke_width=0).move_to(c_pt)
            lbl = mc_text(p["name"], size=12, color=p["color"], font=FONTS["pixel"], shadow=True, shadow_offset=0.02)
            lbl.next_to(frame, p["lbl_dir"], buff=0.09)
            rest_markers.add(m)
            rest_terrs.add(VGroup(fill, frame, lbl))

        self.play(
            LaggedStart(*[slide_in(c, direction=RIGHT, run_time=0.35) for c in rest_chips], lag_ratio=0.08),
            FadeIn(rest_markers, scale=0.4, lag_ratio=0.04),
            FadeIn(rest_terrs, lag_ratio=0.08),
            run_time=0.85,
        )

        self.wait(5.0)
