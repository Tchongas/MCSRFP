from manim import *
import numpy as np


class SuspectTest(Scene):
    """Cena 4: Testando uma conta nova no Mapa de Estilos — Match (Alt) vs. Jogador Novo."""

    def construct(self):
        self.camera.background_color = "#0e1117"

        title = Text("Testando a conta suspeita", font_size=36, weight=BOLD, color=WHITE)
        title.to_edge(UP, buff=0.38)

        plane = NumberPlane(
            x_range=[-5, 5, 1],
            y_range=[-3, 3, 1],
            x_length=10.5,
            y_length=5.4,
            background_line_style={"stroke_color": "#1e293b", "stroke_width": 1.5},
            axis_config={"stroke_color": "#334155", "stroke_width": 2},
        ).shift(DOWN * 0.25)

        self.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(plane), run_time=0.7)

        # Known players gallery
        known = [
            {"name": "Player Banido", "color": "#f43f5e", "center": (-2.8, 1.25), "pts": [(-3.0, 1.4), (-2.5, 1.5), (-2.9, 0.95), (-2.6, 1.15)]},
            {"name": "Jogador B", "color": "#38bdf8", "center": (2.9, 1.35), "pts": [(2.7, 1.5), (3.1, 1.4), (2.8, 1.1), (3.0, 1.3)]},
            {"name": "Jogador C", "color": "#34d399", "center": (-2.4, -1.55), "pts": [(-2.6, -1.4), (-2.2, -1.7), (-2.5, -1.7), (-2.3, -1.4)]},
            {"name": "Jogador D", "color": "#f59e0b", "center": (2.6, -1.45), "pts": [(2.4, -1.3), (2.8, -1.6), (2.7, -1.3), (2.5, -1.6)]},
        ]

        gallery = VGroup()
        for k in known:
            cx, cy = k["center"]
            circ = Circle(radius=0.72, color=k["color"], stroke_width=2.5, fill_color=k["color"], fill_opacity=0.14)
            circ.move_to(plane.c2p(cx, cy))
            pts = VGroup(*[Dot(plane.c2p(x, y), color=k["color"], radius=0.08) for x, y in k["pts"]])
            lbl = Text(k["name"], font_size=19, color=k["color"], weight=BOLD)
            lbl.next_to(circ, UP if cy > 0 else DOWN, buff=0.12)
            gallery.add(VGroup(circ, pts, lbl))

        self.play(FadeIn(gallery, lag_ratio=0.1), run_time=0.9)

        # --- CASE 1: Suspect alt lands right on top of Banned Player ---
        case1_pos = plane.c2p(-2.65, 1.32)
        suspect_dot = Dot(plane.c2p(0, 0), color=WHITE, radius=0.14)
        suspect_ring = Circle(radius=0.28, color=WHITE, stroke_width=2.5).move_to(suspect_dot.get_center())
        suspect_lbl = Text("Conta Nova", font_size=20, color=WHITE, weight=BOLD).next_to(suspect_ring, RIGHT, buff=0.15)
        suspect = VGroup(suspect_dot, suspect_ring, suspect_lbl)

        self.play(FadeIn(suspect, scale=0.6), run_time=0.6)
        self.play(
            suspect_dot.animate.move_to(case1_pos),
            suspect_ring.animate.move_to(case1_pos),
            suspect_lbl.animate.next_to(case1_pos, RIGHT, buff=0.35),
            run_time=1.3,
            rate_func=smooth,
        )

        # Flash alert badge
        alert_box = RoundedRectangle(
            width=6.6,
            height=0.68,
            corner_radius=0.12,
            fill_color="#4c0519",
            fill_opacity=0.95,
            stroke_color="#f43f5e",
            stroke_width=2.5,
        ).to_edge(DOWN, buff=0.3)
        alert_txt = Text("93% parecido com Player Banido  •  Possível Alt!", font_size=22, color="#fda4af", weight=BOLD)
        alert_txt.move_to(alert_box.get_center())

        self.play(
            Indicate(gallery[0][0], color="#f43f5e", scale_factor=1.12),
            FadeIn(VGroup(alert_box, alert_txt), shift=UP * 0.2),
            run_time=0.9,
        )
        self.wait(1.8)

        # --- CASE 2: Truly new player lands in empty space ---
        self.play(FadeOut(suspect), FadeOut(VGroup(alert_box, alert_txt)), run_time=0.6)

        case2_pos = plane.c2p(0.15, 0.05)
        new_dot = Dot(plane.c2p(0, 2.2), color="#c084fc", radius=0.14)
        new_ring = Circle(radius=0.28, color="#c084fc", stroke_width=2.5).move_to(new_dot.get_center())
        new_lbl = Text("Outra Conta Nova", font_size=20, color="#e9d5ff", weight=BOLD).next_to(new_ring, RIGHT, buff=0.15)
        new_group = VGroup(new_dot, new_ring, new_lbl)

        self.play(FadeIn(new_group, scale=0.6), run_time=0.5)
        self.play(
            new_dot.animate.move_to(case2_pos),
            new_ring.animate.move_to(case2_pos),
            new_lbl.animate.next_to(case2_pos, UP, buff=0.32),
            run_time=1.2,
            rate_func=smooth,
        )

        # Draw new cluster around the new player
        new_cluster = Circle(radius=0.68, color="#c084fc", stroke_width=2.5, fill_color="#c084fc", fill_opacity=0.14)
        new_cluster.move_to(case2_pos)

        ok_box = RoundedRectangle(
            width=6.8,
            height=0.68,
            corner_radius=0.12,
            fill_color="#1e1b4b",
            fill_opacity=0.95,
            stroke_color="#c084fc",
            stroke_width=2.5,
        ).to_edge(DOWN, buff=0.3)
        ok_txt = Text("Longe de todos  •  Jogador novo adicionado ao mapa!", font_size=22, color="#e9d5ff", weight=BOLD)
        ok_txt.move_to(ok_box.get_center())

        self.play(Create(new_cluster), FadeIn(VGroup(ok_box, ok_txt), shift=UP * 0.2), run_time=0.9)
        self.wait(2.0)
