from manim import *
import numpy as np


class PullAndPush(Scene):
    """Cena 3: Treino no plano — puxa o mesmo jogador para perto e empurra diferentes para longe."""

    def construct(self):
        self.camera.background_color = "#0e1117"

        title = Text("Como o modelo aprende a separar estilos", font_size=34, weight=BOLD, color=WHITE)
        title.to_edge(UP, buff=0.38)

        plane = NumberPlane(
            x_range=[-5, 5, 1],
            y_range=[-3, 3, 1],
            x_length=10.5,
            y_length=5.4,
            background_line_style={"stroke_color": "#1e293b", "stroke_width": 1.5},
            axis_config={"stroke_color": "#334155", "stroke_width": 2},
        ).shift(DOWN * 0.25)

        self.play(FadeIn(title, shift=DOWN * 0.2), FadeIn(plane), run_time=0.8)

        # 3 players: initial scattered positions -> clustered target positions
        players = [
            {
                "name": "Jogador A",
                "color": "#38bdf8",
                "start": [(-2.6, 1.4), (0.8, 0.2), (-0.5, -1.3), (1.9, 1.8), (-1.4, -0.3)],
                "end": [(-3.0, 1.3), (-2.5, 1.7), (-2.7, 0.9), (-3.3, 1.0), (-2.3, 1.25)],
                "center": (-2.76, 1.23),
            },
            {
                "name": "Jogador B",
                "color": "#f59e0b",
                "start": [(2.4, -0.8), (-1.2, 1.7), (0.4, -1.6), (-2.1, -1.1), (1.5, 0.9)],
                "end": [(2.8, 1.2), (3.2, 1.6), (2.5, 1.7), (3.1, 0.9), (2.7, 1.35)],
                "center": (2.86, 1.35),
            },
            {
                "name": "Jogador C",
                "color": "#34d399",
                "start": [(-0.2, 1.9), (2.7, 0.4), (-2.8, -0.5), (1.1, -0.4), (-0.8, 0.6)],
                "end": [(0.0, -1.5), (0.4, -1.9), (-0.4, -1.8), (0.2, -1.2), (-0.3, -1.4)],
                "center": (-0.02, -1.56),
            },
        ]

        dot_groups = []
        for p in players:
            g = VGroup(*[Dot(plane.c2p(x, y), color=p["color"], radius=0.11) for x, y in p["start"]])
            dot_groups.append(g)

        status = Text("Antes do treino: tudo misturado", font_size=22, color="#94a3b8")
        status.to_edge(DOWN, buff=0.35)

        self.play(*[FadeIn(g, scale=0.5) for g in dot_groups], FadeIn(status), run_time=0.9)
        self.wait(0.8)

        # Update status: pulling same players together, pushing different apart
        status_train = Text("Treino: puxa iguais para perto • empurra diferentes para longe", font_size=22, color="#e2e8f0")
        status_train.to_edge(DOWN, buff=0.35)
        self.play(Transform(status, status_train), run_time=0.5)

        # Animate dots moving to their clusters
        anims = []
        for p, g in zip(players, dot_groups):
            for dot, (ex, ey) in zip(g, p["end"]):
                anims.append(dot.animate.move_to(plane.c2p(ex, ey)))

        self.play(*anims, run_time=2.4, rate_func=smooth)

        # Draw soft cluster circles and labels
        cluster_overlays = VGroup()
        for p in players:
            cx, cy = p["center"]
            circ = Circle(radius=0.82, color=p["color"], stroke_width=2.5, fill_color=p["color"], fill_opacity=0.12)
            circ.move_to(plane.c2p(cx, cy))
            lbl = Text(p["name"], font_size=20, color=p["color"], weight=BOLD)
            lbl.next_to(circ, UP if cy > 0 else DOWN, buff=0.14)
            cluster_overlays.add(VGroup(circ, lbl))

        self.play(FadeIn(cluster_overlays), run_time=0.8)

        # Show distance line between two clusters (far = different)
        c_a = plane.c2p(*players[0]["center"])
        c_b = plane.c2p(*players[1]["center"])
        dist_line = DashedLine(c_a, c_b, color="#94a3b8", stroke_width=2.5)
        dist_lbl = Text("Longe = estilos diferentes", font_size=19, color="#cbd5e1")
        dist_lbl.next_to(dist_line, UP, buff=0.15)

        self.play(Create(dist_line), FadeIn(dist_lbl), run_time=0.8)
        self.wait(2.0)
