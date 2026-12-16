from manim import *
import numpy as np


class SegmentsToPlane(Scene):
    """Cena 2: Trechos de 1 minuto da partida viram pontos em um plano (Mapa de Estilos)."""

    def construct(self):
        self.camera.background_color = "#0e1117"

        title = Text("Cada trecho vira um ponto no mapa", font_size=36, weight=BOLD, color=WHITE)
        title.to_edge(UP, buff=0.4)
        self.play(FadeIn(title, shift=DOWN * 0.2), run_time=0.7)

        # Left side: Match timeline bar split into 1-min segments
        bar_label = Text("1 Partida (trechos de 1 min)", font_size=20, color="#94a3b8")
        segments = VGroup()
        seg_colors = ["#38bdf8", "#38bdf8", "#38bdf8", "#38bdf8"]
        for i, col in enumerate(seg_colors):
            rect = RoundedRectangle(
                width=0.95,
                height=0.55,
                corner_radius=0.08,
                fill_color=col,
                fill_opacity=0.25,
                stroke_color=col,
                stroke_width=2.5,
            )
            txt = Text(f"{i+1}m", font_size=18, color=WHITE)
            txt.move_to(rect.get_center())
            segments.add(VGroup(rect, txt))

        segments.arrange(RIGHT, buff=0.12)
        bar_group = VGroup(bar_label, segments).arrange(DOWN, buff=0.2)
        bar_group.to_edge(LEFT, buff=0.65).shift(UP * 1.1)

        # Model box below the timeline
        model_box = RoundedRectangle(
            width=3.2,
            height=1.1,
            corner_radius=0.16,
            fill_color="#1e293b",
            fill_opacity=0.95,
            stroke_color="#818cf8",
            stroke_width=3,
        )
        model_text = Text("Modelo", font_size=26, weight=BOLD, color="#c7d2fe")
        model_text.move_to(model_box.get_center())
        model_group = VGroup(model_box, model_text)
        model_group.next_to(bar_group, DOWN, buff=1.05)

        arrow_in = Arrow(
            segments.get_bottom() + DOWN * 0.08,
            model_box.get_top() + UP * 0.08,
            color="#64748b",
            buff=0.05,
            stroke_width=3,
        )

        # Right side: 2D Plane ("Mapa de Estilos")
        plane_box = RoundedRectangle(
            width=5.6,
            height=4.8,
            corner_radius=0.2,
            fill_color="#111827",
            fill_opacity=0.9,
            stroke_color="#334155",
            stroke_width=2.5,
        ).to_edge(RIGHT, buff=0.65).shift(DOWN * 0.25)

        grid = NumberPlane(
            x_range=[-3, 3, 1],
            y_range=[-3, 3, 1],
            x_length=5.2,
            y_length=4.4,
            background_line_style={"stroke_color": "#1e293b", "stroke_width": 1.5},
            axis_config={"stroke_color": "#334155", "stroke_width": 2},
        ).move_to(plane_box.get_center())

        plane_label = Text("Mapa de Estilos", font_size=22, color="#cbd5e1", weight=MEDIUM)
        plane_label.next_to(plane_box, UP, buff=0.18)

        arrow_out = Arrow(
            model_box.get_right() + RIGHT * 0.08,
            plane_box.get_left() + LEFT * 0.08,
            color="#818cf8",
            buff=0.08,
            stroke_width=3.5,
        )

        self.play(
            FadeIn(bar_group),
            FadeIn(model_group),
            GrowArrow(arrow_in),
            FadeIn(plane_box),
            FadeIn(grid),
            FadeIn(plane_label),
            GrowArrow(arrow_out),
            run_time=1.0,
        )

        # Animate each segment flying into the model and popping out as a dot on the plane
        target_coords = [
            (-1.2, 1.1),
            (-0.85, 0.75),
            (-1.45, 0.65),
            (-1.0, 1.35),
        ]

        created_dots = VGroup()
        for seg, (x, y) in zip(segments, target_coords):
            flying = seg[0].copy().set_fill(opacity=0.8)
            dot = Dot(grid.c2p(x, y), color="#38bdf8", radius=0.1)
            glow = Dot(grid.c2p(x, y), color="#38bdf8", radius=0.22, fill_opacity=0.25)
            self.play(
                flying.animate.move_to(model_box.get_center()).scale(0.3),
                run_time=0.45,
            )
            self.play(
                ReplacementTransform(flying, dot),
                FadeIn(glow),
                run_time=0.5,
            )
            created_dots.add(dot, glow)

        # Add legend for Player A
        leg_a = VGroup(
            Dot(color="#38bdf8", radius=0.08),
            Text("Jogador A", font_size=18, color="#38bdf8"),
        ).arrange(RIGHT, buff=0.12).next_to(plane_box, DOWN, aligned_edge=LEFT, buff=0.2)

        self.play(FadeIn(leg_a), run_time=0.5)
        self.wait(1.6)
