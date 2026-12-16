from manim import *
import numpy as np


class ReplayToSignals(Scene):
    """Cena 1: Como o movimento do jogador vira sinais a 20 ticks por segundo."""

    def construct(self):
        self.camera.background_color = "#0e1117"

        title = Text("Replay → Sinais no Tempo", font_size=38, weight=BOLD, color=WHITE)
        subtitle = Text("20 leituras por segundo (sem o mapa)", font_size=22, color="#94a3b8")
        header = VGroup(title, subtitle).arrange(DOWN, buff=0.15).to_edge(UP, buff=0.45)

        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.8)

        # Create 3 stacked signal tracks
        t_max = 8.0
        track_specs = [
            ("Giro da Câmera", "#38bdf8", lambda t: 0.75 * np.sin(2.4 * t) + 0.45 * np.sin(6.1 * t) * np.exp(-0.12 * ((t - 3.5) ** 2))),
            ("Velocidade", "#34d399", lambda t: 0.55 + 0.35 * np.sin(1.3 * t + 0.4) + 0.15 * np.cos(4.2 * t)),
            ("Cliques / Hotbar", "#f59e0b", lambda t: 0.85 if (int(t * 5) % 7 in (0, 2)) else 0.08),
        ]

        tracks = VGroup()
        curves = []
        scan_dots = []

        y_positions = [1.35, -0.35, -2.05]

        for (label_text, color, fn), y_pos in zip(track_specs, y_positions):
            ax = Axes(
                x_range=[0, t_max, 1],
                y_range=[-1.2, 1.2, 1],
                x_length=8.8,
                y_length=1.25,
                axis_config={"color": "#334155", "stroke_width": 2, "include_ticks": False},
                tips=False,
            )
            ax.move_to(RIGHT * 1.15 + UP * y_pos)

            lbl = Text(label_text, font_size=22, color=color, weight=MEDIUM)
            lbl.next_to(ax, LEFT, buff=0.35)

            if label_text == "Cliques / Hotbar":
                # Step-like discrete pulses
                xs = np.linspace(0, t_max, 160)
                ys = [fn(x) for x in xs]
                pts = [ax.c2p(x, y) for x, y in zip(xs, ys)]
                curve = VMobject(color=color, stroke_width=3)
                curve.set_points_as_corners(pts)
            else:
                curve = ax.plot(fn, x_range=[0, t_max, 0.04], color=color, stroke_width=3.5)

            dot = Dot(ax.c2p(0, fn(0)), color=color, radius=0.07)
            tracks.add(VGroup(lbl, ax))
            curves.append(curve)
            scan_dots.append(dot)

        self.play(FadeIn(tracks, lag_ratio=0.15), run_time=0.9)

        # Vertical scanline sweeping across all 3 tracks
        scanline = DashedLine(
            start=tracks[0][1].c2p(0, 1.2),
            end=tracks[2][1].c2p(0, -1.2),
            color="#e2e8f0",
            stroke_width=2,
            dash_length=0.1,
        )
        tick_tracker = ValueTracker(0)
        tick_badge = always_redraw(
            lambda: Text(
                f"Tick {int(tick_tracker.get_value()):03d}",
                font_size=20,
                color="#cbd5e1",
            ).next_to(tracks[0][1], UP, aligned_edge=RIGHT, buff=0.15)
        )

        self.add(scanline, tick_badge, *scan_dots)

        # Animate drawing all 3 curves together while moving scanline and tick counter
        self.play(
            *[Create(c) for c in curves],
            scanline.animate.shift(RIGHT * 8.8),
            tick_tracker.animate.set_value(160),
            *[MoveAlongPath(d, c) for d, c in zip(scan_dots, curves)],
            run_time=4.5,
            rate_func=linear,
        )

        # Fade out scanline, show punchline
        footer = Text(
            "Sem mapa, sem seed — só o jeito de jogar",
            font_size=24,
            color="#e2e8f0",
            weight=MEDIUM,
        ).to_edge(DOWN, buff=0.4)

        self.play(FadeOut(scanline), FadeIn(footer, shift=UP * 0.2), run_time=0.8)
        self.wait(1.8)
