"""Quick showcase & smoke test for all 10 helpers in the video_animations/kit toolkit."""

from manim import *
from kit import (
    PALETTE,
    apply_theme,
    title_block,
    highlight_text,
    pill_badge,
    stat_card,
    auto_fit,
    pop_in,
    slide_in,
    stagger_in,
    pulse_ring,
    similarity_meter,
    animate_meter,
    pipeline_row,
    animate_signal_pulse,
    bar_comparison,
    lower_third,
    alert_toast,
)


class KitShowcase(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True)

        # 1. Header + Pipeline
        header = title_block(
            "Do Replay ao Veredito",
            subtitle="Exemplo dos componentes do kit visual",
            kicker="Motion Graphics Kit",
            accent=PALETTE.cyan,
        ).to_corner(UL, buff=0.55)
        self.play(slide_in(header, direction=DOWN))

        nodes, arrows = pipeline_row(
            [
                ("Replay", "20 ticks/s", PALETTE.cyan),
                ("Sem Mapa", "só movimento", PALETTE.amber),
                ("Modelo", "ponto no plano", PALETTE.violet),
                ("Veredito", "match ou novo", PALETTE.rose),
            ],
            buff=0.65,
        )
        auto_fit(VGroup(nodes, arrows), max_width=12.4)
        VGroup(nodes, arrows).move_to(DOWN * 0.25)

        self.play(stagger_in(nodes, direction=UP, lag_ratio=0.14))
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.15, run_time=0.7))
        self.play(
            Succession(*[animate_signal_pulse(a, color=PALETTE.cyan, run_time=0.4) for a in arrows])
        )
        self.wait(0.6)

        # 2. Transition to Stat Card + Similarity Meter + Toast
        self.play(FadeOut(VGroup(nodes, arrows), shift=UP * 0.3), run_time=0.45)

        stat = stat_card("99.5%", "Taxa de acerto", sublabel="em milhares de runs reais", accent=PALETTE.emerald)
        meter, tracker = similarity_meter("Player Banido", target_value=0.93, color=PALETTE.rose, threshold=0.75)
        lt = lower_third("Capítulo 4", "Testando a conta suspeita", accent=PALETTE.rose)
        toast = alert_toast("93% parecido com Player Banido", level="danger")

        stat.move_to(LEFT * 3.4 + DOWN * 0.1)
        meter.move_to(RIGHT * 2.1 + DOWN * 0.1)

        self.play(pop_in(stat), slide_in(meter, direction=LEFT), slide_in(lt, direction=RIGHT))
        self.play(animate_meter(tracker, 0.93, run_time=1.0))
        self.play(pulse_ring(stat.get_center(), color=PALETTE.emerald), slide_in(toast, direction=UP))
        self.wait(1.2)
