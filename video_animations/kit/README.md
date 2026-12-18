# Video Motion-Graphics Kit (`video_animations/kit`)

Reusable Manim toolkit designed for clean, modern YouTube motion graphics (dark studio aesthetic, native Windows fonts, cards, badges, animated meters, pipelines, charts, and broadcast overlays).

---

## Quick Start

Import directly from `kit` inside any scene in `E:\TCC data\video_animations\`:

```python
from manim import *
from kit import apply_theme, title_block, stat_card, pop_in, PALETTE

class MyScene(Scene):
    def construct(self):
        apply_theme(self, dot_grid=True)
        header = title_block("Título", subtitle="Subtítulo", kicker="Parte 1").to_corner(UL, buff=0.55)
        card = stat_card("99.5%", "Taxa de acerto", accent=PALETTE.emerald)
        self.play(pop_in(header), pop_in(card))
        self.wait(1.5)
```

---

## The 10 Helpers & Tools

### 1. Theme & Design System — `kit/theme.py`
Consistent dark-studio palette (`PALETTE`), curated installed Windows fonts (`FONTS`: `Segoe UI`, `Cascadia Mono`, `Bahnschrift`), and a subtle dot-matrix backdrop so scenes never look like flat black Manim defaults.

- `PALETTE`: `.bg`, `.surface`, `.surface_alt`, `.border`, `.border_bright`, `.text`, `.muted`, `.subtle`, `.cyan`, `.blue`, `.indigo`, `.violet`, `.emerald`, `.amber`, `.orange`, `.rose`, `.red`.
- `apply_theme(scene, dot_grid=True, grid_opacity=0.22)`: sets background color and adds dot grid at `z_index=-10`.
- `make_dot_grid_bg(x_step=0.75, y_step=0.75, radius=0.018, color=..., opacity=0.22)`.

### 2. Styled Typography — `kit/typography.py`
Crisp non-LaTeX text using native system fonts (`Segoe UI` / `Cascadia Mono`) with optional drop-shadows and inline keyword coloring.

- `styled_text(text, size=28, color=PALETTE.text, weight=NORMAL, font=FONTS["body"], shadow=False, t2c=None)`
- `mono_label(text, size=20, color=PALETTE.cyan, weight=MEDIUM)` — monospace for ticks, percentages, scores.
- `highlight_text(text, highlights={"palavra": PALETTE.cyan}, size=30)` — color specific words inside a sentence.
- `title_block(title, subtitle=None, kicker=None, accent=PALETTE.cyan, align=LEFT, title_size=40)` — structured kicker + title + subtitle header.

### 3. Cards & Badges — `kit/cards.py`
Modern dark rounded containers with subtle drop shadows, borders, and accent bars.

- `glass_card(content, padding_x=0.45, padding_y=0.35, accent=None, min_width=0, min_height=0)` — wraps *any* Manim mobject in a styled card.
- `pill_badge(text, color=PALETTE.cyan, font_size=16, mono=True)` — rounded tag (`20 TICKS/S`, `93% MATCH`).
- `stat_card(value, label, sublabel=None, accent=PALETTE.emerald, min_width=3.2)` — big metric reveal card.
- `callout_banner(text, accent=PALETTE.cyan, tag=None, font_size=21)` — banner with optional leading pill tag.

### 4. Layout & Composition — `kit/layout.py`
Prevents overlapping and off-screen clipping.

- `auto_fit(mobj, max_width=12.4, max_height=6.6)` — scales down only if needed.
- `split_screen(left, right, ratio=0.46, total_width=12.6, gap=0.5, y_offset=-0.2)` — balanced two-column layout.
- `card_grid(items, cols=2, buff_x=0.4, buff_y=0.35)` — clean multi-card grid.
- `safe_frame(margin_x=0.7, margin_y=0.5)` — invisible YouTube title-safe reference box.

### 5. Smooth Motion Presets — `kit/animations.py`
Snappy, eased YouTube-style animations (`ease_out_cubic`, `ease_out_back`) instead of stiff default transitions.

- `pop_in(mobj, run_time=0.55)` — scale-up + fade with subtle overshoot.
- `slide_in(mobj, direction=UP, distance=0.35, run_time=0.6)` — directional slide + fade.
- `stagger_in(group, direction=UP, distance=0.25, lag_ratio=0.12, run_time=0.9)` — staggered reveal for cards/lists.
- `pulse_ring(center, color="#38bdf8", start_radius=0.12, end_radius=0.85, run_time=0.9)` — expanding radar ring.
- `smooth_wipe_out(mobj, direction=DOWN, distance=0.25, run_time=0.45)` — clean exit.

### 6. Animated Counters & Similarity Meters — `kit/counters.py`
Dynamic monospace counters and horizontal similarity bars.

- `animated_counter(start=0.0, end=100.0, prefix="", suffix="%", decimals=1, font_size=48, color=PALETTE.emerald)` → returns `(tracker, dynamic_mobject)`.
- `similarity_meter(label, target_value=0.93, color=PALETTE.rose, width=5.4, threshold=0.75)` → returns `(meter_group, tracker)`.
- `animate_meter(tracker, value, run_time=1.1)` — smoothly animates the bar and percentage readout.

### 7. Flowcharts & Pipelines — `kit/diagrams.py`
Build architecture/process diagrams in a few lines with animated signal pulses.

- `flow_node(title, subtitle=None, accent=PALETTE.cyan, min_width=2.3, min_height=1.0)`
- `connect_nodes(src, dst, color=PALETTE.border_bright, curved=False, angle=0.35, buff=0.14)`
- `pipeline_row([(title, subtitle, accent), ...], buff=0.85)` → returns `(nodes, arrows)`.
- `animate_signal_pulse(arrow, color=PALETTE.cyan, run_time=0.7)` — glowing dot traveling along an arrow.

### 8. Stylized Charts & Clusters — `kit/charts.py`
High-craft data visuals without default matplotlib/Manim clutter.

- `signal_strip(label, fn, color=PALETTE.cyan, x_max=8.0, width=8.2, height=1.15, step_mode=False)` → returns `(label_and_axes, curve, axes)`.
- `cluster_cloud(plane, center, points, label, color=PALETTE.cyan, radius=0.72, label_dir=UP)` — translucent halo + dots + centroid + label.
- `bar_comparison([(name, val, color), ...], max_val=100.0, bar_width=4.6, suffix="%")` — horizontal bar chart inside a glass card.

### 9. YouTube & Minecraft Overlays — `kit/overlays.py`
Broadcast-style elements ready to layer over Minecraft footage (especially with transparent export).

- `lower_third(title, subtitle=None, accent=PALETTE.cyan)` — bottom-left broadcast lower third.
- `screen_frame(label="Minecraft Gameplay", width=5.6, accent=..., chroma_fill=None)` — 16:9 stylized frame placeholder.
- `alert_toast(message, level="danger")` — bottom floating toast (`"danger"`, `"success"`, `"info"`).

### 10. One-Command Render & Transparent Export CLI — `kit/render.py`
Render any scene with consistent presets, including alpha-channel `.mov` overlays for Premiere/DaVinci/CapCut:

```powershell
python kit/render.py kit_showcase.py KitShowcase -q preview      # 480p 15fps (fast)
python kit/render.py kit_showcase.py KitShowcase -q medium       # 720p 30fps (review)
python kit/render.py kit_showcase.py KitShowcase -q hd           # 1080p 60fps (final)
python kit/render.py kit_showcase.py KitShowcase -q transparent  # 1080p 60fps .mov with alpha
```

### 11. Minecraft-Themed Widgets — `kit/minecraft.py`
Clean, stylized Minecraft UI elements built in vector graphics (no blurry screenshots).

- `hotbar_widget(active_slot=0, labels=None, slot_size=0.62, accent=PALETTE.amber)` → returns `(full_group, selector, slots)`.
- `animate_slot_switch(selector, slots, target_slot, run_time=0.28)` — snappy slot switch.
- `player_avatar_chip(name, color=PALETTE.cyan, tag=None, tag_color=None)` — stylized Minecraft-head avatar + name + status badge (`BANIDO`, `CONTA NOVA`).
- `timeline_phases_bar(active_index=None)` — `Overworld → Nether → Bastion → Fortress → Stronghold → End` progress bar.

### 12. Smooth Camera Rig — `kit/camera_rig.py`
For `MovingCameraScene`: smooth YouTube-style zoom & pan into clusters or details.

- `focus_on(scene, target, margin=1.45, run_time=1.0)`
- `reset_camera(scene, run_time=0.9)`

### 13. Spotlight & Attention Helpers — `kit/spotlight.py`
Direct viewer attention without cluttering the screen.

- `dim_except(all_items, keep, dim_opacity=0.16, run_time=0.5)` — dims everything else.
- `pointer_callout(target_point, text, direction=UR, length=0.9, color=PALETTE.amber)` — dot + leader line + pill label.
- `highlight_box(mobj, color=PALETTE.amber, buff=0.16)` — glowing rounded focus box.

### 14. Chapter Cards & VS Dividers — `kit/transitions.py`
- `play_chapter_intro(scene, number="02", title="Apagando o Mapa", subtitle="", accent=PALETTE.cyan)` — full-screen punchy chapter transition.
- `vs_divider(height=5.4, accent=PALETTE.rose)` — vertical divider with a centered `VS` badge.

### 15. Real Replay Track Loader — `kit/real_data.py`
Feed **actual 20 Hz MCSR replay telemetry** from `mcsrfp_tracks_v1.4/data/tracks/*.npz` straight into Manim plots (with automatic synthetic fallback):

- `load_track_snippet(track_path=None, start_tick=1000, n_ticks=200)` → returns `{"t", "d_yaw", "speed", "held_slot", "source"}`.
