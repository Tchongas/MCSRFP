"""MCSR Video Motion-Graphics Toolkit (15 Manim helper modules)."""

from .theme import PALETTE, FONTS, apply_theme, make_dot_grid_bg
from .typography import mc_text, styled_text, mono_label, highlight_text, title_block
from .cards import mc_panel, glass_card, pill_badge, stat_card, callout_banner
from .layout import auto_fit, split_screen, card_grid, safe_frame
from .animations import pop_in, slide_in, stagger_in, pulse_ring, smooth_wipe_out
from .counters import animated_counter, similarity_meter, animate_meter
from .diagrams import flow_node, connect_nodes, pipeline_row, animate_signal_pulse
from .charts import signal_strip, cluster_cloud, bar_comparison
from .overlays import lower_third, screen_frame, alert_toast
from .minecraft import (
    mc_player_marker,
    xp_progress_bar,
    hotbar_widget,
    animate_slot_switch,
    player_avatar_chip,
    timeline_phases_bar,
)
from .camera_rig import focus_on, reset_camera
from .spotlight import dim_except, pointer_callout, highlight_box
from .transitions import play_chapter_intro, vs_divider
from .real_data import load_track_snippet
