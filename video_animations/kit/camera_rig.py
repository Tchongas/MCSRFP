"""12. Smooth Camera Rig helpers for MovingCameraScene — zoom, focus, and reset."""

from manim import *
from manim.utils.rate_functions import ease_out_cubic


def focus_on(
    scene: MovingCameraScene,
    target: Mobject,
    margin: float = 1.45,
    run_time: float = 1.0,
) -> Animation:
    """Smoothly zoom and pan the camera to frame `target` with breathing room."""
    frame = scene.camera.frame
    aspect = config.frame_width / config.frame_height
    target_w = max(target.width * margin, target.height * margin * aspect)
    return frame.animate(run_time=run_time, rate_func=ease_out_cubic).set(width=target_w).move_to(target.get_center())


def reset_camera(
    scene: MovingCameraScene,
    run_time: float = 0.9,
) -> Animation:
    """Return camera smoothly to the default full-frame view."""
    frame = scene.camera.frame
    return frame.animate(run_time=run_time, rate_func=ease_out_cubic).set(width=config.frame_width).move_to(ORIGIN)
