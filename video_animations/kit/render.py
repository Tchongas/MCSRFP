"""10. One-Command Render & Export CLI for Manim scenes (supports transparent overlays)."""

import argparse
import subprocess
import sys
from pathlib import Path

QUALITY_FLAGS = {
    "preview": ["-ql"],              # 480p 15fps — fastest iteration
    "medium": ["-qm"],               # 720p 30fps — review quality
    "hd": ["-qh"],                   # 1080p 60fps — YouTube final
    "transparent": ["-qh", "-t"],    # 1080p 60fps with alpha channel (.mov)
}


def main():
    parser = argparse.ArgumentParser(description="Render Manim video scenes with preset quality.")
    parser.add_argument("file", help="Path to scene .py file")
    parser.add_argument("scene", help="Scene class name")
    parser.add_argument(
        "-q",
        "--quality",
        choices=list(QUALITY_FLAGS.keys()),
        default="medium",
        help="Render preset (default: medium)",
    )
    args = parser.parse_args()

    scene_path = Path(args.file).resolve()
    cmd = ["manim", *QUALITY_FLAGS[args.quality], str(scene_path), args.scene]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=scene_path.parent)
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
