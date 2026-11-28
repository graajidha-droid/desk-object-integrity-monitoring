"""
Run the desk-monitoring pipeline.

Examples (from project root, venv active):
    venv\\Scripts\\python.exe run_pipeline.py --mode gt --scene scenario
    venv\\Scripts\\python.exe run_pipeline.py --mode yolo --scene original
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Office desk object-integrity pipeline")
    p.add_argument("--mode", choices=["gt", "yolo"], default="gt",
                   help="gt = labelled synthetic boxes; yolo = pretrained detector")
    p.add_argument("--scene", choices=["scenario", "original"], default="scenario")
    p.add_argument("--video", default="", help="Override video path")
    p.add_argument("--max-frames", type=int, default=0)
    args = p.parse_args()

    default_video = {
        ("gt", "scenario"): ROOT / "data" / "raw" / "synthetic_desk_scenario.mp4",
        ("gt", "original"): ROOT / "data" / "raw" / "synthetic_desk_test.mp4",
        ("yolo", "scenario"): ROOT / "data" / "raw" / "synthetic_desk_scenario.mp4",
        ("yolo", "original"): ROOT / "data" / "raw" / "synthetic_desk_test.mp4",
    }[(args.mode, args.scene)]
    video = Path(args.video) if args.video else default_video
    if not video.is_file():
        raise SystemExit(
            f"Video missing: {video}\n"
            "Generate scenario: venv\\Scripts\\python.exe data\\raw\\generate_synthetic_scenario.py"
        )
    summary = run_pipeline(video, mode=args.mode, scene=args.scene, max_frames=args.max_frames)
    print(json.dumps({k: summary[k] for k in
                      ("mode", "scene", "source", "frames_processed",
                       "n_unique_tracks", "n_events", "event_types", "outputs", "limitation")},
                     indent=2))


if __name__ == "__main__":
    main()
