"""
src/video_io.py  —  Milestone 1: Basic Video Processing
========================================================
Provides functions to:
  1. Open a video file and read its metadata (resolution, FPS, frame count, duration).
  2. Extract frames at a configurable interval and save them as JPEG images.
  3. Print a summary report to stdout.

This module is intentionally simple and self-contained so it can be tested
independently of detection or tracking.

Usage (from project root, venv active):
    venv\\Scripts\\python.exe src/video_io.py data/raw/synthetic_desk_test.mp4

Or import in other modules:
    from src.video_io import open_video, extract_frames, video_metadata
"""

import cv2
import json
import datetime
from pathlib import Path


# ── Public API ────────────────────────────────────────────────────────────────

def video_metadata(cap: cv2.VideoCapture) -> dict:
    """
    Read and return metadata from an already-opened VideoCapture object.

    Returns a dict with keys:
        width, height, fps, frame_count, duration_s, fourcc_str
    """
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    count  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Some codecs report 0 FPS for still images; guard against division by zero
    duration = count / fps if fps > 0 else 0.0

    # Decode the 4-character codec code into a human-readable string
    raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4))

    return {
        "width":       width,
        "height":      height,
        "fps":         fps,
        "frame_count": count,
        "duration_s":  round(duration, 2),
        "fourcc":      fourcc_str,
    }


def open_video(video_path: str | Path) -> cv2.VideoCapture:
    """
    Open a video file and verify it opened correctly.

    Raises FileNotFoundError if the file does not exist.
    Raises RuntimeError if OpenCV cannot open it.
    """
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p.resolve()}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {p.resolve()}")
    return cap


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    every_n_frames: int = 25,
    max_frames: int = 0,
    prefix: str = "frame",
    quality: int = 95,
) -> dict:
    """
    Extract frames from a video file and save them as JPEG images.

    Parameters
    ----------
    video_path     : path to the source video file
    output_dir     : directory where frame images will be saved (created if needed)
    every_n_frames : save one frame every N frames  (default: 25 → 1 per second at 25 FPS)
    max_frames     : maximum number of frames to save; 0 = no limit
    prefix         : filename prefix for saved frames (e.g. "frame" → "frame_0000.jpg")
    quality        : JPEG quality 0-100 (default 95)

    Returns
    -------
    dict with keys:
        saved_paths   : list of Path objects for saved images
        total_read    : total frames read from video
        total_saved   : number of frames actually saved
        meta          : video metadata dict
        output_dir    : resolved output directory path (str)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_video(video_path)
    meta = video_metadata(cap)

    saved_paths: list[Path] = []
    frame_idx   = 0   # index of the current frame being read
    saved_count = 0   # how many frames we have saved so far

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # end of video

        # Save this frame if it falls on the chosen interval
        if frame_idx % every_n_frames == 0:
            filename = out_dir / f"{prefix}_{frame_idx:06d}.jpg"
            cv2.imwrite(str(filename), frame, encode_params)
            saved_paths.append(filename)
            saved_count += 1

            # Stop early if we have reached max_frames
            if max_frames > 0 and saved_count >= max_frames:
                break

        frame_idx += 1

    cap.release()

    return {
        "saved_paths": saved_paths,
        "total_read":  frame_idx,
        "total_saved": saved_count,
        "meta":        meta,
        "output_dir":  str(out_dir.resolve()),
    }


def print_report(result: dict, video_path: str | Path) -> None:
    """Print a human-readable summary of an extract_frames() result."""
    m = result["meta"]
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  VIDEO I/O REPORT  —  Milestone 1")
    print(bar)
    print(f"  Source      : {Path(video_path).resolve()}")
    print(f"  Resolution  : {m['width']} x {m['height']}  px")
    print(f"  FPS         : {m['fps']:.2f}")
    print(f"  Frame count : {m['frame_count']}")
    print(f"  Duration    : {m['duration_s']:.2f} s")
    print(f"  Codec       : {m['fourcc']}")
    print(f"{bar}")
    print(f"  Output dir  : {result['output_dir']}")
    print(f"  Frames read : {result['total_read']}")
    print(f"  Frames saved: {result['total_saved']}")
    if result["saved_paths"]:
        print(f"  First frame : {result['saved_paths'][0].name}")
        print(f"  Last  frame : {result['saved_paths'][-1].name}")
    print(bar)


# ── CLI entry point ───────────────────────────────────────────────────────────

def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Milestone 1 — extract and save frames from a video."
    )
    parser.add_argument("video",          help="Path to input video file")
    parser.add_argument("--output",  "-o", default="outputs/frames",
                        help="Output directory for saved frames (default: outputs/frames)")
    parser.add_argument("--every",   "-e", type=int, default=25,
                        help="Save one frame every N frames (default: 25)")
    parser.add_argument("--max",     "-m", type=int, default=0,
                        help="Maximum frames to save; 0 = all (default: 0)")
    parser.add_argument("--prefix",  "-p", default="frame",
                        help="Filename prefix (default: frame)")
    parser.add_argument("--quality", "-q", type=int, default=95,
                        help="JPEG quality 0-100 (default: 95)")
    parser.add_argument("--json-log", default=None,
                        help="Optional path to save a JSON log of the result")
    args = parser.parse_args(argv)

    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Starting frame extraction...")

    result = extract_frames(
        video_path     = args.video,
        output_dir     = args.output,
        every_n_frames = args.every,
        max_frames     = args.max,
        prefix         = args.prefix,
        quality        = args.quality,
    )

    print_report(result, args.video)

    # Optionally save a JSON log
    if args.json_log:
        log_path = Path(args.json_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_data = {
            "timestamp":   datetime.datetime.now().isoformat(),
            "video":       str(Path(args.video).resolve()),
            "output_dir":  result["output_dir"],
            "total_read":  result["total_read"],
            "total_saved": result["total_saved"],
            "meta":        result["meta"],
            "saved_files": [str(p) for p in result["saved_paths"]],
        }
        log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
        print(f"\n  📄  JSON log saved to: {log_path.resolve()}")

    print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S')}] Done.\n")
    return result


if __name__ == "__main__":
    main()
