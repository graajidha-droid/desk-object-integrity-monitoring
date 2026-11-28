"""
tests/test_milestone1.py  —  Milestone 1: Basic Video Processing Tests
=======================================================================
Tests:
  1. Synthetic video exists and can be opened.
  2. Metadata values are sensible (correct resolution, FPS, duration).
  3. Frame extraction creates the expected number of JPEG files.
  4. Saved frames are valid images (non-zero size, correct resolution).
  5. Frame filenames follow the expected naming pattern.
  6. A 10-frame thumbnail grid is saved as a single overview image.

Run from the project root (venv active):
    venv\\Scripts\\python.exe tests/test_milestone1.py

All output (frames + grid) is saved under outputs/frames/.
A JSON log is saved to outputs/logs/milestone1_results.json.
"""

import sys
import json
import datetime
from pathlib import Path

import cv2
import numpy as np

# ── Make sure src/ is importable ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.video_io import open_video, video_metadata, extract_frames, print_report

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_PATH   = Path("data/raw/synthetic_desk_test.mp4")
FRAMES_DIR   = Path("outputs/frames")
GRID_PATH    = Path("outputs/frames/milestone1_frame_grid.jpg")
LOG_PATH     = Path("outputs/logs/milestone1_results.json")

# Expected properties of the synthetic video
EXPECTED_W, EXPECTED_H = 960, 540
EXPECTED_FPS           = 25
EXPECTED_DURATION_S    = 20
EXTRACT_EVERY          = 25   # save 1 frame per second (25 FPS ÷ 25 = 1/s)

PASS = "[PASS]"
FAIL = "[FAIL]"

results = {
    "timestamp":   datetime.datetime.now().isoformat(),
    "tests":       [],
    "frames_saved": [],
    "meta":        {},
}


def record(name: str, ok: bool, detail: str = ""):
    icon = PASS if ok else FAIL
    msg  = f"  {icon}  {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    results["tests"].append({"name": name, "passed": ok, "detail": detail})
    return ok


def make_thumbnail_grid(frame_paths: list[Path], grid_path: Path,
                         cols: int = 5, thumb_w: int = 320) -> None:
    """
    Create a contact-sheet grid image from a list of frame paths.
    Saves the grid to grid_path.
    """
    thumbs = []
    for p in frame_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h_orig, w_orig = img.shape[:2]
        thumb_h = int(thumb_w * h_orig / w_orig)
        thumb   = cv2.resize(img, (thumb_w, thumb_h))

        # Burn the frame filename onto the thumbnail
        label = p.stem
        cv2.putText(thumb, label, (6, thumb_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(thumb, label, (5, thumb_h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0),   1, cv2.LINE_AA)
        thumbs.append(thumb)

    if not thumbs:
        print("    (no thumbnails to assemble)")
        return

    # Pad to fill the last row
    rows_needed = (len(thumbs) + cols - 1) // cols
    while len(thumbs) < rows_needed * cols:
        h, w = thumbs[0].shape[:2]
        thumbs.append(np.zeros((h, w, 3), dtype=np.uint8))

    rows_imgs = []
    for r in range(rows_needed):
        row = np.hstack(thumbs[r * cols:(r + 1) * cols])
        rows_imgs.append(row)
    grid = np.vstack(rows_imgs)

    grid_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"\n  [GRID]  Frame grid saved -> {grid_path.resolve()}")


# ── Run tests ─────────────────────────────────────────────────────────────────
def main():
    bar = "=" * 60
    print(f"\n{bar}")
    print("  MILESTONE 1 - BASIC VIDEO PROCESSING TESTS")
    print(bar)

    all_passed = True

    # ── Test 1: video file exists ─────────────────────────────────────────────
    ok = VIDEO_PATH.is_file()
    all_passed &= record("Video file exists", ok,
                          str(VIDEO_PATH.resolve()) if ok else f"Missing: {VIDEO_PATH}")
    if not ok:
        print("\n  [STOP]  Cannot continue without the video file.")
        print(f"      Run first: venv\\Scripts\\python.exe {Path('data/raw/generate_synthetic_video.py')}")
        sys.exit(1)

    # ── Test 2: video can be opened ───────────────────────────────────────────
    try:
        cap  = open_video(VIDEO_PATH)
        meta = video_metadata(cap)
        cap.release()
        results["meta"] = meta
        all_passed &= record("Video opened by OpenCV", True,
                              f"{meta['width']}x{meta['height']} @ {meta['fps']:.1f} FPS")
    except Exception as exc:
        all_passed &= record("Video opened by OpenCV", False, str(exc))
        sys.exit(1)

    # ── Test 3: metadata — resolution ────────────────────────────────────────
    ok = (meta["width"] == EXPECTED_W and meta["height"] == EXPECTED_H)
    all_passed &= record("Resolution correct",  ok,
                          f"{meta['width']}x{meta['height']} (expected {EXPECTED_W}x{EXPECTED_H})")

    # ── Test 4: metadata — FPS ───────────────────────────────────────────────
    ok = abs(meta["fps"] - EXPECTED_FPS) < 0.5
    all_passed &= record("FPS correct", ok,
                          f"{meta['fps']:.2f} (expected {EXPECTED_FPS})")

    # ── Test 5: metadata — duration ───────────────────────────────────────────
    ok = abs(meta["duration_s"] - EXPECTED_DURATION_S) <= 1.0
    all_passed &= record("Duration correct", ok,
                          f"{meta['duration_s']:.2f}s (expected ~{EXPECTED_DURATION_S}s)")

    # ── Test 6: frame extraction ──────────────────────────────────────────────
    print(f"\n  Extracting frames (every {EXTRACT_EVERY} frames = 1/second)...")
    result = extract_frames(
        video_path     = VIDEO_PATH,
        output_dir     = FRAMES_DIR,
        every_n_frames = EXTRACT_EVERY,
        prefix         = "synth",
        quality        = 95,
    )
    print_report(result, VIDEO_PATH)
    results["frames_saved"] = [str(p) for p in result["saved_paths"]]

    expected_count = meta["frame_count"] // EXTRACT_EVERY
    ok = result["total_saved"] >= expected_count - 2  # allow +-2 due to off-by-one
    all_passed &= record("Frame count correct", ok,
                          f"{result['total_saved']} saved (expected ~{expected_count})")

    # ── Test 7: saved frames are valid images ─────────────────────────────────
    invalid = 0
    wrong_size = 0
    for p in result["saved_paths"]:
        img = cv2.imread(str(p))
        if img is None:
            invalid += 1
        elif img.shape[1] != meta["width"] or img.shape[0] != meta["height"]:
            wrong_size += 1

    ok = (invalid == 0 and wrong_size == 0)
    all_passed &= record("All saved frames are valid JPEGs", ok,
                          f"invalid={invalid}, wrong_size={wrong_size}")

    # ── Test 8: filenames follow pattern ──────────────────────────────────────
    bad_names = [p for p in result["saved_paths"]
                 if not p.name.startswith("synth_") or not p.suffix == ".jpg"]
    ok = len(bad_names) == 0
    all_passed &= record("Frame filenames follow pattern synth_NNNNNN.jpg", ok,
                          f"{len(bad_names)} bad names" if not ok else "")

    # ── Generate thumbnail grid ───────────────────────────────────────────────
    # Pick up to 10 evenly-spaced frames for the grid
    paths = result["saved_paths"]
    step  = max(1, len(paths) // 10)
    grid_frames = paths[::step][:10]
    print(f"\n  Building {len(grid_frames)}-frame thumbnail grid...")
    make_thumbnail_grid(grid_frames, GRID_PATH, cols=5, thumb_w=320)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{bar}")
    passed = sum(1 for t in results["tests"] if t["passed"])
    total  = len(results["tests"])
    if all_passed:
        print(f"  [PASS]  All {total}/{total} tests PASSED - Milestone 1 complete.")
    else:
        print(f"  [FAIL]  {passed}/{total} tests passed - see failures above.")
    print(bar)

    # ── Save JSON log ─────────────────────────────────────────────────────────
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  [LOG]   JSON log -> {LOG_PATH.resolve()}")
    print(f"  [DIR]   Frame dir -> {FRAMES_DIR.resolve()}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
