"""
tests/test_milestone2.py  —  Milestone 2: YOLO Object Detection Tests
======================================================================
Tests:
  1. Model loads without error.
  2. Model has the expected number of COCO classes (80).
  3. detect_frame() runs and returns a list (may be empty on synthetic data).
  4. Every Detection object has valid fields (correct types, conf in 0-1, box coords sane).
  5. annotate_frame() returns an image of the same resolution (not in-place).
  6. Run detection on all 20 extracted frames; save annotated images.
  7. Generate a 10-frame annotated contact sheet.
  8. Summary report: classes detected, confidence stats, frames with 0 detections.

IMPORTANT NOTE ON SYNTHETIC DATA
---------------------------------
The synthetic test video contains plain coloured rectangles, not real photos.
The pretrained COCO model was trained on photographs of real objects (laptop,
cup, book, etc.). Detecting zero or very few objects on these rectangles is the
EXPECTED and CORRECT behaviour — it does NOT indicate a bug.
This is documented in the test output and JSON log as a known limitation.

Run from project root (venv active):
    $env:PYTHONIOENCODING='utf-8'
    venv\\Scripts\\python.exe tests\\test_milestone2.py
"""

import sys
import json
import datetime
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np

# Make sure src/ is importable
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.detector import load_model, detect_frame, annotate_frame, detect_video_frames, Detection

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME       = "yolov8n"
CONF_THRESHOLD   = 0.25
IOU_THRESHOLD    = 0.45
FRAMES_DIR       = Path("outputs/frames")
OUT_DIR          = Path("outputs/frames/annotated_m2")
GRID_PATH        = Path("outputs/frames/milestone2_detection_grid.jpg")
LOG_PATH         = Path("outputs/logs/milestone2_results.json")

PASS_TAG = "[PASS]"
FAIL_TAG = "[FAIL]"
NOTE_TAG = "[NOTE]"

log = {
    "milestone": 2,
    "timestamp": datetime.datetime.now().isoformat(),
    "model": MODEL_NAME,
    "conf_threshold": CONF_THRESHOLD,
    "tests": [],
    "detection_summary": {},
    "limitation_notes": [],
}


def record(name: str, ok: bool, detail: str = "") -> bool:
    tag  = PASS_TAG if ok else FAIL_TAG
    msg  = f"  {tag}  {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    log["tests"].append({"name": name, "passed": ok, "detail": detail})
    return ok


def make_grid(img_paths: list[Path], grid_path: Path,
              cols: int = 5, thumb_w: int = 320) -> None:
    thumbs = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        thumb_h = int(thumb_w * h / w)
        thumb   = cv2.resize(img, (thumb_w, thumb_h))
        label   = p.stem
        cv2.putText(thumb, label, (5, thumb_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(thumb, label, (4, thumb_h - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,0,0),     1, cv2.LINE_AA)
        thumbs.append(thumb)

    if not thumbs:
        return

    rows_needed = (len(thumbs) + cols - 1) // cols
    while len(thumbs) < rows_needed * cols:
        h, w = thumbs[0].shape[:2]
        thumbs.append(np.zeros((h, w, 3), dtype=np.uint8))

    rows_imgs = [np.hstack(thumbs[r * cols:(r + 1) * cols])
                 for r in range(rows_needed)]
    grid = np.vstack(rows_imgs)
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  [GRID]  Annotated grid -> {grid_path.resolve()}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> int:
    bar = "=" * 60
    print(f"\n{bar}")
    print("  MILESTONE 2 - YOLO OBJECT DETECTION TESTS")
    print(bar)
    all_passed = True

    # ── Test 1: model loads ───────────────────────────────────────────────────
    print(f"\n  Loading {MODEL_NAME}...")
    try:
        model = load_model(MODEL_NAME, verbose=True)
        all_passed &= record("Model loads without error", True, MODEL_NAME)
    except Exception as exc:
        record("Model loads without error", False, str(exc))
        print("  Cannot continue without model.")
        return 1

    # ── Test 2: class count ───────────────────────────────────────────────────
    nc = len(model.names)
    ok = nc == 80
    all_passed &= record("COCO model has 80 classes", ok, f"found {nc}")
    print(f"  [INFO]  First 10 classes: {[model.names[i] for i in range(min(10, nc))]}")

    # ── Test 3: detect on a single frame ─────────────────────────────────────
    frame_files = sorted(FRAMES_DIR.glob("synth_*.jpg"))
    if not frame_files:
        record("Frame files exist", False,
               f"No synth_*.jpg found in {FRAMES_DIR}. Run test_milestone1.py first.")
        return 1

    sample_frame_path = frame_files[0]
    sample_frame = cv2.imread(str(sample_frame_path))
    dets = detect_frame(model, sample_frame, CONF_THRESHOLD, IOU_THRESHOLD)
    ok   = isinstance(dets, list)
    all_passed &= record("detect_frame() returns a list", ok,
                          f"{len(dets)} detection(s) on {sample_frame_path.name}")

    # ── Test 4: Detection objects have valid fields ───────────────────────────
    type_errors = []
    for d in dets:
        if not isinstance(d, Detection):
            type_errors.append("not a Detection instance")
        elif not (0.0 <= d.confidence <= 1.0):
            type_errors.append(f"confidence {d.confidence} out of range")
        elif d.x2 <= d.x1 or d.y2 <= d.y1:
            type_errors.append(f"invalid box {d.bbox}")
    ok = len(type_errors) == 0
    all_passed &= record("Detection objects have valid fields", ok,
                          "OK" if ok else "; ".join(type_errors))

    # ── Test 5: annotate_frame does not modify original ───────────────────────
    original_copy = sample_frame.copy()
    annotated     = annotate_frame(sample_frame, dets)
    shape_ok    = annotated.shape == sample_frame.shape
    unmodified  = np.array_equal(sample_frame, original_copy)
    ok = shape_ok and unmodified
    all_passed &= record("annotate_frame() same shape, original unchanged", ok,
                          f"shape={annotated.shape}, unmodified={unmodified}")

    # ── Test 6: run detection on all frames; save annotated images ────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n  Running detection on {len(frame_files)} frames...")

    class_counter: Counter = Counter()
    conf_values: list[float] = []
    frames_with_zero = 0
    saved_annotated: list[Path] = []

    for fp in frame_files:
        frame = cv2.imread(str(fp))
        if frame is None:
            continue
        frame_dets = detect_frame(model, frame, CONF_THRESHOLD, IOU_THRESHOLD)
        ann        = annotate_frame(frame, frame_dets)

        out_path = OUT_DIR / f"det_{fp.stem}.jpg"
        cv2.imwrite(str(out_path), ann, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved_annotated.append(out_path)

        for d in frame_dets:
            class_counter[d.class_name] += 1
            conf_values.append(d.confidence)
        if len(frame_dets) == 0:
            frames_with_zero += 1

    total_detections = sum(class_counter.values())
    ok = len(saved_annotated) == len(frame_files)
    all_passed &= record("Annotated image saved for every input frame", ok,
                          f"{len(saved_annotated)}/{len(frame_files)}")

    # ── Test 7: annotated images are valid ────────────────────────────────────
    bad = sum(1 for p in saved_annotated if cv2.imread(str(p)) is None)
    ok  = bad == 0
    all_passed &= record("All annotated images are readable", ok,
                          f"{bad} unreadable" if not ok else "")

    # ── Detection summary ─────────────────────────────────────────────────────
    print(f"\n{bar}")
    print("  DETECTION SUMMARY")
    print(bar)
    print(f"  Frames processed    : {len(frame_files)}")
    print(f"  Total detections    : {total_detections}")
    print(f"  Frames with 0 dets  : {frames_with_zero} / {len(frame_files)}")
    if conf_values:
        print(f"  Confidence  min     : {min(conf_values):.3f}")
        print(f"  Confidence  max     : {max(conf_values):.3f}")
        print(f"  Confidence  mean    : {sum(conf_values)/len(conf_values):.3f}")
    if class_counter:
        print(f"  Classes detected    :")
        for cls, cnt in class_counter.most_common():
            print(f"    {cls:<20} {cnt:>4} time(s)")
    else:
        print("  Classes detected    : (none)")

    # ── Limitation notes ─────────────────────────────────────────────────────
    print(f"\n{bar}")
    print("  LIMITATION NOTES (IMPORTANT)")
    print(bar)
    notes = [
        "The synthetic video contains plain coloured rectangles, NOT real objects.",
        "YOLOv8n was trained on real COCO photographs. Low/zero detections on",
        "  synthetic rectangles are EXPECTED and do NOT indicate a code bug.",
        "Detection performance on real desk footage will differ significantly.",
        "COCO supports 80 classes; some office items (sticky notes, ID cards)",
        "  are not in COCO and will never be detected by this pretrained model.",
        "Detection alone does NOT identify object state changes or security events.",
        "  Event classification is handled in Milestone 5.",
    ]
    for note in notes:
        print(f"  {NOTE_TAG}  {note}")
    log["limitation_notes"] = notes

    # ── Generate annotated grid ───────────────────────────────────────────────
    step = max(1, len(saved_annotated) // 10)
    grid_selection = saved_annotated[::step][:10]
    print(f"\n  Building {len(grid_selection)}-frame annotated grid...")
    make_grid(grid_selection, GRID_PATH, cols=5, thumb_w=320)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{bar}")
    passed = sum(1 for t in log["tests"] if t["passed"])
    total  = len(log["tests"])
    tag    = PASS_TAG if all_passed else FAIL_TAG
    print(f"  {tag}  {passed}/{total} tests passed - Milestone 2 {'complete' if all_passed else 'INCOMPLETE'}.")
    print(bar)

    # Save JSON log
    log["detection_summary"] = {
        "frames_processed":   len(frame_files),
        "total_detections":   total_detections,
        "frames_with_zero":   frames_with_zero,
        "class_counts":       dict(class_counter),
        "conf_min":   round(min(conf_values),  3) if conf_values else None,
        "conf_max":   round(max(conf_values),  3) if conf_values else None,
        "conf_mean":  round(sum(conf_values)/len(conf_values), 3) if conf_values else None,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"\n  [LOG]   JSON log -> {LOG_PATH.resolve()}")
    print(f"  [DIR]   Annotated frames -> {OUT_DIR.resolve()}")
    print(f"  [GRID]  {GRID_PATH.name}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
