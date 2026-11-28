"""
src/detector.py  —  Milestone 2: YOLO Object Detection
=======================================================
Provides a clean, modular wrapper around Ultralytics YOLOv8 for the
Office Object Monitoring project.

Design principles
-----------------
- One function = one job. Easy to test each part independently.
- All heavy imports (torch, ultralytics) happen inside functions so other
  modules can import this file without loading the full model.
- No side effects: functions return data; callers decide what to save/display.

Supported operations
--------------------
  load_model(model_name)      -> YOLO model object
  detect_frame(model, frame)  -> list of Detection dicts
  annotate_frame(frame, dets) -> annotated frame (copy, original unchanged)
  detect_video_frames(...)    -> run detection on a list of frame image paths

Limitations (MUST be documented in the paper)
---------------------------------------------
1. The pretrained COCO model recognises 80 object classes. It was trained on
   real photographs, not synthetic coloured rectangles or niche office objects.
2. On synthetic data (coloured boxes), detection rates will be very low — this
   is EXPECTED and does not indicate a bug.
3. This module does NOT track objects across frames (Milestone 3).
4. Detection output does NOT imply theft, removal, or any security event
   (Milestone 5 adds event logic).
5. Confidence thresholds are configurable; lower thresholds increase recall
   but also increase false positives.

Usage
-----
    from src.detector import load_model, detect_frame, annotate_frame

    model = load_model("yolov8n")
    frame = cv2.imread("outputs/frames/synth_000000.jpg")
    detections = detect_frame(model, frame)
    annotated  = annotate_frame(frame, detections)
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# ── Data structure ────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """
    One bounding-box detection result from YOLO.

    Fields
    ------
    class_id    : integer class index (0–79 for COCO)
    class_name  : human-readable label (e.g. "laptop", "person")
    confidence  : float 0.0–1.0; higher = more confident
    x1, y1     : top-left corner of bounding box (pixels)
    x2, y2     : bottom-right corner of bounding box (pixels)
    """
    class_id:   int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Return bounding box as (x1, y1, x2, y2)."""
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def centre(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def to_dict(self) -> dict:
        return asdict(self)


# ── Colour palette ────────────────────────────────────────────────────────────
# 20 visually distinct BGR colours for labelling different classes
_PALETTE = [
    (  0, 114, 189), (217,  83,  25), ( 48, 195,  48), (126,  47, 142),
    (162, 255, 100), (  0, 128, 128), (255, 140,   0), (220,  20,  60),
    ( 70, 130, 180), (255, 215,   0), (127, 255,   0), (255,  20, 147),
    (100, 149, 237), (255, 127,  80), ( 60, 179, 113), (218, 165,  32),
    (135, 206, 235), (255,  99,  71), (144, 238, 144), (199,  21, 133),
]

def _class_colour(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[class_id % len(_PALETTE)]


# ── Core API ──────────────────────────────────────────────────────────────────

def load_model(model_name: str = "yolov8n", verbose: bool = True):
    """
    Load a pretrained Ultralytics YOLO model.

    Parameters
    ----------
    model_name : e.g. "yolov8n", "yolov8s", "yolov8m"
                 The .pt file is downloaded automatically on first use.
    verbose    : if True, print model info to stdout.

    Returns
    -------
    Ultralytics YOLO model object.
    """
    from ultralytics import YOLO  # deferred import

    model_file = model_name if model_name.endswith(".pt") else f"{model_name}.pt"
    if verbose:
        print(f"  [DETECTOR] Loading model: {model_file}  (downloads automatically if not cached)")
    model = YOLO(model_file, verbose=False)
    if verbose:
        nc   = model.model.nc if hasattr(model.model, "nc") else "?"
        print(f"  [DETECTOR] Model ready. Classes: {nc}  Task: {model.task}")
    return model


def detect_frame(
    model,
    frame: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold:  float = 0.45,
    classes: Optional[list[int]] = None,
) -> list[Detection]:
    """
    Run YOLO detection on a single BGR image (numpy array from cv2).

    Parameters
    ----------
    model          : loaded YOLO model (from load_model())
    frame          : H×W×3 numpy array in BGR colour order
    conf_threshold : minimum confidence to keep a detection (default 0.25)
    iou_threshold  : NMS IoU threshold (default 0.45)
    classes        : list of class IDs to restrict to, or None for all

    Returns
    -------
    List of Detection objects (may be empty if nothing detected).
    """
    # Ultralytics converts OpenCV BGR arrays to RGB during preprocessing.
    results = model.predict(
        source  = frame,
        conf    = conf_threshold,
        iou     = iou_threshold,
        classes = classes,
        verbose = False,
        stream  = False,
    )

    detections: list[Detection] = []
    # results is a list; we only pass one image so index [0]
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(
                class_id   = int(box.cls[0]),
                class_name = model.names[int(box.cls[0])],
                confidence = float(box.conf[0]),
                x1 = int(x1), y1 = int(y1),
                x2 = int(x2), y2 = int(y2),
            ))

    return detections


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    show_conf: bool = True,
    line_thickness: int = 2,
    font_scale: float = 0.55,
) -> np.ndarray:
    """
    Draw bounding boxes and labels onto a copy of the frame.

    Parameters
    ----------
    frame          : original BGR frame (not modified in place)
    detections     : list of Detection objects
    show_conf      : if True, append confidence score to label
    line_thickness : pixel width of the bounding box rectangle
    font_scale     : text size

    Returns
    -------
    Annotated BGR image (new array — original is unchanged).
    """
    out = frame.copy()

    for det in detections:
        colour = _class_colour(det.class_id)
        label  = det.class_name
        if show_conf:
            label = f"{label} {det.confidence:.2f}"

        # Draw filled rectangle for label background, then text
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        # Bounding box
        cv2.rectangle(out, (det.x1, det.y1), (det.x2, det.y2),
                      colour, line_thickness)
        # Label background
        label_height = th + baseline + 4
        label_bottom = det.y1 if det.y1 >= label_height else det.y1 + label_height
        label_top = label_bottom - label_height
        cv2.rectangle(out,
                      (det.x1, label_top),
                      (det.x1 + tw + 6, label_bottom),
                      colour, -1)
        # Label text
        cv2.putText(out, label,
                    (det.x1 + 3, label_bottom - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # Stamp detection count in bottom-left
    n = len(detections)
    stamp = f"Detections: {n}"
    cv2.putText(out, stamp, (8, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

    return out


def detect_video_frames(
    model,
    frame_paths: list[Path | str],
    conf_threshold: float = 0.25,
    iou_threshold:  float = 0.45,
    classes: Optional[list[int]] = None,
) -> list[dict]:
    """
    Run detection on a list of saved frame image files.

    Returns a list of dicts, one per frame:
        {
          "frame_path": str,
          "frame_index": int,            # position in frame_paths list
          "num_detections": int,
          "detections": [det.to_dict(), ...]
        }
    """
    results_list = []
    for idx, fp in enumerate(frame_paths):
        fp = Path(fp)
        frame = cv2.imread(str(fp))
        if frame is None:
            print(f"  [WARN] Could not read: {fp}")
            results_list.append({
                "frame_path":     str(fp),
                "frame_index":    idx,
                "num_detections": 0,
                "detections":     [],
                "error":          "Could not read image",
            })
            continue

        dets = detect_frame(model, frame, conf_threshold, iou_threshold, classes)
        results_list.append({
            "frame_path":     str(fp),
            "frame_index":    idx,
            "num_detections": len(dets),
            "detections":     [d.to_dict() for d in dets],
        })

    return results_list


# ── CLI demo ──────────────────────────────────────────────────────────────────

def main():
    """Quick CLI test: detect on one or more image files."""
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: venv\\Scripts\\python.exe src/detector.py <image_or_frame.jpg> [...]")
        sys.exit(1)

    model = load_model("yolov8n")

    for img_path in sys.argv[1:]:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[ERROR] Cannot read: {img_path}")
            continue
        dets  = detect_frame(model, frame)
        out   = annotate_frame(frame, dets)
        out_p = Path(img_path).with_stem(Path(img_path).stem + "_detected")
        cv2.imwrite(str(out_p), out)
        print(f"\n{img_path}")
        print(f"  Detections ({len(dets)}):")
        for d in dets:
            print(f"    {d.class_name:<20} conf={d.confidence:.2f}  box={d.bbox}")
        print(f"  Annotated -> {out_p}")


if __name__ == "__main__":
    main()
