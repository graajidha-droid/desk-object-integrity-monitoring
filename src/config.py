"""Load project JSON config. Falls back to built-in defaults if the file is missing."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"


def load_config(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.is_file():
        return {
            "desk_roi": {"desk_id": "desk_1", "x1": 0, "y1": 60, "x2": 960, "y2": 540},
            "tracker": {"iou_threshold": 0.3, "max_age": 20, "min_hits": 1, "class_aware": True},
            "inventory": {"baseline_frames": 50, "move_px": 80},
            "events": {"temporarily_absent_frames": 25, "possible_removal_frames": 50},
            "association": {"proximity_px": 140, "temporal_window_frames": 40},
            "heatmap": {"blur_ksize": 51, "blur_sigma": 12},
            "video": {"width": 960, "height": 540, "fps": 25},
        }
    return json.loads(p.read_text(encoding="utf-8"))
