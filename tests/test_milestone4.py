"""Milestone 4 — desk ROI and baseline inventory from GT tracks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import load_config
from src.desk_roi import roi_from_config
from src.inventory import build_baseline
from src.synthetic_gt import iter_scenario_gt
from src.tracker import IoUTracker
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone4_results.json"
INV = ROOT / "outputs" / "logs" / "baseline_inventory_gt_scenario.json"


def main() -> int:
    log = {"milestone": 4}
    print("\n  MILESTONE 4 - DESK ROI AND BASELINE INVENTORY")
    ok = True
    cfg = load_config()
    roi = roi_from_config(cfg)
    ok &= record(log, "ROI loads from config", roi.desk_id == "desk_1")
    ok &= record(log, "Point on desk is inside ROI", roi.contains(100, 100))
    ok &= record(log, "Point above desk edge is outside ROI", not roi.contains(100, 10))

    tracker = IoUTracker(source="ground_truth")
    baseline_n = cfg["inventory"]["baseline_frames"]
    frames = []
    for fi, boxes in iter_scenario_gt():
        frames.append(tracker.update(boxes, fi))
        if fi + 1 >= baseline_n:
            break
    inv = build_baseline(frames, roi, source="ground_truth")
    names = sorted(i.name for i in inv.items)
    ok &= record(log, "Baseline has 5 desk objects", len(inv.items) == 5, str(names))
    INV.parent.mkdir(parents=True, exist_ok=True)
    INV.write_text(json.dumps(inv.to_dict(), indent=2), encoding="utf-8")
    ok &= record(log, "Inventory JSON saved", INV.is_file())
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
