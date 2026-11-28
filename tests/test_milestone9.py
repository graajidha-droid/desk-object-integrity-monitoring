"""Milestone 9 — measured metrics on synthetic GT only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import load_config
from src.desk_roi import roi_from_config
from src.evaluate import event_match, mean_iou_gt_vs_track, tracking_id_consistency
from src.event_logic import EventMonitor
from src.inventory import build_baseline
from src.synthetic_gt import iter_scenario_gt
from src.tracker import IoUTracker
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone9_results.json"
TABLE = ROOT / "paper" / "tables" / "measured_synthetic_metrics.json"


def main() -> int:
    log = {"milestone": 9, "scope": "synthetic_gt_only"}
    print("\n  MILESTONE 9 - EVALUATION (synthetic GT)")
    ok = True
    tr = tracking_id_consistency("scenario")
    iou = mean_iou_gt_vs_track()
    ok &= record(log, "Tracking consistency computed", tr["matched_observations"] > 0,
                 f"switches={tr['total_id_switches']}")

    cfg = load_config()
    roi = roi_from_config(cfg)
    tracker = IoUTracker(source="ground_truth")
    base, monitor, events = [], None, []
    for fi, boxes in iter_scenario_gt():
        live = tracker.update(boxes, fi)
        if fi < cfg["inventory"]["baseline_frames"]:
            base.append(live)
            continue
        if monitor is None:
            monitor = EventMonitor(build_baseline(base, roi, "ground_truth"), roi,
                                   cfg["inventory"]["move_px"],
                                   cfg["events"]["temporarily_absent_frames"],
                                   cfg["events"]["possible_removal_frames"])
        events.extend(monitor.update(fi, live))
    evm = event_match([e.to_dict() for e in events], window=60)
    ok &= record(log, "Scripted events have recall > 0", evm["recall"] > 0, json.dumps(
        {k: evm[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}))
    yolo_note = {
        "yolo_on_synth_desk_test_20_frames": 0,
        "source": "outputs/logs/milestone2_results.json",
        "note": "Cannot compute detection mAP: no real annotated CCTV in this repo.",
    }
    payload = {"tracking": tr, "mean_iou": iou, "events": evm, "yolo_synthetic": yolo_note}
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.update(payload)
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
