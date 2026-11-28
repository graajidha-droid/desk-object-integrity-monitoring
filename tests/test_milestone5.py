"""Milestone 5 — event logic on the scripted synthetic scenario (GT boxes)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import load_config
from src.desk_roi import roi_from_config
from src.event_logic import EventMonitor
from src.inventory import build_baseline
from src.synthetic_gt import iter_scenario_gt
from src.tracker import IoUTracker
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone5_results.json"


def main() -> int:
    log = {"milestone": 5}
    print("\n  MILESTONE 5 - OBJECT STATE EVENTS (synthetic GT)")
    ok = True
    cfg = load_config()
    roi = roi_from_config(cfg)
    tracker = IoUTracker(source="ground_truth")
    baseline_n = cfg["inventory"]["baseline_frames"]
    base, monitor, events = [], None, []
    for fi, boxes in iter_scenario_gt():
        live = tracker.update(boxes, fi)
        if fi < baseline_n:
            base.append(live)
            continue
        if monitor is None:
            monitor = EventMonitor(
                build_baseline(base, roi, "ground_truth"), roi,
                move_px=cfg["inventory"]["move_px"],
                temporarily_absent_frames=cfg["events"]["temporarily_absent_frames"],
                possible_removal_frames=cfg["events"]["possible_removal_frames"],
            )
        events.extend(monitor.update(fi, live))
    types = {e.event_type for e in events}
    names = {(e.object_name, e.event_type) for e in events}
    ok &= record(log, "Moved stapler detected", ("Stapler", "moved") in names, str(names))
    ok &= record(log, "Phone temporarily_absent detected", ("Phone", "temporarily_absent") in names)
    ok &= record(log, "Phone possible_removal detected", ("Phone", "possible_removal") in names)
    ok &= record(log, "Events are labelled not as theft",
                 all("theft" not in e.event_type for e in events), str(types))
    log["events"] = [e.to_dict() for e in events]
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
