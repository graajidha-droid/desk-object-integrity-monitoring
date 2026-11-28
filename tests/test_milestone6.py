"""Milestone 6 — person association rules (unit + scenario)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import load_config
from src.desk_roi import roi_from_config
from src.event_logic import Event, EventMonitor
from src.inventory import build_baseline
from src.person_object_association import associate_event
from src.synthetic_gt import iter_scenario_gt
from src.tracker import IoUTracker, Track
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone6_results.json"


def _trk(tid, x, y, name="Person A"):
    return Track(tid, "person", name, x - 20, y - 40, x + 20, y + 40, "ground_truth", kind="person")


def main() -> int:
    log = {"milestone": 6}
    print("\n  MILESTONE 6 - PERSON-OBJECT ASSOCIATION")
    ok = True
    ev = Event(100, "desk_1", "cell phone", "Phone", "possible_removal", None, 0.7, "t", 200, 200)
    none = associate_event(ev, [], proximity_px=140)
    ok &= record(log, "No person -> uncertain", none.attribution_label == "uncertain")

    ev = Event(100, "desk_1", "cell phone", "Phone", "possible_removal", None, 0.7, "t", 200, 200)
    one = associate_event(ev, [(100, _trk(7, 210, 200))], proximity_px=140)
    ok &= record(log, "One nearby person -> track id", one.person_track_id == 7, one.attribution_label)

    ev = Event(100, "desk_1", "stapler", "Stapler", "moved", 1, 0.8, "t", 200, 200)
    two = associate_event(ev, [(100, _trk(2, 200, 200, "B")), (100, _trk(3, 210, 200, "C"))], 140)
    ok &= record(log, "Two nearby people -> uncertain", two.attribution_label == "uncertain")

    cfg = load_config()
    roi = roi_from_config(cfg)
    tracker = IoUTracker(source="ground_truth")
    base, monitor, events = [], None, []
    hist = []
    for fi, boxes in iter_scenario_gt():
        live = tracker.update(boxes, fi)
        hist.extend((fi, t) for t in live if t.kind == "person")
        hist = [(f, t) for f, t in hist if fi - f <= cfg["association"]["temporal_window_frames"]]
        if fi < cfg["inventory"]["baseline_frames"]:
            base.append(live)
            continue
        if monitor is None:
            monitor = EventMonitor(build_baseline(base, roi, "ground_truth"), roi,
                                   cfg["inventory"]["move_px"],
                                   cfg["events"]["temporarily_absent_frames"],
                                   cfg["events"]["possible_removal_frames"])
        for e in monitor.update(fi, live):
            associate_event(e, hist, cfg["association"]["proximity_px"])
            events.append(e)

    phone = [e for e in events if e.object_name == "Phone" and e.event_type == "possible_removal"]
    stapler = [e for e in events if e.object_name == "Stapler" and e.event_type == "moved"]
    ok &= record(log, "Phone removal has a person track nearby",
                 bool(phone) and phone[0].person_track_id is not None,
                 phone[0].attribution_label if phone else "no event")
    ok &= record(log, "Stapler move attribution uncertain (no nearby person)",
                 bool(stapler) and stapler[0].attribution_label == "uncertain",
                 stapler[0].note if stapler else "no event")
    log["events"] = [e.to_dict() for e in events]
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
