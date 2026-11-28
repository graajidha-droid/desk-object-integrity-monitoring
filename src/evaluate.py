"""
Milestone 9 — metrics that can actually be computed from synthetic GT.

Does not invent mAP on real CCTV. YOLO-on-synthetic detection count is reported
separately from tracker-on-GT identity metrics.
"""

from __future__ import annotations

from collections import defaultdict

from src.synthetic_gt import SCRIPT_EVENTS, iter_scenario_gt
from src.tracker import IoUTracker, iou


def tracking_id_consistency(scene: str = "scenario") -> dict:
    """
    Feed GT boxes to the IoU tracker. Measure whether each GT object keeps
    one track ID while continuously visible. This evaluates the tracker given
    perfect boxes, not YOLO.
    """
    iterator = iter_scenario_gt() if scene == "scenario" else None
    if iterator is None:
        from src.synthetic_gt import iter_original_gt
        iterator = iter_original_gt()

    tracker = IoUTracker(source="ground_truth")
    gt_to_ids: dict[str, list[int]] = defaultdict(list)
    n_frames = 0
    n_pairs = 0
    for fi, boxes in iterator:
        n_frames += 1
        live = tracker.update(boxes, fi)
        by_name = {t.name: t.track_id for t in live}
        for b in boxes:
            if b.name in by_name:
                gt_to_ids[b.name].append(by_name[b.name])
                n_pairs += 1

    switches = 0
    stable = {}
    for name, ids in gt_to_ids.items():
        sw = sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        switches += sw
        stable[name] = {
            "observations": len(ids),
            "unique_ids": len(set(ids)),
            "id_switches": sw,
        }

    return {
        "data": "synthetic_ground_truth_boxes",
        "not_yolo": True,
        "frames": n_frames,
        "matched_observations": n_pairs,
        "total_id_switches": switches,
        "per_object": stable,
    }


def event_match(predicted: list[dict], window: int = 60) -> dict:
    """Match predicted events to scripted synthetic events by name+type within a frame window."""
    pred = list(predicted)
    tp = 0
    used = set()
    details = []
    for g in SCRIPT_EVENTS:
        found = None
        for i, p in enumerate(pred):
            if i in used:
                continue
            if p.get("object_name") != g["object_name"]:
                continue
            if p.get("event_type") != g["event_type"]:
                continue
            if abs(int(p.get("frame_index", -999)) - int(g["frame"])) <= window:
                found = i
                break
        if found is not None:
            used.add(found)
            tp += 1
            details.append({"gt": g["event_id"], "matched": True})
        else:
            details.append({"gt": g["event_id"], "matched": False, "expected": g})
    fp = len(pred) - len(used)
    fn = len(SCRIPT_EVENTS) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "data": "synthetic_scripted_events",
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1": round(f1, 3),
        "details": details,
        "note": "Metrics are for the synthetic scenario only. Not real-world performance.",
    }


def mean_iou_gt_vs_track() -> dict:
    tracker = IoUTracker(source="ground_truth")
    ious = []
    for fi, boxes in iter_scenario_gt():
        live = tracker.update(boxes, fi)
        for b in boxes:
            best = 0.0
            for t in live:
                if t.name == b.name:
                    best = max(best, iou(t.bbox, (b.x1, b.y1, b.x2, b.y2)))
            if best > 0:
                ious.append(best)
    return {
        "mean_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "n": len(ious),
        "data": "synthetic_ground_truth_boxes",
    }
