"""Milestone 3 — IoU tracker on labelled GT boxes (NOT YOLO)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.synthetic_gt import iter_original_gt
from src.tracker import IoUTracker, annotate_tracks
from tests._helpers import ROOT, make_grid, record, save_log

OUT = ROOT / "outputs" / "frames" / "tracks_gt_original"
GRID = ROOT / "outputs" / "frames" / "milestone3_track_grid.jpg"
LOG = ROOT / "outputs" / "logs" / "milestone3_results.json"
FRAMES = ROOT / "outputs" / "frames"


def main() -> int:
    log = {"milestone": 3, "note": "Tracker input = synthetic GT boxes, not YOLO."}
    print("\n  MILESTONE 3 - TRACKING (ground-truth boxes)")
    all_ok = True
    tracker = IoUTracker(source="ground_truth")
    OUT.mkdir(parents=True, exist_ok=True)

    id_hist = {}
    saved = []
    n_live = 0
    for fi, boxes in iter_original_gt():
        live = tracker.update(boxes, fi)
        n_live = max(n_live, len(live))
        for t in live:
            id_hist.setdefault(t.name, set()).add(t.track_id)
        if fi % 25 == 0:
            img = cv2.imread(str(FRAMES / f"synth_{fi:06d}.jpg"))
            if img is None:
                img = np.full((540, 960, 3), (200, 210, 220), dtype=np.uint8)
            vis = annotate_tracks(img, live)
            p = OUT / f"track_{fi:06d}.jpg"
            cv2.imwrite(str(p), vis)
            saved.append(p)

    all_ok &= record(log, "Tracker produced live tracks", n_live >= 5, f"max_live={n_live}")
    switches = sum(len(s) - 1 for s in id_hist.values())
    all_ok &= record(log, "GT objects keep a stable ID (slow motion)", switches == 0,
                     f"extra_ids={switches} per_object={[ (k,len(v)) for k,v in id_hist.items() ]}")
    all_ok &= record(log, "Track visualisations saved", len(saved) >= 10, f"{len(saved)} files")
    make_grid(saved[:10], GRID, cols=5)
    all_ok &= record(log, "Contact sheet written", GRID.is_file(), str(GRID))
    log["id_hist"] = {k: sorted(v) for k, v in id_hist.items()}
    save_log(log, LOG)
    print(f"  [LOG] {LOG}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
