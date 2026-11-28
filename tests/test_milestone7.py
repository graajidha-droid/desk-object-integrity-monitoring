"""Milestone 7 — heatmap files from GT centres."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.heatmap import accumulate, render_heatmap, save_heatmap
from src.synthetic_gt import iter_scenario_gt
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone7_results.json"
OBJ = ROOT / "outputs" / "heatmaps" / "unit_object_heatmap.jpg"
PER = ROOT / "outputs" / "heatmaps" / "unit_person_heatmap.jpg"


def main() -> int:
    log = {"milestone": 7}
    print("\n  MILESTONE 7 - SPATIAL HEATMAPS")
    ok = True
    oc, pc = [], []
    bg = np.full((540, 960, 3), (200, 210, 220), dtype=np.uint8)
    for _, boxes in iter_scenario_gt():
        for b in boxes:
            (pc if b.kind == "person" else oc).append(b.centre())
    ho = save_heatmap(render_heatmap(accumulate(oc, 540, 960), bg), OBJ)
    hp = save_heatmap(render_heatmap(accumulate(pc, 540, 960), bg), PER)
    img = cv2.imread(str(ho))
    ok &= record(log, "Object heatmap readable", img is not None and img.shape[1] == 960)
    ok &= record(log, "Person heatmap saved", Path(hp).is_file())
    ok &= record(log, "Object centres were accumulated", len(oc) > 1000, f"n={len(oc)}")
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
