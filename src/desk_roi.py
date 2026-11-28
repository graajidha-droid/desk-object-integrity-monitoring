"""Milestone 4 — axis-aligned desk region of interest."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DeskROI:
    desk_id: str
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def contains_centre(self, box) -> bool:
        if hasattr(box, "centre"):
            cx, cy = box.centre
        else:
            cx = (int(box["x1"]) + int(box["x2"])) // 2
            cy = (int(box["y1"]) + int(box["y2"])) // 2
        return self.contains(cx, cy)

    def draw(self, frame, colour=(40, 40, 180), thickness=2):
        import cv2
        out = frame.copy()
        cv2.rectangle(out, (self.x1, self.y1), (self.x2, self.y2), colour, thickness)
        cv2.putText(out, f"ROI {self.desk_id}", (self.x1 + 8, self.y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        return out

    def to_dict(self) -> dict:
        return {"desk_id": self.desk_id, "x1": self.x1, "y1": self.y1,
                "x2": self.x2, "y2": self.y2}


def roi_from_config(cfg: dict) -> DeskROI:
    r = cfg["desk_roi"]
    return DeskROI(r["desk_id"], int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
