"""
Milestone 4 — baseline desk inventory.

A baseline is the set of object tracks whose centres lie in the desk ROI
during the first N frames. It is a reference snapshot, not ground-truth theft
evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from src.desk_roi import DeskROI
from src.tracker import Track


@dataclass
class InventoryItem:
    class_name: str
    name: str
    track_id: int
    cx: int
    cy: int
    bbox: tuple[int, int, int, int]
    desk_id: str

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d


@dataclass
class Inventory:
    desk_id: str
    items: list[InventoryItem] = field(default_factory=list)
    built_from_frames: int = 0
    source: str = "ground_truth"

    def by_name(self, name: str) -> Optional[InventoryItem]:
        for it in self.items:
            if it.name == name:
                return it
        return None

    def to_dict(self) -> dict:
        return {
            "desk_id": self.desk_id,
            "built_from_frames": self.built_from_frames,
            "source": self.source,
            "items": [i.to_dict() for i in self.items],
        }


def build_baseline(
    frame_tracks: list[list[Track]],
    roi: DeskROI,
    source: str = "ground_truth",
) -> Inventory:
    """Use the last baseline frame's live object tracks inside the ROI."""
    inv = Inventory(desk_id=roi.desk_id, built_from_frames=len(frame_tracks), source=source)
    if not frame_tracks:
        return inv
    last = frame_tracks[-1]
    seen = set()
    for t in last:
        if t.kind == "person":
            continue
        if not roi.contains_centre(t):
            continue
        key = t.name
        if key in seen:
            continue
        seen.add(key)
        cx, cy = t.centre
        inv.items.append(InventoryItem(
            class_name=t.class_name,
            name=t.name,
            track_id=t.track_id,
            cx=cx, cy=cy,
            bbox=t.bbox,
            desk_id=roi.desk_id,
        ))
    return inv
