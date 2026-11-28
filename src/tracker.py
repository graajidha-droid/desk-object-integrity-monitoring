"""
Milestone 3 — explainable IoU tracker.

Matches boxes across frames with greedy IoU (same class if class_aware).
This is NOT ByteTrack/BoT-SORT. It is a beginner-friendly baseline.

Input boxes may come from YOLO or from labelled ground-truth. The Track.source
field records which. Ground-truth boxes must never be described as YOLO output.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import cv2
import numpy as np


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_of(item) -> tuple[int, int, int, int]:
    if hasattr(item, "bbox"):
        return item.bbox
    if hasattr(item, "x1"):
        return (int(item.x1), int(item.y1), int(item.x2), int(item.y2))
    return (int(item["x1"]), int(item["y1"]), int(item["x2"]), int(item["y2"]))


def _class_of(item) -> str:
    if hasattr(item, "class_name"):
        return str(item.class_name)
    return str(item.get("class_name", "unknown"))


def _name_of(item) -> str:
    if hasattr(item, "name"):
        return str(item.name)
    if hasattr(item, "class_name"):
        return str(item.class_name)
    return str(item.get("name", item.get("class_name", "unknown")))


@dataclass
class Track:
    track_id: int
    class_name: str
    name: str
    x1: int
    y1: int
    x2: int
    y2: int
    source: str
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    kind: str = "object"

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def centre(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def to_dict(self) -> dict:
        return asdict(self)


class IoUTracker:
    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 20,
        min_hits: int = 1,
        class_aware: bool = True,
        source: str = "unknown",
        recovery_distance: float | dict[str, float] = 0,
    ):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.class_aware = class_aware
        self.source = source
        self.recovery_distance = recovery_distance
        self._next_id = 1
        self.tracks: list[Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self.tracks = []

    def update(self, detections: Iterable, frame_index: int = 0) -> list[Track]:
        dets = list(detections)
        for t in self.tracks:
            t.age += 1
            t.time_since_update += 1

        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            recovery = (self.recovery_distance.get(tr.class_name, 0)
                        if isinstance(self.recovery_distance, dict) else self.recovery_distance)
            for di, det in enumerate(dets):
                if self.class_aware and _class_of(det) != tr.class_name:
                    continue
                score = iou(tr.bbox, _box_of(det))
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
                elif recovery:
                    x1, y1, x2, y2 = _box_of(det)
                    cx, cy = tr.centre
                    distance = ((cx - (x1 + x2) / 2) ** 2 + (cy - (y1 + y2) / 2) ** 2) ** 0.5
                    area = max(1, (x2 - x1) * (y2 - y1))
                    old_area = max(1, (tr.x2 - tr.x1) * (tr.y2 - tr.y1))
                    if distance < recovery and 0.5 <= area / old_area <= 2:
                        # Let any valid overlap match win before centre recovery.
                        pairs.append((-distance / recovery, ti, di))
        pairs.sort(reverse=True)

        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            det = dets[di]
            x1, y1, x2, y2 = _box_of(det)
            tr = self.tracks[ti]
            tr.x1, tr.y1, tr.x2, tr.y2 = x1, y1, x2, y2
            tr.hits += 1
            tr.time_since_update = 0
            tr.kind = getattr(det, "kind", getattr(tr, "kind", "object"))
            if hasattr(det, "name"):
                tr.name = det.name

        for di, det in enumerate(dets):
            if di in used_d:
                continue
            x1, y1, x2, y2 = _box_of(det)
            kind = getattr(det, "kind", "object")
            self.tracks.append(Track(
                track_id=self._next_id,
                class_name=_class_of(det),
                name=_name_of(det),
                x1=x1, y1=y1, x2=x2, y2=y2,
                source=self.source,
                kind=kind,
            ))
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        live = [t for t in self.tracks if t.time_since_update == 0 and t.hits >= self.min_hits]
        return live


def annotate_tracks(
    frame: np.ndarray,
    tracks: list[Track],
    source_note: str = "TRACK SOURCE: labelled ground-truth boxes (NOT YOLO)",
) -> np.ndarray:
    out = frame.copy()
    for t in tracks:
        colour = (0, 180, 0) if t.kind == "object" else (0, 128, 255)
        cv2.rectangle(out, (t.x1, t.y1), (t.x2, t.y2), colour, 2)
        label = f"ID{t.track_id} {t.name}"
        cv2.putText(out, label, (t.x1, max(16, t.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    cv2.putText(out, source_note, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.putText(out, f"Live tracks: {len(tracks)}", (8, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    return out
