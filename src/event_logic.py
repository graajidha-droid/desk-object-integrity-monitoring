"""
Milestone 5 — compare live tracks with the baseline inventory.

Event labels are candidate system outputs for human review.
A missing object is NOT automatically theft.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from src.desk_roi import DeskROI
from src.inventory import Inventory
from src.tracker import Track


@dataclass
class Event:
    frame_index: int
    desk_id: str
    object_class: str
    object_name: str
    event_type: str
    track_id: Optional[int]
    event_confidence: float
    note: str
    evidence_cx: int = 0
    evidence_cy: int = 0
    person_track_id: Optional[int] = None
    attribution_confidence: float = 0.0
    attribution_label: str = "uncertain"

    def to_dict(self) -> dict:
        return asdict(self)


def _dist(ax, ay, bx, by) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


class EventMonitor:
    def __init__(
        self,
        inventory: Inventory,
        roi: DeskROI,
        move_px: float = 80,
        temporarily_absent_frames: int = 25,
        possible_removal_frames: int = 50,
        movement_samples: int = 1,
        removal_frames_by_class: dict[str, int] | None = None,
    ):
        self.inventory = inventory
        self.roi = roi
        self.move_px = move_px
        self.temp_absent = temporarily_absent_frames
        self.removal_frames = possible_removal_frames
        self.removal_frames_by_class = removal_frames_by_class or {}
        self.movement_samples = movement_samples
        self.move_streak: dict[str, int] = {}
        self.missing_streak: dict[str, int] = {i.name: 0 for i in inventory.items}
        self.emitted: set[tuple[str, str]] = set()
        self.last_pos: dict[str, tuple[int, int]] = {i.name: (i.cx, i.cy) for i in inventory.items}

    def update(self, frame_index: int, tracks: list[Track]) -> list[Event]:
        events: list[Event] = []
        objects = [t for t in tracks if t.kind != "person" and self.roi.contains_centre(t)]
        present = {t.name: t for t in objects}

        for item in self.inventory.items:
            tr = present.get(item.name)
            if tr is None:
                self.missing_streak[item.name] = self.missing_streak.get(item.name, 0) + 1
                self.move_streak[item.name] = 0
                streak = self.missing_streak[item.name]
                lx, ly = self.last_pos.get(item.name, (item.cx, item.cy))
                if streak == self.temp_absent:
                    events.append(self._event(
                        frame_index, item, "temporarily_absent", None, 0.6,
                        f"Not observed for {streak} frames (may be occlusion).",
                        lx, ly,
                    ))
                if streak == self.removal_frames_by_class.get(item.class_name, self.removal_frames):
                    events.append(self._event(
                        frame_index, item, "possible_removal", None, 0.7,
                        f"Not observed for {streak} frames. Review evidence; not proof of theft.",
                        lx, ly,
                    ))
                continue

            prior_gap = self.missing_streak[item.name]
            self.missing_streak[item.name] = 0
            cx, cy = tr.centre
            d = _dist(cx, cy, item.cx, item.cy)
            key = (item.name, "moved")
            self.move_streak[item.name] = self.move_streak.get(item.name, 0) + 1 if d >= self.move_px else 0
            if self.move_streak[item.name] >= self.movement_samples and key not in self.emitted:
                self.emitted.add(key)
                events.append(self._event(
                    frame_index, item, "moved", tr.track_id, min(0.95, 0.5 + d / 400),
                    f"Centre moved {d:.0f}px from baseline (threshold {self.move_px}px).",
                    cx, cy,
                ))

            if prior_gap >= self.temp_absent:
                events.append(self._event(
                    frame_index, item, "returned", tr.track_id, 0.7,
                    "Object reappeared after an absence window.",
                    cx, cy,
                ))

            self.last_pos[item.name] = (cx, cy)

        baseline_names = {i.name for i in self.inventory.items}
        for tr in objects:
            if tr.name not in baseline_names:
                key = (tr.name, "unusual")
                if key not in self.emitted:
                    self.emitted.add(key)
                    cx, cy = tr.centre
                    events.append(Event(
                        frame_index=frame_index,
                        desk_id=self.roi.desk_id,
                        object_class=tr.class_name,
                        object_name=tr.name,
                        event_type="unusual",
                        track_id=tr.track_id,
                        event_confidence=0.55,
                        note="Present in ROI but not in baseline inventory.",
                        evidence_cx=cx, evidence_cy=cy,
                    ))

        for e in events:
            self.emitted.add((e.object_name, e.event_type))
        return events

    def _event(self, frame_index, item, etype, track_id, conf, note, cx, cy) -> Event:
        return Event(
            frame_index=frame_index,
            desk_id=self.roi.desk_id,
            object_class=item.class_name,
            object_name=item.name,
            event_type=etype,
            track_id=track_id,
            event_confidence=conf,
            note=note,
            evidence_cx=int(cx),
            evidence_cy=int(cy),
        )
