"""
Ground-truth boxes for synthetic clips.

These boxes are GENERATED from the same geometry as the video renderer.
They are NOT YOLO predictions. Downstream code must keep source="ground_truth".
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterator

# Must stay in lockstep with data/raw/generate_synthetic_video.py
WIDTH, HEIGHT, FPS = 960, 540, 25
ORIGINAL_FRAMES = 500

ORIGINAL_OBJECTS = [
    {"name": "Laptop", "class_name": "laptop", "colour": (50, 50, 180),
     "x": 150, "y": 120, "w": 200, "h": 130, "vx": 0.10, "vy": 0.04},
    {"name": "Notebook", "class_name": "book", "colour": (30, 140, 30),
     "x": 420, "y": 200, "w": 120, "h": 160, "vx": -0.08, "vy": 0.06},
    {"name": "Coffee cup", "class_name": "cup", "colour": (20, 100, 200),
     "x": 660, "y": 150, "w": 70, "h": 90, "vx": 0.06, "vy": -0.05},
    {"name": "Stapler", "class_name": "stapler", "colour": (180, 30, 30),
     "x": 300, "y": 360, "w": 100, "h": 50, "vx": -0.05, "vy": -0.03},
    {"name": "Phone", "class_name": "cell phone", "colour": (150, 50, 150),
     "x": 560, "y": 340, "w": 65, "h": 120, "vx": 0.07, "vy": 0.05},
]


@dataclass
class GTBox:
    gt_id: str
    name: str
    class_name: str
    x1: int
    y1: int
    x2: int
    y2: int
    kind: str = "object"  # object | person

    def centre(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def to_dict(self) -> dict:
        return {
            "gt_id": self.gt_id,
            "name": self.name,
            "class_name": self.class_name,
            "x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2,
            "kind": self.kind,
            "source": "ground_truth",
        }


def _init_objects(spec: list[dict]) -> list[dict]:
    objs = deepcopy(spec)
    for o in objs:
        o["fx"] = float(o["x"])
        o["fy"] = float(o["y"])
        o.setdefault("visible", True)
    return objs


def _step_object(obj: dict) -> None:
    obj["fx"] += obj["vx"]
    obj["fy"] += obj["vy"]
    if obj["fx"] < 20 or obj["fx"] + obj["w"] > WIDTH - 20:
        obj["vx"] *= -1
    if obj["fy"] < 70 or obj["fy"] + obj["h"] > HEIGHT - 20:
        obj["vy"] *= -1


def _box_from_obj(obj: dict, kind: str = "object") -> GTBox:
    x, y = int(obj["fx"]), int(obj["fy"])
    return GTBox(
        gt_id=obj["name"],
        name=obj["name"],
        class_name=obj["class_name"],
        x1=x, y1=y, x2=x + obj["w"], y2=y + obj["h"],
        kind=kind,
    )


def iter_original_gt(n_frames: int = ORIGINAL_FRAMES) -> Iterator[tuple[int, list[GTBox]]]:
    """Replay boxes that match synthetic_desk_test.mp4."""
    objs = _init_objects(ORIGINAL_OBJECTS)
    for i in range(n_frames):
        for obj in objs:
            _step_object(obj)
        yield i, [_box_from_obj(o) for o in objs]


def iter_scenario_gt(n_frames: int = ORIGINAL_FRAMES) -> Iterator[tuple[int, list[GTBox]]]:
    """
    Scenario clip with scripted events (see generate_synthetic_scenario.py):

    - Stapler teleports +180 px in x at frame 200 (moved, no person nearby).
    - Phone hidden from frame 250 onward (possible removal).
    - One person approaches the phone area around frames 210–280.
    - Two extra people appear near the stapler at frames 430–470 (ambiguous).
    """
    objs = _init_objects(ORIGINAL_OBJECTS)
    for i in range(n_frames):
        for obj in objs:
            _step_object(obj)

        if i == 200:
            stapler = next(o for o in objs if o["name"] == "Stapler")
            stapler["fx"] = min(stapler["fx"] + 180.0, WIDTH - stapler["w"] - 25)

        boxes: list[GTBox] = []
        for o in objs:
            if o["name"] == "Phone" and i >= 250:
                continue
            boxes.append(_box_from_obj(o))

        if 180 <= i <= 300:
            # Person A arrives near the phone by frame 250, then stays briefly.
            t = min(1.0, (i - 180) / 70.0)
            px = int(100 + t * 460)
            py = int(250 + t * 100)
            boxes.append(GTBox("PersonA", "Person A", "person",
                               px, py, px + 50, py + 140, kind="person"))

        if 430 <= i <= 470:
            boxes.append(GTBox("PersonB", "Person B", "person",
                               420, 300, 470, 450, kind="person"))
            boxes.append(GTBox("PersonC", "Person C", "person",
                               500, 300, 550, 450, kind="person"))

        yield i, boxes


SCRIPT_EVENTS = [
    {
        "event_id": "E1",
        "frame": 200,
        "object_class": "stapler",
        "object_name": "Stapler",
        "event_type": "moved",
        "person_expected": "uncertain",
        "note": "Stapler teleports; no person nearby.",
    },
    {
        "event_id": "E2a",
        "frame": 275,
        "object_class": "cell phone",
        "object_name": "Phone",
        "event_type": "temporarily_absent",
        "person_expected": "PersonA",
        "note": "Phone hidden; first absence threshold (25 frames after frame 250).",
    },
    {
        "event_id": "E2",
        "frame": 300,
        "object_class": "cell phone",
        "object_name": "Phone",
        "event_type": "possible_removal",
        "person_expected": "PersonA",
        "note": "Phone still hidden after 50 frames. Not proof of theft.",
    },
]
