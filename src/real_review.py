"""Desk-relative measurements and conservative detection filtering for real video."""

from collections import defaultdict
from dataclasses import replace
from math import hypot
from statistics import median

import cv2
import numpy as np

from src.inventory import Inventory, InventoryItem
from src.detector import Detection
from src.tracker import iou


class DeskRegistration:
    """Match static image features to the initial view and estimate translation."""

    def __init__(self, frame, anchor_regions):
        self.reference = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(self.reference)
        for x1, y1, x2, y2 in anchor_regions:
            mask[y1:y2, x1:x2] = 255
        self.points = cv2.goodFeaturesToTrack(self.reference, 250, 0.015, 6, mask=mask)
        self.offset = np.zeros(2)

    def update(self, frame):
        if self.points is None:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current, status, _ = cv2.calcOpticalFlowPyrLK(
            self.reference, gray, self.points, None, winSize=(31, 31), maxLevel=4
        )
        if current is None:
            return False
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.reference, current, None, winSize=(31, 31), maxLevel=4
        )
        if back is None:
            return False
        valid = (status.ravel() == 1) & (reverse_status.ravel() == 1)
        valid &= np.linalg.norm((back - self.points).reshape(-1, 2), axis=1) < 1.5
        shifts = (current - self.points).reshape(-1, 2)[valid]
        if len(shifts) < 8:
            return False
        centre = np.median(shifts, axis=0)
        inliers = shifts[np.linalg.norm(shifts - centre, axis=1) < 6]
        if len(inliers) < max(8, len(shifts) * 0.5):
            return False
        self.offset = np.median(inliers, axis=0)
        return True


def translate_box(box, dx, dy):
    return replace(box, x1=round(box.x1 + dx), y1=round(box.y1 + dy),
                   x2=round(box.x2 + dx), y2=round(box.y2 + dy))


def dark_rectangle(frame, offset, rule):
    """Locate a calibrated dark rectangular item on a contrasting desk."""
    dx, dy = offset
    x1, y1, x2, y2 = rule["region"]
    left, top = max(0, round(x1 + dx)), max(0, round(y1 + dy))
    right, bottom = min(frame.shape[1], round(x2 + dx)), min(frame.shape[0], round(y2 + dy))
    if right <= left or bottom <= top:
        return None
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    candidates = []
    for threshold in rule["thresholds"]:
        mask = cv2.inRange(gray, 0, threshold)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if (x == 0 or y == 0 or x + width == gray.shape[1] or y + height == gray.shape[0]
                    or not 57 <= width <= 105 or not 19 <= height <= 47
                    or not 1.7 <= width / height <= 4):
                continue
            fill = cv2.contourArea(contour) / (width * height)
            if fill >= 0.72:
                candidates.append(Detection(67, "cell phone", fill, left + x, top + y,
                                            left + x + width, top + y + height))
    return max(candidates, key=lambda det: det.confidence, default=None)


def filter_detections(detections, roi, rules):
    """Filter by desk profile, then suppress overlapping alternative labels."""
    accepted = []
    for det in sorted(detections, key=lambda item: -item.confidence):
        rule = rules.get(det.class_name)
        if not rule or det.confidence < rule["confidence"]:
            continue
        if not rule["min_width"] <= det.width <= rule["max_width"]:
            continue
        if det.height > rule["max_height"]:
            continue
        if det.class_name != "person" and not roi.contains_centre(det):
            continue
        if any(iou(det.bbox, other.bbox) >= 0.65 for other in accepted):
            continue
        accepted.append(det)
    return accepted


def repeated_baseline(observations, roi, min_fraction):
    """Use median boxes for tracks observed in enough registered baseline samples."""
    by_id = defaultdict(list)
    for tracks in observations:
        for track in tracks:
            if track.kind != "person" and roi.contains_centre(track):
                by_id[track.track_id].append(track)
    inventory = Inventory(roi.desk_id, built_from_frames=len(observations), source="yolo")
    for track_id, tracks in by_id.items():
        if len(tracks) < len(observations) * min_fraction:
            continue
        bbox = tuple(round(median(edges)) for edges in zip(*(t.bbox for t in tracks)))
        x1, y1, x2, y2 = bbox
        track = tracks[-1]
        inventory.items.append(InventoryItem(track.class_name, track.name, track_id,
                                             (x1 + x2) // 2, (y1 + y2) // 2, bbox, roi.desk_id))
    return inventory


def nearby_person(event, history, expected_sample, radius, time_radius):
    """Record a nearby candidate only when one track passes both gates."""
    if event.event_type not in {"moved", "temporarily_absent", "possible_removal"}:
        return
    distances = {}
    for sample, person in history:
        if abs(sample - expected_sample) > time_radius:
            continue
        x, y = event.evidence_cx, event.evidence_cy
        distance = hypot(max(person.x1 - x, x - person.x2, 0),
                         max(person.y1 - y, y - person.y2, 0))
        if distance <= radius:
            distances[person.track_id] = min(distance, distances.get(person.track_id, radius))
    if len(distances) == 1:
        event.person_track_id, distance = next(iter(distances.items()))
        event.attribution_label = "nearby_candidate"
        event.note += f" One person track was within {distance:.0f}px of the evidence point."
    else:
        event.note += f" {len(distances)} nearby person tracks in the interaction window."
