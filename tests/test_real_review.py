"""Focused cases for desk registration, stable inventory and event attribution."""
import unittest
from dataclasses import replace

import cv2
import numpy as np

from src.desk_roi import DeskROI
from src.detector import Detection
from src.event_logic import Event, EventMonitor
from src.real_review import DeskRegistration, dark_rectangle, filter_detections, nearby_person, repeated_baseline, translate_box
from src.tracker import IoUTracker, Track


class ReviewTests(unittest.TestCase):
    roi = DeskROI("desk", 0, 0, 320, 240)

    def test_registration_uses_static_features(self):
        rng = np.random.default_rng(42)
        texture = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
        frame = cv2.resize(texture, (320, 240), interpolation=cv2.INTER_CUBIC)
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, 8], [0, 1, -4]]), (320, 240))
        registration = DeskRegistration(frame, [(30, 30, 280, 210)])
        self.assertTrue(registration.update(shifted))
        np.testing.assert_allclose(registration.offset, [8, -4], atol=0.6)

    def test_desk_filter_rejects_wrong_sizes_and_alternative_label(self):
        mouse = Detection(64, "mouse", 0.9, 40, 40, 115, 78)
        rules = {name: dict(confidence=0.3, min_width=40, max_width=100, max_height=65)
                 for name in ("mouse", "cell phone")}
        impostor = replace(mouse, class_name="cell phone", confidence=0.5)
        oversize = replace(mouse, x2=300)
        self.assertEqual(filter_detections([oversize, impostor, mouse], self.roi, rules), [mouse])

    def test_tracker_recovers_id_after_short_gap_and_displacement(self):
        tracker = IoUTracker(recovery_distance=55)
        box = Detection(64, "mouse", 0.9, 30, 40, 65, 75)
        original, = tracker.update([box])
        tracker.update([])
        recovered, = tracker.update([translate_box(box, 40, 0)])
        self.assertEqual(original.track_id, recovered.track_id)

    def test_phone_locator_requires_dark_rectangular_shape(self):
        frame = np.full((240, 320, 3), 235, np.uint8)
        rule = {"region": [30, 30, 290, 180], "thresholds": [80]}
        cv2.rectangle(frame, (100, 80), (179, 108), (30, 30, 30), -1)
        cv2.rectangle(frame, (220, 80), (240, 100), (30, 30, 30), -1)
        phone = dark_rectangle(frame, (0, 0), rule)
        self.assertEqual(phone.bbox, (100, 80, 180, 109))
        self.assertIsNone(dark_rectangle(np.full_like(frame, 235), (0, 0), rule))

    def test_repeated_baseline_and_two_return_cycles(self):
        mouse = Track(1, "mouse", "mouse_1", 30, 30, 60, 60, "test")
        noise = replace(mouse, track_id=2, name="mouse_2")
        baseline = repeated_baseline([[mouse, noise], [mouse], [mouse]], self.roi, 0.65)
        self.assertEqual([item.track_id for item in baseline.items], [1])
        monitor = EventMonitor(baseline, self.roi, move_px=40, temporarily_absent_frames=2,
                               possible_removal_frames=3, movement_samples=2)
        moved = translate_box(mouse, 50, 0)
        self.assertEqual(monitor.update(0, [moved]), [])
        self.assertEqual([e.event_type for e in monitor.update(1, [moved])], ["moved"])
        for start in (2, 6):
            self.assertEqual(monitor.update(start, []), [])
            self.assertEqual([e.event_type for e in monitor.update(start + 1, [])], ["temporarily_absent"])
            self.assertEqual([e.event_type for e in monitor.update(start + 2, [])], ["possible_removal"])
            self.assertEqual([e.event_type for e in monitor.update(start + 3, [mouse])], ["returned"])

    def test_class_can_wait_longer_for_possible_removal(self):
        phone = Track(1, "cell phone", "phone_1", 30, 30, 100, 60, "test")
        baseline = repeated_baseline([[phone]], self.roi, 1.0)
        monitor = EventMonitor(baseline, self.roi, temporarily_absent_frames=2,
                               possible_removal_frames=3, removal_frames_by_class={"cell phone": 4})
        self.assertEqual(monitor.update(0, []), [])
        self.assertEqual([e.event_type for e in monitor.update(1, [])], ["temporarily_absent"])
        self.assertEqual(monitor.update(2, []), [])
        self.assertEqual([e.event_type for e in monitor.update(3, [])], ["possible_removal"])

    def test_spatial_and_temporal_multi_person_gating(self):
        near = Track(1, "person", "person", 90, 90, 125, 160, "test", kind="person")
        second = translate_box(replace(near, track_id=2), 20, 0)
        event = Event(100, "desk", "mouse", "mouse_1", "possible_removal", None, 0.7, "", 100, 100)
        nearby_person(event, [(10, near), (0, second)], 10, 25, 2)
        self.assertEqual((event.person_track_id, event.attribution_label), (1, "nearby_candidate"))
        ambiguous = replace(event, person_track_id=None, attribution_label="uncertain")
        nearby_person(ambiguous, [(10, near), (11, second)], 10, 25, 2)
        self.assertIsNone(ambiguous.person_track_id)


if __name__ == "__main__":
    unittest.main()
