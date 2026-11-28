"""Run desk-relative review with YOLOv8n on a configured camera view."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict, deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.desk_roi import roi_from_config
from src.detector import Detection, annotate_frame, detect_frame, load_model
from src.event_log import events_to_frame, save_csv, save_sqlite
from src.event_logic import EventMonitor
from src.heatmap import accumulate, render_heatmap, save_heatmap
from src.real_review import DeskRegistration, dark_rectangle, filter_detections, nearby_person, repeated_baseline, translate_box
from src.tracker import IoUTracker
from src.video_io import open_video, video_metadata


def cached_rows(path):
    rows = defaultdict(list)
    if path:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                rows[int(row["frame"])].append(Detection(
                    int(row["class_id"]), row["class_name"], float(row["confidence"]),
                    *(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                ))
    return rows


def write_image(path, frame):
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not save {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cached-detections", type=Path, help="Replay full-frame predictions from this video")
    parser.add_argument("--desk-pass", action="store_true", help="Run an additional YOLO pass on the desk crop")
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    roi = roi_from_config(profile)
    cap = open_video(args.video)
    meta = video_metadata(cap)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    annotations, evidence = out / "annotated", out / "event_evidence"
    annotations.mkdir()
    evidence.mkdir()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / ".yolo"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    model = None
    if not args.cached_detections or args.desk_pass:
        import torch
        torch.set_num_threads(4)
        model = load_model(str(Path(__file__).resolve().with_name("yolov8n.pt")))
    cache = cached_rows(args.cached_detections)
    stride = profile["stride"]
    rate = meta["fps"] / stride
    baseline_count = round(profile["baseline_seconds"] * rate)
    absence = round(profile["absence_seconds"] * rate)
    removal = round(profile["possible_removal_seconds"] * rate)
    removal_by_class = {name: round(seconds * rate) for name, seconds in
                        profile.get("possible_removal_seconds_by_class", {}).items()}
    history_samples = max([removal, *removal_by_class.values()]) + round(rate)
    locator = profile.get("phone_locator")
    recovery = 58
    if locator:
        recovery = {name: 132 if name == "cell phone" else 58 for name in profile["rules"]}
    objects = IoUTracker(max_age=round(12 * rate), source="yolo", recovery_distance=recovery)
    people = IoUTracker(max_age=round(rate), source="yolo", recovery_distance=45)
    baseline, events, records, offsets = [], [], [], []
    person_history = deque()
    centres = defaultdict(list)
    monitor = None
    raw_count = 0
    frame_number = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index = frame_number
            frame_number += 1
            if index % stride:
                continue
            sample = index // stride
            if index == 0:
                reference = frame.copy()
                registration = DeskRegistration(reference, profile["anchor_regions"])
            registered = registration.update(frame)
            dx, dy = registration.offset
            offsets.append((index, round(float(dx), 2), round(float(dy), 2), registered))
            full = cache[index] if args.cached_detections else detect_frame(model, frame)
            predictions = list(full)
            if args.desk_pass:
                left = max(0, round(roi.x1 + dx))
                right = min(frame.shape[1], round(roi.x2 + dx) + 1)
                top = max(0, round(roi.y1 + dy))
                bottom = min(frame.shape[0], round(roi.y2 + dy) + 1)
                if left < right and top < bottom:
                    crop = frame[top:bottom, left:right]
                    predictions.extend(translate_box(det, left, top)
                                       for det in detect_frame(model, crop)
                                       if det.class_name != "person")
            raw_count += len(predictions)
            detections = filter_detections(
                [translate_box(det, -dx, -dy) for det in predictions], roi, profile["rules"]
            )
            shape_detection = None
            if locator and registered:
                detections = [det for det in detections if det.class_name != "cell phone"]
                shape = dark_rectangle(frame, (dx, dy), locator)
                if shape:
                    shape_detection = translate_box(shape, -dx, -dy)
                    detections.append(shape_detection)
            person_dets = [det for det in detections if det.class_name == "person"]
            object_dets = [det for det in detections if det.class_name != "person"]
            live_objects = objects.update(object_dets, index) if registered else []
            for track in live_objects:
                track.name = f"{track.class_name}_{track.track_id}"
            live_people = people.update(person_dets, index)
            for track in live_people:
                track.kind = "person"
                person_history.append((sample, replace(track)))
            while person_history and sample - person_history[0][0] > history_samples:
                person_history.popleft()

            labels = []
            for kind, tracks, dets in (("object", live_objects, object_dets),
                                        ("person", live_people, person_dets)):
                by_box = {(track.class_name, track.bbox): track for track in tracks}
                for det in dets:
                    track = by_box.get((det.class_name, det.bbox))
                    if track is None:
                        continue
                    centres[kind].append(track.centre)
                    records.append(dict(frame=index, seconds=round(index / meta["fps"], 3),
                                        kind=kind, track_id=track.track_id,
                                        source="desk_shape" if det is shape_detection else "yolo",
                                        **det.to_dict()))
                    label = f"{kind[0].upper()}{track.track_id} {det.class_name}"
                    if det is shape_detection:
                        label += " (shape)"
                    labels.append(translate_box(replace(det, class_name=label),
                                                dx, dy))

            if sample < baseline_count:
                baseline.append([replace(track) for track in live_objects])
            elif monitor is None:
                inventory = repeated_baseline(baseline, roi, profile["baseline_min_fraction"])
                monitor = EventMonitor(inventory, roi, move_px=profile["movement_px"],
                                       temporarily_absent_frames=absence, possible_removal_frames=removal,
                                       movement_samples=profile["movement_samples"],
                                       removal_frames_by_class=removal_by_class)

            new_events = monitor.update(index, live_objects) if monitor and registered else []
            if sample % 12 == 0 or new_events:
                displayed_roi = replace(roi, x1=round(roi.x1 + dx), x2=round(roi.x2 + dx),
                                        y1=round(roi.y1 + dy), y2=round(roi.y2 + dy))
                annotated = annotate_frame(displayed_roi.draw(frame), labels)
                if sample % 12 == 0:
                    write_image(annotations / f"tracked_{index:06d}.jpg", annotated)
                for event in new_events:
                    removal_delay = removal_by_class.get(event.object_class, removal)
                    delay = {"temporarily_absent": absence, "possible_removal": removal_delay,
                             "moved": profile["movement_samples"]}.get(event.event_type, 0)
                    nearby_person(event, person_history, sample - delay,
                                  profile["association_radius_px"], round(rate / 2))
                    marked = annotated.copy()
                    cv2.circle(marked, (round(event.evidence_cx + dx), round(event.evidence_cy + dy)),
                               12, (0, 0, 255), 2)
                    write_image(evidence / f"event_{event.event_type}_{event.object_name}_{index:06d}.jpg", marked)
                    events.append(event)
            if sample % 60 == 59:
                print(f"Reviewed {sample + 1} sampled frames", flush=True)
    finally:
        cap.release()

    if not frame_number:
        raise ValueError("Video contains no readable frames")
    inventory = monitor.inventory if monitor else repeated_baseline(baseline, roi, profile["baseline_min_fraction"])
    fields = ("frame", "seconds", "kind", "track_id", "source", "class_id", "class_name",
              "confidence", "x1", "y1", "x2", "y2")
    with (out / "detections.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)
    with (out / "registration.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "dx", "dy", "registered"))
        writer.writerows(offsets)
    event_df = events_to_frame(events, args.video.name, str(evidence))
    save_csv(event_df, out / "events.csv")
    save_sqlite(event_df, out / "events.sqlite")
    for event in events:
        if event.event_type in {"moved", "possible_removal", "returned"}:
            centres["event"].append((event.evidence_cx, event.evidence_cy))
    for kind in ("object", "person", "event"):
        counts = accumulate(centres[kind], meta["height"], meta["width"])
        image = render_heatmap(counts, reference)
        save_heatmap(image, out / f"{kind}_heatmap.jpg")

    if locator:
        inventory.source = "yolo_and_desk_shape"
    summary = dict(video=str(args.video.resolve()), metadata=meta, profile=profile, sampled=len(offsets),
                   frames_decoded=frame_number, registered=sum(row[-1] for row in offsets),
                   raw_boxes=raw_count, counts=Counter(row["class_name"] for row in records),
                   observation_sources=Counter(row["source"] for row in records),
                   track_count=len({(row["kind"], row["track_id"]) for row in records}),
                   tracks_by_class={name: len({row["track_id"] for row in records if row["class_name"] == name})
                                    for name in {row["class_name"] for row in records}},
                   baseline=inventory.to_dict(), events=[event.to_dict() for event in events],
                   cached_detections=str(args.cached_detections) if args.cached_detections else None,
                   desk_pass=args.desk_pass)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} track observations and {len(events)} alerts to {out}")


if __name__ == "__main__":
    main()
