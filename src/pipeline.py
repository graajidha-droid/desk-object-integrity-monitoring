"""
End-to-end desk monitoring pipeline.

Modes
-----
gt   : use labelled synthetic ground-truth boxes (NOT YOLO).
yolo : run the pretrained detector (expected empty on synthetic rectangles).
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import cv2

from src.config import ROOT, load_config
from src.desk_roi import roi_from_config
from src.event_log import events_to_frame, save_csv, save_sqlite
from src.event_logic import EventMonitor
from src.heatmap import accumulate, render_heatmap, save_heatmap
from src.inventory import build_baseline
from src.person_object_association import associate_event
from src.synthetic_gt import iter_original_gt, iter_scenario_gt
from src.tracker import IoUTracker, annotate_tracks, Track
from src.video_io import open_video

OUT = ROOT / "outputs"


def _load_yolo_dets(model, frame, conf):
    from src.detector import detect_frame
    return detect_frame(model, frame, conf_threshold=conf)


def run_pipeline(
    video_path: Path | str,
    mode: str = "gt",
    scene: str = "scenario",
    config_path: Path | str | None = None,
    max_frames: int = 0,
) -> dict:
    cfg = load_config(config_path)
    mode = mode.lower()
    if mode not in ("gt", "yolo"):
        raise ValueError("mode must be 'gt' or 'yolo'")

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    roi = roi_from_config(cfg)
    tcfg = cfg["tracker"]
    source = "ground_truth" if mode == "gt" else "yolo"
    tracker = IoUTracker(
        iou_threshold=tcfg["iou_threshold"],
        max_age=tcfg["max_age"],
        min_hits=tcfg["min_hits"],
        class_aware=tcfg["class_aware"],
        source=source,
    )

    gt_iter = None
    if mode == "gt":
        gt_iter = iter_scenario_gt() if scene == "scenario" else iter_original_gt()

    model = None
    if mode == "yolo":
        from src.detector import load_model
        weights = ROOT / "yolov8n.pt"
        model = load_model(str(weights) if weights.is_file() else "yolov8n", verbose=False)

    cap = open_video(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    baseline_n = int(cfg["inventory"]["baseline_frames"])
    baseline_tracks: list[list[Track]] = []
    monitor: EventMonitor | None = None
    inventory = None
    all_events = []
    person_hist: deque = deque(maxlen=int(cfg["association"]["temporal_window_frames"]))
    centres_obj, centres_person = [], []
    track_history = []
    saved_vis = []

    vis_dir = OUT / "frames" / f"tracks_{mode}_{scene}"
    vis_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = OUT / "event_evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)

    source_note = (
        "TRACK SOURCE: labelled ground-truth boxes (NOT YOLO)"
        if mode == "gt"
        else "TRACK SOURCE: YOLOv8n detections (may be empty on synthetic rectangles)"
    )

    frame_idx = 0
    sample_bg = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and frame_idx >= max_frames:
            break
        if sample_bg is None:
            sample_bg = frame.copy()

        if mode == "gt":
            try:
                gi, boxes = next(gt_iter)
            except StopIteration:
                break
            # Keep GT in sync with video frames; skip if mismatch (should not happen).
            dets = boxes
        else:
            dets = _load_yolo_dets(model, frame, 0.25)

        live = tracker.update(dets, frame_idx)
        track_history.append(live)

        for t in live:
            if t.kind == "person":
                centres_person.append(t.centre)
                person_hist.append((frame_idx, t))
            else:
                centres_obj.append(t.centre)

        if frame_idx < baseline_n:
            baseline_tracks.append(live)
        elif monitor is None:
            inventory = build_baseline(baseline_tracks, roi, source=source)
            monitor = EventMonitor(
                inventory, roi,
                move_px=cfg["inventory"]["move_px"],
                temporarily_absent_frames=cfg["events"]["temporarily_absent_frames"],
                possible_removal_frames=cfg["events"]["possible_removal_frames"],
            )

        if monitor is not None:
            new_events = monitor.update(frame_idx, live)
            for ev in new_events:
                associate_event(
                    ev, list(person_hist),
                    proximity_px=cfg["association"]["proximity_px"],
                )
                vis = annotate_tracks(roi.draw(frame), live, source_note)
                cv2.circle(vis, (ev.evidence_cx, ev.evidence_cy), 12, (0, 0, 255), 2)
                cv2.putText(vis, ev.event_type, (ev.evidence_cx + 10, ev.evidence_cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                ev_path = ev_dir / f"event_{ev.event_type}_{ev.object_name}_{ev.frame_index:06d}.jpg"
                cv2.imwrite(str(ev_path), vis)
                all_events.append(ev)

        if frame_idx % 25 == 0:
            vis = annotate_tracks(roi.draw(frame), live, source_note)
            p = vis_dir / f"track_{frame_idx:06d}.jpg"
            cv2.imwrite(str(p), vis)
            saved_vis.append(str(p))

        frame_idx += 1

    cap.release()

    if inventory is None:
        inventory = build_baseline(baseline_tracks, roi, source=source)

    hm_obj = render_heatmap(
        accumulate(centres_obj, height, width), sample_bg,
        cfg["heatmap"]["blur_ksize"], cfg["heatmap"]["blur_sigma"],
    )
    hm_person = render_heatmap(
        accumulate(centres_person, height, width), sample_bg,
        cfg["heatmap"]["blur_ksize"], cfg["heatmap"]["blur_sigma"],
    )
    hm_obj_path = save_heatmap(hm_obj, OUT / "heatmaps" / f"object_heatmap_{mode}_{scene}.jpg")
    hm_person_path = save_heatmap(hm_person, OUT / "heatmaps" / f"person_heatmap_{mode}_{scene}.jpg")

    video_id = video_path.name
    df = events_to_frame(all_events, video_id, str(ev_dir))
    csv_path = save_csv(df, OUT / "logs" / f"events_{mode}_{scene}.csv")
    sqlite_path = save_sqlite(df, OUT / "logs" / f"events_{mode}_{scene}.sqlite")

    live_ids = sorted({t.track_id for tracks in track_history for t in tracks})
    summary = {
        "mode": mode,
        "scene": scene,
        "source": source,
        "video": str(video_path.resolve()),
        "frames_processed": frame_idx,
        "fps": fps,
        "unique_track_ids": live_ids,
        "n_unique_tracks": len(live_ids),
        "n_events": len(all_events),
        "event_types": sorted({e.event_type for e in all_events}),
        "inventory": inventory.to_dict() if inventory else {},
        "outputs": {
            "track_frames": saved_vis,
            "heatmap_objects": str(hm_obj_path.resolve()),
            "heatmap_persons": str(hm_person_path.resolve()),
            "events_csv": str(csv_path.resolve()),
            "events_sqlite": str(sqlite_path.resolve()),
        },
        "limitation": (
            "gt mode uses labelled synthetic boxes, not YOLO. "
            "yolo mode on synthetic rectangles is expected to yield empty tracks. "
            "Events are candidate alerts, not proof of theft."
        ),
    }
    log_path = OUT / "logs" / f"pipeline_{mode}_{scene}.json"
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["pipeline_json"] = str(log_path.resolve())
    return summary
