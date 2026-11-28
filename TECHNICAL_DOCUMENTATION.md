# Technical documentation

## Processing routes

The existing synthetic pipeline is available through `run_pipeline.py`. Its ground-truth mode feeds scripted boxes to the tracker and event logic. Real desk review uses the separate `run_real_review.py` entry point and the same detector, IoU tracker, event monitor, heatmap and log modules. A run creates a new output directory and refuses to overwrite an existing directory.

## Desk review

1. A camera profile defines the desk rectangle, static regions used for alignment, and expected sizes and confidence thresholds for detector classes. Calibrate these settings on an interaction-free view from each camera.
2. The runner samples the video and runs YOLOv8n. The optional desk pass runs the same weights on the desk crop. A cache can replay full-frame predictions from an identical source and sampling schedule. The detection CSV written by the review itself contains filtered, desk-relative boxes and is unsuitable as a full-frame cache.
3. OpenCV matches image features to the first frame using forward and reverse optical flow. The median displacement brings detected boxes into desk coordinates. Frames with insufficient agreement cannot advance the object event state. This approach models translation and depends on visible textured anchors. Camera rotation, large abrupt jumps and major occlusion can invalidate alignment.
4. The filter removes implausible classes, box sizes and overlapping alternative labels according to the profile. Separate person and object trackers reuse the existing IoU matcher. Optional centre recovery can preserve an ID for a nearby similarly sized box when overlap drops. The object tracker can bridge short absences without treating a stale box as present. Similar objects crossing or long absences can still change IDs.
5. The baseline uses object tracks seen in a configured fraction of the initial samples. The median bounding box gives the reference position. A movement alert needs sustained displacement. Misses shorter than the absence threshold produce no event. Longer gaps raise absence or possible removal alerts. A matched track that reappears after a qualifying gap produces a return.
6. The person history keeps recent bounding boxes. A candidate must be near the evidence location around the estimated onset of movement or absence. If zero or multiple track IDs meet these conditions, attribution remains uncertain. A nearby candidate indicates spatial and temporal proximity. The available method cannot verify hand contact.
7. Logs store event video frames and the evidence image location. Object, person and candidate event locations accumulate in desk-relative heatmaps. The displayed boxes are translated back to each source frame. The dashboard loads each completed run with its own event history, evidence and heatmaps.

## Run locally

From the project root in PowerShell, use the existing virtual environment and supply the actual video path.

```powershell
$video = 'C:/Users/raaji/Downloads/WhatsApp Video 2026-11-21 at 21.59.50.mp4'
.\venv\Scripts\python.exe run_real_review.py $video --profile configs/real_desk_20261121.json --output outputs/frames/real_desk_new --desk-pass
.\venv\Scripts\python.exe -m streamlit run src/dashboard.py
.\venv\Scripts\python.exe -m unittest tests.test_real_review -v
```

To replay the original full-frame inference, add `--cached-detections outputs/frames/real_desk_20261121/detections.csv`. Add `--desk-pass` to combine the cached boxes with fresh crop inference. In general, profile thresholds and the monitored class list must be validated on independent footage. The desk must be visible for the entire configured baseline window, and that window should precede interactions. The local weights are supplied directly, and Ultralytics writes settings inside the new run.

Use the source frame number to locate an event and divide it by the source FPS to obtain seconds. In the review detection CSV, pair an ID with its track kind because person and object trackers each have their own ID sequence. `registration.csv` records the desk offset in source pixels and whether that sample passed the alignment check.

## Evaluation

Use the supplied scripted ground truth to measure synthetic tracker and event behavior. For a qualification run on real footage, annotate the monitored objects with boxes, persistent IDs, visibility and event timing. Include distinct examples of movement, occlusion, removal, return and simultaneous person interactions. The available clip supports a limited comparison against directly visible events.

## Demonstration profile

Double-click `START_DEMO.cmd` from the project folder or open the dashboard at `http://127.0.0.1:8501` while the server is running. Select `real_desk_demo_verified`, then open **Event history**. Select **moved** for the phone and **possible_removal** for the mouse. The dashboard reads saved data immediately.

The demo profile adds a calibrated dark-rectangle check in the desk area where this phone is monitored. It uses contrast, box dimensions and shape fill. The phone observations are tagged `desk_shape` in the CSV and marked `(shape)` on the image. The score on those labels represents contour fill. All other accepted observations are from YOLOv8n. This same-scene aid depends on the background and the phone appearance. The 3.5-second phone removal threshold gives an occluded phone time to reappear. The mouse uses a two-second threshold.

To reproduce the verified artifact, use a new output directory.

```powershell
$video = 'C:/Users/raaji/Downloads/WhatsApp Video 2026-11-21 at 21.59.50.mp4'
.\venv\Scripts\python.exe run_real_review.py $video --profile configs/real_desk_demo.json --output outputs/frames/real_desk_demo_rerun --cached-detections outputs/frames/real_desk_20261121/detections.csv
```

For a fresh full-frame YOLO pass, omit `--cached-detections`. The trained weights remain `yolov8n.pt`. The optional crop pass may change accepted boxes and the baseline.

