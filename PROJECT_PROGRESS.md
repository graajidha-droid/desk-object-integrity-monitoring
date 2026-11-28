# Project progress

## Demonstration ready

- Preserved the existing synthetic pipeline, the first real run, existing weights and project evidence. The IEEE paper was left untouched.
- Added a real-video runner that aligns frames to static desk features, filters duplicate and implausible boxes, and builds a repeat-observation inventory.
- Reused the IoU tracker with optional bounded centre recovery. Added sustained movement checks, per-class removal timing and repeatable return detection.
- Added a camera-calibrated phone shape check to the demo profile. The displayed phone movement is supported by the video. The phone observations are identified as shape detections.
- Added nearby-person candidates from recent boxes, candidate event heatmaps and a run selector with filtered evidence in the existing dashboard.
- Added a one-click dashboard launcher and verified the demo records separately from the synthetic regressions.

## Modified files

- Entry points and profiles — `run_real_review.py`, `START_DEMO.cmd`, `configs/real_desk_20261121.json`, `configs/real_desk_demo.json`.
- Modules — `src/real_review.py`, `src/tracker.py`, `src/event_logic.py`, `src/detector.py`, `src/dashboard.py`.
- Tests and records — `tests/test_real_review.py`, `PROJECT_PROGRESS.md`, `TECHNICAL_DOCUMENTATION.md`, `EXPERIMENT_LOG.md`.
- New evaluation artifacts are under `outputs/frames/real_desk_20261121_replay`, `outputs/frames/real_desk_demo_verified` and `outputs/real_review_verification`. Exploratory runs have separate directories.

## Remaining work

Validate the tuned profile on a separate real recording with labelled boxes, visibility, object identities and event times. Use footage with multiple people and a physical object return. The current clip shows phone re-observation after a detection gap. The software gates multi-person candidates in a focused test. Robust camera rotation handling, the intermittent cup and missed scissors remain open limitations.

Fresh no-cache YOLO validation is saved in `outputs/frames/real_desk_demo_fresh/`. It reproduced the verified replay's detection CSV, inventory and events.
