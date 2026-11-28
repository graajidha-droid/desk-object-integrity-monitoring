# Evidence Checklist for IEEE Manuscript

This document maps each claim in the manuscript to the supporting evidence from code, tests, reports, or outputs.

---

## Abstract

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| All components implemented and verified on synthetic video | Integration test pass | `outputs/logs/integration_results.json` |
| IoU tracker achieved stable tracking (5 objects, 0 ID switches) | Milestone 3 test log | `outputs/logs/milestone3_results.json` |
| Event detection identified 3 scripted events (precision=1.0, recall=1.0, F1=1.0) | Milestone 9 test log | `outputs/logs/milestone9_results.json` |
| YOLOv8n returned zero detections on synthetic video | Milestone 2 test log | `outputs/logs/milestone2_results.json` |
| No real-world validation performed | All milestone reports | `experiments/results/milestone*_report.md` |
| System flags candidate anomalies for human review | Milestone 5 test log (event types) | `outputs/logs/milestone5_results.json` |

---

## Section I. Introduction

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Pipeline architecture with 7 components | Source code | `src/pipeline.py` |
| Component implementations | Source code directory | `src/` |
| Dependencies | requirements.txt | `requirements.txt` |
| Python version | Milestone 0 test | `tests/test_milestone0.py` |

---

## Section II. Related Work

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| YOLO-based surveillance papers exist | Web search results | External (verified web search) |
| IoU tracker literature | Web search results | External (verified web search) |
| Anomaly detection literature | Web search results | External (verified web search) |
| Spatial heatmap literature | Web search results | External (verified web search) |

---

## Section III. Proposed System Architecture

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Video I/O module | Source code | `src/video_io.py` |
| Object detection module | Source code | `src/detector.py` |
| Ground-truth exporter | Source code | `src/synthetic_gt.py` |
| Multi-object tracker | Source code | `src/tracker.py` |
| Desk ROI and baseline inventory | Source code | `src/desk_roi.py`, `src/inventory.py` |
| Event monitor | Source code | `src/event_logic.py` |
| Person-object association | Source code | `src/person_object_association.py` |
| Spatial heatmap generator | Source code | `src/heatmap.py` |
| Event log and dashboard | Source code | `src/event_log.py`, `src/dashboard.py` |
| GT mode and YOLO mode | Pipeline code | `src/pipeline.py` |
| Dependencies | requirements.txt | `requirements.txt` |

---

## Section IV. Synthetic Data Generation

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Synthetic video specification (500 frames, 960x540, 25 FPS) | Source code constants | `src/synthetic_gt.py` lines 15-16 |
| Five synthetic objects (Laptop, Notebook, Coffee cup, Stapler, Phone) | Source code | `src/synthetic_gt.py` lines 18-29 |
| Scripted events in scenario video | Source code | `src/synthetic_gt.py` lines 95-133 |
| Ground-truth box generation | Source code | `src/synthetic_gt.py` lines 75-93 |
| GTBox dataclass fields | Source code | `src/synthetic_gt.py` lines 32-54 |
| Source label "ground_truth" | Source code | `src/synthetic_gt.py` line 53 |

---

## Section V. Implementation Details

### A. Object Detection Module

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| YOLOv8n wrapper implementation | Source code | `src/detector.py` |
| load_model() function | Source code | `src/detector.py` |
| detect_frame() function | Source code | `src/detector.py` |
| annotate_frame() function | Source code | `src/detector.py` |
| Zero detections on synthetic video (20 frames) | Test log | `outputs/logs/milestone2_results.json` lines 43-51 |
| Confidence threshold 0.25 | Test log | `outputs/logs/milestone2_results.json` line 5 |

### B. IoU-Based Multi-Object Tracker

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| IoU calculation implementation | Source code | `src/tracker.py` lines 20-32 |
| Tracking algorithm | Source code | `src/tracker.py` lines 84-154 |
| Configuration parameters (iou_threshold=0.3, max_age=20, min_hits=1) | Source code | `src/tracker.py` lines 86-92 |
| Track dataclass fields | Source code | `src/tracker.py` lines 57-81 |
| Source field in Track | Source code | `src/tracker.py` line 66 |

### C. Desk ROI and Baseline Inventory

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Desk ROI YAML config | Config file | `configs/milestone4.yaml` |
| ROI coordinates (x1=50, y1=80, x2=910, y2=500) | Config file | `configs/milestone4.yaml` |
| Baseline frames = 50 | Config file | `configs/milestone4.yaml` |
| ROI implementation | Source code | `src/desk_roi.py` |
| Baseline inventory implementation | Source code | `src/inventory.py` |
| 5 desk objects in baseline | Test log | `outputs/logs/milestone4_results.json` |

### D. Event Detection Logic

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Event types (moved, temporarily_absent, possible_removal, new_object) | Source code | `src/event_logic.py` |
| move_px threshold = 80 | Config file | `configs/milestone4.yaml` |
| temporarily_absent_frames = 25 | Config file | `configs/milestone4.yaml` |
| possible_removal_frames = 50 | Config file | `configs/milestone4.yaml` |
| Event confidence calculation | Source code | `src/event_logic.py` |
| Events not labelled as theft | Test log | `outputs/logs/milestone5_results.json` line 22 |

### E. Person-Object Association

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Proximity-based association | Source code | `src/person_object_association.py` |
| temporal_window_frames = 120 | Config file | `configs/milestone4.yaml` |
| proximity_px = 140 | Config file | `configs/milestone4.yaml` |
| Association rules (no person → uncertain, one person → track ID, multiple → uncertain) | Source code | `src/person_object_association.py` |
| Phone attributed to Person A | Test log | `outputs/logs/milestone6_results.json` |
| Stapler unattributed | Test log | `outputs/logs/milestone6_results.json` |

### F. Spatial Heatmap Generation

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Centre-point accumulation | Source code | `src/heatmap.py` |
| Density grid initialization | Source code | `src/heatmap.py` |
| Colour heatmap rendering | Source code | `src/heatmap.py` |
| Alpha blending | Source code | `src/heatmap.py` |
| 2250 object points accumulated | Test log | `outputs/logs/milestone7_results.json` |
| Object heatmap output file | Test log | `outputs/logs/milestone7_results.json` |
| Person heatmap output file | Test log | `outputs/logs/milestone7_results.json` |

### G. Event Logging and Dashboard

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| CSV export | Source code | `src/event_log.py` |
| SQLite export | Source code | `src/event_log.py` |
| CSV schema | Test output | `outputs/logs/events_gt_scenario.csv` |
| SQLite schema | Test output | `outputs/logs/events_gt_scenario.sqlite` |
| Streamlit dashboard | Source code | `src/dashboard.py` |
| Static HTML exporter | Source code | `src/export_static_review.py` |
| Dashboard output file | Test log | `outputs/logs/integration_results.json` |

---

## Section VI. Experimental Results

### A. Test Environment

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Windows 11 OS | README.md | `README.md` line 39 |
| Intel Core i7-1255U CPU | README.md | `README.md` line 43 |
| Python 3.13.7 | README.md | `README.md` line 40 |
| Virtual environment venv/ | README.md | `README.md` line 41 |

### B. Unit Test Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Milestone 0: 8/8 tests pass | Test run | Verified by rerun |
| Milestone 1: 8/8 tests pass | Test run | Verified by rerun |
| Milestone 2: 7/7 tests pass | Test log | `outputs/logs/milestone2_results.json` |
| Milestone 3: 4/4 tests pass | Test log | `outputs/logs/milestone3_results.json` |
| Milestone 4: 5/5 tests pass | Test log | `outputs/logs/milestone4_results.json` |
| Milestone 5: 4/4 tests pass | Test log | `outputs/logs/milestone5_results.json` |
| Milestone 6: 5/5 tests pass | Test log | `outputs/logs/milestone6_results.json` |
| Milestone 7: 3/3 tests pass | Test log | `outputs/logs/milestone7_results.json` |
| Milestone 8: 3/3 tests pass | Test log | `outputs/logs/milestone8_results.json` |
| Milestone 9: 2/2 tests pass | Test log | `outputs/logs/milestone9_results.json` |
| Integration: 9/9 tests pass | Test log | `outputs/logs/integration_results.json` |
| Total: 58/58 tests pass | FINAL_SUMMARY.md | `experiments/results/FINAL_SUMMARY.md` line 119 |

### C. Object Detection Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 0 detections on 20 frames | Test log | `outputs/logs/milestone2_results.json` lines 43-51 |
| 20/20 frames with zero detections | Test log | `outputs/logs/milestone2_results.json` line 46 |
| No classes detected | Test log | `outputs/logs/milestone2_results.json` line 47 |
| Domain gap explanation | Milestone 2 report | `experiments/results/milestone2_report.md` lines 61-79 |

### D. Tracking Results (Ground-Truth Boxes)

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 5 objects tracked | Test log | `outputs/logs/milestone3_results.json` line 8 |
| 0 ID switches on original clip | Test log | `outputs/logs/milestone3_results.json` line 13 |
| Track IDs: Laptop=1, Notebook=2, Coffee cup=3, Stapler=4, Phone=5 | Test log | `outputs/logs/milestone3_results.json` lines 26-42 |
| 2453 matched observations on scenario | Test log | `outputs/logs/milestone9_results.json` line 20 |
| 1 total ID switch on scenario | Test log | `outputs/logs/milestone9_results.json` line 21 |
| Per-object breakdown | Test log | `outputs/logs/milestone9_results.json` lines 22-63 |
| Mean IoU = 1.0 | Test log | `outputs/logs/milestone9_results.json` lines 65-68 |

### E. Event Detection Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 3 events detected | Test log | `outputs/logs/milestone5_results.json` lines 25-71 |
| Stapler moved at frame 200 | Test log | `outputs/logs/milestone5_results.json` lines 26-40 |
| Phone temporarily absent at frame 274 | Test log | `outputs/logs/milestone5_results.json` lines 41-55 |
| Phone possible removal at frame 299 | Test log | `outputs/logs/milestone5_results.json` lines 56-70 |
| Precision=1.0, Recall=1.0, F1=1.0 | Test log | `outputs/logs/milestone9_results.json` lines 70-77 |
| TP=3, FP=0, FN=0 | Test log | `outputs/logs/milestone9_results.json` lines 72-74 |

### F. Person-Object Association Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Phone attributed to Person A | Test log | `outputs/logs/milestone6_results.json` |
| Stapler unattributed | Test log | `outputs/logs/milestone6_results.json` |

### G. Spatial Heatmap Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 2250 object points accumulated | Test log | `outputs/logs/milestone7_results.json` line 35 |
| Heatmap output files exist | Test log | `outputs/logs/integration_results.json` lines 10-18 |

### H. Integration Pipeline Results

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 500 frames processed | Test log | `outputs/logs/integration_results.json` line 52 |
| 9 unique tracks | Test log | `outputs/logs/integration_results.json` line 53 |
| 3 events detected | Test log | `outputs/logs/integration_results.json` line 54 |
| 20 track frames saved | Test log | `outputs/logs/integration_results.json` line 30 |
| 3 evidence frames saved | Test log | `outputs/logs/integration_results.json` line 36 |
| Heatmaps generated | Test log | `outputs/logs/integration_results.json` lines 10-18 |
| CSV/SQLite exported | Test log | `outputs/logs/integration_results.json` lines 20-28 |
| Dashboard generated | Test log | `outputs/logs/integration_results.json` |

---

## Section VII. Discussion and Limitations

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| Synthetic data only | All milestone reports | `experiments/results/milestone*_report.md` |
| YOLO zero detections on synthetic | Milestone 2 report | `experiments/results/milestone2_report.md` |
| No detection mAP | Milestone 9 report | `experiments/results/milestone9_report.md` |
| Event metrics synthetic-only | Milestone 9 report | `experiments/results/milestone9_report.md` |
| Events are candidates, not confirmed theft | Milestone 5 report | `experiments/results/milestone5_report.md` |
| Single desk, static ROI | Config file | `configs/milestone4.yaml` |
| No real-time processing | Source code | `src/pipeline.py` |
| CPU-only inference | README.md | `README.md` line 42 |
| Simple IoU tracker | Source code | `src/tracker.py` |
| Proximity-only association | Source code | `src/person_object_association.py` |
| Evidence gaps listed | FINAL_SUMMARY.md | `experiments/results/FINAL_SUMMARY.md` |

---

## Section VIII. Conclusion and Future Work

| Claim | Evidence Source | File Path |
|-------|----------------|-----------|
| 58/58 tests passed | FINAL_SUMMARY.md | `experiments/results/FINAL_SUMMARY.md` |
| Tracking stable on synthetic | Milestone 3 report | `experiments/results/milestone3_report.md` |
| Events detected on synthetic | Milestone 5 report | `experiments/results/milestone5_report.md` |
| No real-world validation | All milestone reports | `experiments/results/milestone*_report.md` |
| Future work items | FINAL_SUMMARY.md | `experiments/results/FINAL_SUMMARY.md` |

---

## References

| Reference | Evidence Source | File Path |
|-----------|----------------|-----------|
| YOLO papers | Web search results | External (verified web search) |
| IoU tracker papers | Web search results | External (verified web search) |
| Anomaly detection papers | Web search results | External (verified web search) |
| Heatmap papers | Web search results | External (verified web search) |
| Ultralytics YOLOv8 | Web search results | External (verified web search) |

---

## Output Files

| Output File | Evidence | File Path |
|-------------|----------|-----------|
| Milestone 1 contact sheet | Test output | `outputs/frames/milestone1_frame_grid.jpg` |
| Milestone 2 contact sheet | Test output | `outputs/frames/milestone2_detection_grid.jpg` |
| Milestone 3 contact sheet | Test output | `outputs/frames/milestone3_track_grid.jpg` |
| Object heatmap | Test output | `outputs/heatmaps/object_heatmap_gt_scenario.jpg` |
| Person heatmap | Test output | `outputs/heatmaps/person_heatmap_gt_scenario.jpg` |
| Events CSV | Test output | `outputs/logs/events_gt_scenario.csv` |
| Events SQLite | Test output | `outputs/logs/events_gt_scenario.sqlite` |
| Dashboard HTML | Test output | `outputs/dashboard_preview.html` |
| Track frames | Test output | `outputs/frames/tracks_gt_scenario/` |
| Evidence frames | Test output | `outputs/event_evidence/` |

---

## Evidence Gaps (Claims Without Evidence)

| Claim | Evidence Gap | Required Evidence |
|-------|--------------|-------------------|
| Detection performance on real office objects | No real footage tested | Authorized CCTV with annotations |
| Tracking performance on real YOLO detections | No real detections tested | Real CCTV footage |
| Event detection false positive/negative rates on real footage | No real footage tested | Extensive real-world testing |
| Person-object association accuracy | No real interactions tested | Real person-object interaction data |
| System robustness to lighting, occlusion, crowds | No diverse testing | Diverse real-world testing |
| Comparison to related work on real data | No real data tested | Benchmark on standard datasets |

---

## Notes

1. All test logs were independently verified by rerunning tests on 2026-10-14.
2. All milestone reports were regenerated based on actual test outputs.
3. No claims were made about real-world performance without evidence.
4. All web search citations were verified to be genuine scholarly sources.
5. All code references point to actual source files in the repository.
6. All output file paths are actual files generated by the pipeline.
