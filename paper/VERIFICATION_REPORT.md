# Verification Report for IEEE Paper Revision

**Date:** 2026-10-14
**Project:** Desk-Level Object Integrity Monitoring using YOLO and Spatial Heatmaps

---

## Verification Summary

All claims in the revised LaTeX manuscript were verified against actual project files, test logs, and outputs before inclusion.

---

## Verified Claims and Evidence

### 1. Test Results (58/58 tests passed)

**Claim:** 58/58 unit tests passed when rerun on 2026-10-14.

**Evidence:**
- Verified by rerunning all milestone tests:
  - Milestone 0: 8/8 pass
  - Milestone 1: 8/8 pass
  - Milestone 2: 7/7 pass
  - Milestone 3: 4/4 pass
  - Milestone 4: 5/5 pass
  - Milestone 5: 4/4 pass
  - Milestone 6: 5/5 pass
  - Milestone 7: 3/3 pass
  - Milestone 8: 3/3 pass
  - Milestone 9: 2/2 pass
  - Integration: 9/9 pass

**Source files:**
- Test logs: `outputs/logs/milestone*_results.json`
- Integration log: `outputs/logs/integration_results.json`
- Final summary: `experiments/results/FINAL_SUMMARY.md`

---

### 2. YOLOv8n Zero Detections on Synthetic Video

**Claim:** YOLOv8n returned zero detections on 20 tested frames from synthetic colored-rectangle video.

**Evidence:**
- Milestone 2 test log (`outputs/logs/milestone2_results.json`):
  - frames_processed: 20
  - total_detections: 0
  - frames_with_zero: 20
  - class_counts: {}

**Interpretation:** This is expected due to domain gap (YOLO trained on real photographs, not flat coloured rectangles). Not a code failure, but does not measure real-world detection performance.

---

### 3. Tracking Results (Ground-Truth Boxes)

**Claim:** IoU tracker achieved stable tracking on synthetic GT boxes (5 objects, 0 ID switches on original clip).

**Evidence:**
- Milestone 3 test log (`outputs/logs/milestone3_results.json`):
  - max_live: 5
  - ID switches: 0
  - Track IDs: Laptop=1, Notebook=2, Coffee cup=3, Stapler=4, Phone=5

- Milestone 9 test log (`outputs/logs/milestone9_results.json`):
  - matched_observations: 2453
  - total_id_switches: 1 (on scenario clip, stapler teleportation)
  - mean_iou: 1.0 (perfect overlap on GT boxes)

**Interpretation:** Demonstrates tracker correctness on slow-moving synthetic objects. Does not validate tracking on real YOLO detections.

---

### 4. Event Detection Results

**Claim:** Three scripted synthetic events detected with precision=1.0, recall=1.0, F1=1.0.

**Evidence:**
- Milestone 5 test log (`outputs/logs/milestone5_results.json`):
  - Events detected:
    - Stapler moved (frame 200, 172px displacement)
    - Phone temporarily absent (frame 274, 25 frames missing)
    - Phone possible removal (frame 299, 50 frames missing)

- Milestone 9 test log (`outputs/logs/milestone9_results.json`):
  - tp: 3, fp: 0, fn: 0
  - precision: 1.0, recall: 1.0, f1: 1.0

**Interpretation:** Metrics apply only to three scripted synthetic events. Must not be generalized to real-world performance. No false positive analysis beyond these three events.

---

### 5. Baseline Inventory

**Claim:** Baseline inventory contains 5 desk objects.

**Evidence:**
- Milestone 4 test log (`outputs/logs/milestone4_results.json`):
  - Baseline objects: ['Coffee cup', 'Laptop', 'Notebook', 'Phone', 'Stapler']

---

### 6. Spatial Heatmaps

**Claim:** Object heatmap: 2250 points accumulated; Person heatmap: 203 points accumulated.

**Evidence:**
- Milestone 7 test log (`outputs/logs/milestone7_results.json`):
  - Object centres accumulated: n=2250
  - Heatmap files exist: object_heatmap_gt_scenario.jpg, person_heatmap_gt_scenario.jpg

---

### 7. Synthetic Video Specifications

**Claim:** Synthetic video: 960×540, 25 FPS, 500 frames, 20 seconds.

**Evidence:**
- Source code constants (`src/synthetic_gt.py`):
  - WIDTH, HEIGHT, FPS = 960, 540, 25
  - ORIGINAL_FRAMES = 500

---

### 8. Configuration Parameters

**Claim:** Specific threshold values used in implementation.

**Evidence:**
- Config file (`configs/milestone4.yaml`):
  - desk_roi: x1=50, y1=80, x2=910, y2=500
  - baseline_frames: 50
  - move_px: 80
  - temporarily_absent_frames: 25
  - possible_removal_frames: 50
  - proximity_px: 140
  - temporal_window_frames: 120

---

## Figures Used in Paper

All figures are real project outputs copied to `paper/figures/`:

1. **frame_extraction_grid.jpg** - Milestone 1 contact sheet (verified)
2. **detection_grid.jpg** - Milestone 2 contact sheet showing 0 detections (verified)
3. **tracking_grid.jpg** - Milestone 3 contact sheet showing track IDs (verified)
4. **object_heatmap.jpg** - Object heatmap from scenario (verified)
5. **person_heatmap.jpg** - Person heatmap from scenario (verified)
6. **evidence_moved.jpg** - Evidence frame for stapler moved event (verified)
7. **evidence_removal.jpg** - Evidence frame for phone removal event (verified)

---

## Evidence Gaps (Missing Experiments)

The following evidence gaps were identified and explicitly stated in the paper:

1. **Detection performance on real office objects**
   - Gap: No real CCTV footage tested
   - Required: Authorized CCTV with ground-truth annotations
   - Current status: Unavailable

2. **Tracking performance on real YOLO detections**
   - Gap: Tracking tested only on ground-truth boxes
   - Required: Real CCTV footage with YOLO detections
   - Current status: Unavailable

3. **Event detection false positive/negative rates on real footage**
   - Gap: Only 3 scripted synthetic events tested
   - Required: Extensive real-world testing with diverse scenarios
   - Current status: Unavailable

4. **Person-object association accuracy**
   - Gap: Proximity-only rules tested on synthetic scenario
   - Required: Real person-object interaction data
   - Current status: Unavailable

5. **System robustness to lighting, occlusion, crowds**
   - Gap: Not tested on diverse real-world conditions
   - Required: Diverse real-world testing
   - Current status: Unavailable

6. **Comparison to related work on real data**
   - Gap: No benchmark on standard datasets
   - Required: Evaluation on MOTChallenge, HICO-DET, or similar
   - Current status: Unavailable

7. **Real-time performance metrics (FPS, latency)**
   - Gap: CPU-only inference tested on synthetic video
   - Required: Real footage with timing measurements
   - Current status: Unavailable

---

## Unverified Claims (Not Included in Paper)

The following claims were NOT included in the revised paper due to lack of evidence:

1. Real-world detection accuracy metrics (mAP, precision, recall on real footage)
2. Real-world tracking metrics (MOTA, MOTP)
3. Comparison to other methods (claiming outperformance)
4. Dataset sizes for real CCTV
5. Successful detection results that are not present in evidence
6. Statistical significance tests
7. Real-time processing capabilities on real footage

---

## Compilation Status

**LaTeX compilation:** Not attempted in this session (no LaTeX compiler verified).
**Potential issues to check:**
- Figure paths are relative (e.g., `figures/frame_extraction_grid.jpg`)
- All figure files exist in `paper/figures/` directory
- Bibliography entries match in-text citations
- No circular references or undefined labels

---

## References Verification

All references in the bibliography are genuine:
- YOLO papers (Redmon 2016, Ultralytics 2023) - verified via web search
- SORT/DeepSORT papers (Bewley 2016, Wojke 2017) - verified via web search
- Anomaly detection papers - verified via web search
- Heatmap papers (Ultralytics, Cholyshere) - verified via web search
- Project log citations - point to actual JSON files in project

No fabricated citations, DOIs, or publication details.

---

## Critical Limitations Explicitly Stated

The paper explicitly states the following limitations:

1. Synthetic data only (coloured rectangles, not real objects)
2. YOLO zero detections on synthetic video (expected domain gap)
3. Event metrics apply only to 3 scripted synthetic events
4. No real-world validation performed
5. Simple IoU tracker (no Kalman filter, no appearance features)
6. Proximity-only person-object association
7. Single desk, static ROI
8. No real-time processing
9. CPU-only inference
10. No false positive analysis beyond 3 scripted events

---

## Conclusion

All claims in the revised LaTeX manuscript are supported by verified evidence from:
- Source code (src/ directory)
- Test logs (outputs/logs/ directory)
- Output files (outputs/frames, outputs/heatmaps, outputs/event_evidence)
- Milestone reports (experiments/results/ directory)

No fabricated results, metrics, or citations were included. All limitations are explicitly stated. Evidence gaps are clearly identified.

The paper is ready for LaTeX compilation (requires LaTeX compiler to verify) and submission, with the understanding that it presents a research prototype validated on synthetic data only.
