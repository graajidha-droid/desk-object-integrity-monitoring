# Office Object Monitoring — IEEE Project

## Project overview
A research prototype that monitors objects on a fixed office desk using video.
It detects objects, tracks them across frames, compares the current scene with a
reference inventory, and flags potential movement, misplacement, temporary absence,
or removal. It supports both single-person and multi-person scenes.

**Provisional title:**  
*Vision-Based Object State Monitoring and Person–Object Interaction Tracking
for Office Security Using YOLO and Spatial Heatmaps*

> This is a working title. It will be refined after the literature review and
> supervisor feedback.

---

## Milestone status
| Milestone | Description | Status |
|-----------|-------------|--------|
| 0 | Setup and plan | ✅ Complete (venv + deps verified) |
| 1 | Basic video processing | ✅ Complete (synthetic video + frame extraction) |
| 2 | Object detection | ✅ Complete (YOLOv8n pipeline; 0 COCO dets on synthetic rectangles — expected) |
| 3 | Tracking | ✅ Complete (IoU tracker on synthetic GT boxes) |
| 4 | Desk ROI & reference inventory | ✅ Complete (desk ROI + baseline inventory) |
| 5 | Object-state / event logic | ✅ Complete (moved/temporarily_absent/possible_removal events) |
| 6 | Person-object association | ✅ Complete (proximity-based association) |
| 7 | Heatmaps & event evidence | ✅ Complete (spatial heatmaps for objects and persons) |
| 8 | Dashboard & logs | ✅ Complete (CSV/SQLite logs + static HTML dashboard) |
| 9 | Evaluation | ✅ Complete (metrics on synthetic GT only) |
| 10 | Paper preparation | ⬜ Pending |

---

## Environment

| Item | Value |
|------|-------|
| OS | Windows 11 |
| Python | 3.13.7 (64-bit) — `py -3.13` launcher |
| Virtual env | `venv/` (Python 3.13.7) |
| GPU | Intel Iris Xe (integrated) — **CPU-only inference** |
| CPU | Intel Core i7-1255U — 10 cores / 12 logical |
| RAM | ~16 GB |
| CUDA | Not available |

> **CPU-only note:** All models run on CPU. Inference will be slower than on a
> dedicated GPU. Use YOLO nano (`yolov8n`) or small (`yolov8s`) models to keep
> speed acceptable. Expect ~3–10 FPS on typical 1080p video.

---

## Quick start (after cloning)

```bash
# 1. Create and activate virtual environment
py -3.13 -m venv venv
venv\Scripts\activate   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Milestone 0 verification script
.\venv\Scripts\python.exe tests\test_milestone0.py
```

---

## Running the full pipeline

**Run all milestone tests:**

```powershell
cd "C:\Users\raaji\OneDrive\Desktop\IEEE PROJECT"
.\venv\Scripts\python.exe tests\test_milestone3.py
.\venv\Scripts\python.exe tests\test_milestone4.py
.\venv\Scripts\python.exe tests\test_milestone5.py
.\venv\Scripts\python.exe tests\test_milestone6.py
.\venv\Scripts\python.exe tests\test_milestone7.py
.\venv\Scripts\python.exe tests\test_milestone8.py
.\venv\Scripts\python.exe tests\test_milestone9.py
```

**Run integration test (full pipeline on synthetic scenario):**

```powershell
.\venv\Scripts\python.exe tests\test_integration.py
```

**Run pipeline directly:**

```powershell
.\venv\Scripts\python.exe run_pipeline.py
```

---

## Viewing outputs

**Dashboard:**

Open `outputs/dashboard_preview.html` in a web browser.

**Contact sheets:**

- Frame extraction: `outputs/frames/milestone1_frame_grid.jpg`
- Detection annotations: `outputs/frames/milestone2_detection_grid.jpg`
- Tracking annotations: `outputs/frames/milestone3_track_grid.jpg`

**Heatmaps:**

- Object heatmap: `outputs/heatmaps/object_heatmap_gt_scenario.jpg`
- Person heatmap: `outputs/heatmaps/person_heatmap_gt_scenario.jpg`

**Event logs:**

- CSV: `outputs/logs/events_gt_scenario.csv`
- SQLite: `outputs/logs/events_gt_scenario.sqlite`

**Milestone reports:**

See `experiments/results/` for detailed reports on each milestone.

---

---

## Repository layout

```
office-object-monitoring/
  README.md               ← this file
  requirements.txt        ← pinned Python dependencies
  .gitignore
  run_pipeline.py         ← Main pipeline entry point
  configs/                ← YAML config files per milestone
  data/
    README.md             ← dataset sources and permissions
    raw/                  ← original authorized video clips (NOT committed)
    processed/            ← extracted frames, resized video
    annotations/          ← ground-truth event CSVs
  src/
    video_io.py           ← Milestone 1
    detector.py           ← Milestone 2
    tracker.py            ← Milestone 3
    desk_roi.py           ← Milestone 4
    inventory.py          ← Milestone 4
    event_logic.py        ← Milestone 5
    person_object_association.py  ← Milestone 6
    heatmap.py            ← Milestone 7
    event_log.py          ← Milestone 8
    dashboard.py          ← Milestone 8
    synthetic_gt.py       ← Ground-truth box generator
    config.py             ← Config loader
    pipeline.py           ← Full pipeline orchestrator
    evaluate.py           ← Evaluation metrics
    export_static_review.py ← Static review exporter
  tests/
    test_milestone0.py    ← environment verification
    test_milestone1.py    ← video processing
    test_milestone2.py    ← object detection
    test_milestone3.py    ← tracking
    test_milestone4.py    ← desk ROI + inventory
    test_milestone5.py    ← event logic
    test_milestone6.py    ← person-object association
    test_milestone7.py    ← heatmaps
    test_milestone8.py    ← event logs + dashboard
    test_milestone9.py    ← evaluation
    test_integration.py   ← full pipeline test
    _helpers.py           ← Test utilities
  outputs/
    frames/               ← saved frame images
    event_evidence/       ← evidence frames with annotation overlays
    heatmaps/             ← heatmap images
    logs/                 ← event CSV / SQLite logs
    dashboard_preview.html ← Static HTML dashboard
  experiments/
    configs/              ← experiment parameter files
    results/              ← milestone reports and metrics
  paper/
    tables/               ← metric tables for paper
```

---

## Dataset policy
- Only authorized video may be placed in `data/raw/`.
- Do **not** commit video files, large datasets, or personal data.
- Record dataset source, permissions, and train/val/test split in `data/README.md`.

---

## Current status and limitations

**Status:** All milestones (0-9) are complete and verified on synthetic ground-truth data.

**Critical limitations:**

1. **Synthetic data only.** The pipeline has been tested exclusively on computer-generated synthetic videos with coloured rectangles representing objects. No validation has been performed on real CCTV footage or real office environments.

2. **YOLO returned zero detections on synthetic video.** Milestone 2 confirmed that YOLOv8n detected 0 objects on the synthetic video (expected, since YOLO was trained on real photographs, not flat coloured boxes). All tracking and event detection currently uses ground-truth boxes, not YOLO detections.

3. **No real-world validation.** Metrics (precision=1.0, recall=1.0, F1=1.0) are computed on scripted synthetic events only. These do not represent real-world performance.

4. **Events are candidates, not confirmed theft.** The system flags "moved", "temporarily_absent", and "possible_removal" events. None are labelled as "theft" or "stolen". Human review is required to confirm actual incidents.

5. **No detection mAP.** Mean Average Precision cannot be computed because no real annotated CCTV dataset exists in this repository.

**Research integrity:**
- Synthetic ground-truth tracking demonstrates tracker behaviour only under tested synthetic conditions.
- It does not prove that YOLO detects real objects or that theft can be reliably detected in real CCTV.
- Never invent experimental results, accuracy, detections, citations, or real-world validation.
- Distinguish candidate anomalies from confirmed events.

---

---

## Key references (to verify during Milestone 10)
- Ultralytics YOLO: https://docs.ultralytics.com/
- COCO dataset: https://cocodataset.org/
- MOTChallenge: https://motchallenge.net/
- HICO-DET: https://web.eecs.umich.edu/~ywchao/hico/
- V-COCO: https://github.com/s-gupta/v-coco
