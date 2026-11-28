"""Final integration: generate scenario if needed, run GT pipeline, check outputs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.pipeline import run_pipeline
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "integration_results.json"
SCENARIO = ROOT / "data" / "raw" / "synthetic_desk_scenario.mp4"


def main() -> int:
    log = {"milestone": "integration"}
    print("\n  INTEGRATION - GT SCENARIO PIPELINE")
    ok = True
    if not SCENARIO.is_file():
        import runpy
        runpy.run_path(str(ROOT / "data" / "raw" / "generate_synthetic_scenario.py"),
                       run_name="__main__")
    ok &= record(log, "Scenario video exists", SCENARIO.is_file(), str(SCENARIO))
    summary = run_pipeline(SCENARIO, mode="gt", scene="scenario")
    outs = summary["outputs"]
    for key in ("heatmap_objects", "heatmap_persons", "events_csv", "events_sqlite"):
        p = Path(outs[key])
        ok &= record(log, f"Output exists: {key}", p.is_file() and p.stat().st_size > 0, str(p))
    tracks = list((ROOT / "outputs" / "frames" / "tracks_gt_scenario").glob("*.jpg"))
    ok &= record(log, "Track frames saved", len(tracks) >= 5, f"n={len(tracks)}")
    evidence = list((ROOT / "outputs" / "event_evidence").glob("event_*.jpg"))
    ok &= record(log, "Evidence frames saved", len(evidence) >= 1, f"n={len(evidence)}")
    ok &= record(log, "Pipeline reports GT source", summary["source"] == "ground_truth")
    ok &= record(log, "At least one event logged", summary["n_events"] >= 1, str(summary["event_types"]))
    log["summary"] = {k: summary[k] for k in ("mode", "frames_processed", "n_unique_tracks",
                                              "n_events", "event_types", "outputs")}
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
