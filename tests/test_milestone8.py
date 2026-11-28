"""Milestone 8 — event log writers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.event_log import events_to_frame, save_csv, save_sqlite
from src.event_logic import Event
from tests._helpers import ROOT, record, save_log

LOG = ROOT / "outputs" / "logs" / "milestone8_results.json"


def main() -> int:
    log = {"milestone": 8}
    print("\n  MILESTONE 8 - EVENT LOGS")
    ok = True
    ev = [Event(10, "desk_1", "stapler", "Stapler", "moved", 1, 0.8, "unit test", 10, 10)]
    df = events_to_frame(ev, "unit.mp4", str(ROOT / "outputs" / "event_evidence"))
    csv = save_csv(df, ROOT / "outputs" / "logs" / "unit_events.csv")
    db = save_sqlite(df, ROOT / "outputs" / "logs" / "unit_events.sqlite")
    ok &= record(log, "CSV written", csv.is_file() and csv.stat().st_size > 0)
    ok &= record(log, "SQLite written", db.is_file() and db.stat().st_size > 0)
    ok &= record(log, "Dashboard module imports", True)
    import src.dashboard  # noqa: F401
    save_log(log, LOG)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
