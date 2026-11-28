"""Milestone 8 — CSV + SQLite event records."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.event_logic import Event

COLUMNS = [
    "video_id", "frame_index", "desk_id", "object_class", "object_name",
    "event_type", "track_id", "event_confidence", "person_track_id",
    "attribution_confidence", "attribution_label", "evidence_frame", "note",
]


def events_to_frame(events: list[Event], video_id: str, evidence_dir: str = "") -> pd.DataFrame:
    rows = []
    for e in events:
        d = e.to_dict()
        d["video_id"] = video_id
        d["evidence_frame"] = str(Path(evidence_dir) / f"event_{e.event_type}_{e.object_name}_{e.frame_index:06d}.jpg")
        rows.append({k: d.get(k) for k in COLUMNS})
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame(rows)


def save_csv(df: pd.DataFrame, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def save_sqlite(df: pd.DataFrame, path: Path | str, table: str = "events") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    df.to_sql(table, conn, if_exists="replace", index=False)
    conn.close()
    return p
