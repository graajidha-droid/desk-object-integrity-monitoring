"""
Milestone 6 — associate an object-state event with a nearby person track.

Proximity alone is not identity and is not proof of theft.
If zero or several people are nearby, the label is "uncertain".
"""

from __future__ import annotations

from src.event_logic import Event
from src.tracker import Track


def _dist(ax, ay, bx, by) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def associate_event(
    event: Event,
    recent_person_tracks: list[tuple[int, Track]],
    proximity_px: float = 140,
    event_frame: int | None = None,
) -> Event:
    """
    recent_person_tracks: list of (frame_index, person Track) within a time window.
    """
    event.attribution_label = "uncertain"
    event.person_track_id = None
    event.attribution_confidence = 0.0

    if event.event_type in ("unusual",):
        event.note += " Person attribution not attempted for unusual items."
        return event

    nearby: list[tuple[float, Track, int]] = []
    for fi, tr in recent_person_tracks:
        if tr.kind != "person":
            continue
        d = _dist(event.evidence_cx, event.evidence_cy, *tr.centre)
        if d <= proximity_px:
            nearby.append((d, tr, fi))

    unique_ids = {t.track_id for _, t, _ in nearby}
    if len(unique_ids) == 1:
        d, tr, _ = min(nearby, key=lambda x: x[0])
        conf = max(0.2, min(0.85, 1.0 - d / (proximity_px * 1.5)))
        event.person_track_id = tr.track_id
        event.attribution_label = f"track_{tr.track_id}"
        event.attribution_confidence = round(conf, 3)
        event.note += (
            f" One person track (ID {tr.track_id}, {tr.name}) within {d:.0f}px. "
            "Association is evidence for review, not identity or guilt."
        )
    elif len(unique_ids) > 1:
        event.attribution_label = "uncertain"
        event.attribution_confidence = 0.0
        event.note += (
            f" {len(unique_ids)} person tracks nearby; person attribution uncertain."
        )
    else:
        event.note += " No person track nearby; person attribution uncertain."
    return event
