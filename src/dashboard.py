"""Streamlit dashboard for synthetic runs and real desk reviews."""

from pathlib import Path
import json

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def main():
    st.set_page_config(page_title="Desk Object Monitoring", layout="wide")
    st.title("Desk-level object integrity monitor")
    st.caption("Candidate alerts require visual review. Person associations indicate proximity.")
    real_runs = {
        folder.name: folder for folder in sorted((OUT / "frames").glob("real_*"))
        if (folder / "events.csv").is_file() and (folder / "summary.json").is_file()
    }
    synthetic = "Synthetic scenario (ground truth)"
    run = st.selectbox("Run", [*reversed(real_runs), synthetic])
    if run == synthetic:
        event_csv = OUT / "logs" / "events_gt_scenario.csv"
        track_dir = OUT / "frames" / "tracks_gt_scenario"
        heatmaps = {kind: OUT / "heatmaps" / f"{kind}_heatmap_gt_scenario.jpg"
                    for kind in ("object", "person")}
        summary = {}
        st.info("Synthetic scenario powered by labelled ground-truth boxes.")
    else:
        folder = real_runs[run]
        event_csv = folder / "events.csv"
        track_dir = folder / "annotated"
        heatmaps = {kind: folder / f"{kind}_heatmap.jpg" for kind in ("object", "person", "event")}
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        st.info("Real footage reviewed with YOLOv8n. Event accuracy requires reference annotations.")
        if summary.get("profile", {}).get("phone_locator"):
            st.caption("This camera profile tracks the phone with a calibrated shape check.")

    overview, history, tracks, spatial = st.tabs(["Overview", "Event history", "Annotated frames", "Heatmaps"])
    events = pd.read_csv(event_csv) if event_csv.is_file() else pd.DataFrame()
    fps = summary.get("metadata", {}).get("fps", 25)
    with overview:
        st.metric("Candidate events", len(events))
        if summary:
            st.metric("Sampled frames", summary.get("sampled", 0))
            if "registered" in summary:
                st.metric("Frames aligned to the desk", summary["registered"])
            inventory = summary.get("baseline", {}).get("items", [])
            if inventory:
                st.subheader("Baseline inventory")
                st.dataframe(inventory, width="stretch")

    with history:
        if events.empty:
            st.info("No recorded events for this run.")
        else:
            event_type = st.selectbox("Event type", ["All", *sorted(events.event_type.unique())])
            selected = events if event_type == "All" else events[events.event_type == event_type]
            selected = selected.sort_values("frame_index").assign(seconds=lambda view: view.frame_index / fps)
            columns = ["seconds", "object_class", "event_type", "attribution_label", "note"]
            st.dataframe(selected[columns], width="stretch", hide_index=True)
            st.download_button("Download filtered events", selected.to_csv(index=False), "events.csv", "text/csv")
            if not selected.empty:
                choice = st.selectbox(
                    "Evidence frame", selected.index,
                    format_func=lambda idx: (
                        f"{selected.at[idx, 'seconds']:.2f} s | "
                        f"{selected.at[idx, 'object_class']} | {selected.at[idx, 'event_type']}"
                    ),
                )
                saved = Path(str(selected.at[choice, "evidence_frame"]))
                evidence_dir = OUT / "event_evidence" if run == synthetic else real_runs[run] / "event_evidence"
                image = evidence_dir / saved.name
                if image.is_file():
                    st.image(str(image), width="stretch")
                else:
                    st.info("Evidence image is unavailable.")

    with tracks:
        images = sorted(track_dir.glob("*.jpg"))
        if images:
            image = st.select_slider("Frame", options=images, format_func=lambda path: path.stem)
            st.image(str(image), width="stretch")
        else:
            st.info("No annotated frames available.")

    with spatial:
        present = {kind: path for kind, path in heatmaps.items() if path.is_file()}
        if present:
            for column, (kind, path) in zip(st.columns(len(present)), present.items()):
                column.image(str(path), caption=f"{kind.capitalize()} heatmap", width="stretch")
        else:
            st.info("No heatmaps available.")


if __name__ == "__main__":
    main()
