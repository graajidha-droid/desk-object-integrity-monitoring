"""Write a static HTML review page so results can be opened without Streamlit."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def export(path: Path | None = None) -> Path:
    path = path or (OUT / "dashboard_preview.html")
    csv = OUT / "logs" / "events_gt_scenario.csv"
    rows = csv.read_text(encoding="utf-8") if csv.is_file() else "(no events csv)"
    imgs = []
    for p in [
        OUT / "heatmaps" / "object_heatmap_gt_scenario.jpg",
        OUT / "heatmaps" / "person_heatmap_gt_scenario.jpg",
        OUT / "frames" / "milestone3_track_grid.jpg",
    ]:
        if p.is_file():
            imgs.append(f'<h3>{p.name}</h3><p>{p}</p><img src="{p.as_uri()}" style="max-width:100%">')
    evidence = list((OUT / "event_evidence").glob("event_*.jpg"))[:8]
    for p in evidence:
        imgs.append(f'<h4>{p.name}</h4><img src="{p.as_uri()}" style="max-width:80%">')
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Desk monitoring — static review</title></head>
<body style="font-family:sans-serif;max-width:1100px;margin:auto">
<h1>Desk object integrity — static review</h1>
<p><b>Synthetic GT pipeline.</b> Boxes are labelled ground truth, not YOLO.
Alerts are not proof of theft. YOLO on synthetic_desk_test: 0 detections / 20 frames.</p>
<h2>Events CSV</h2>
<pre style="white-space:pre-wrap;background:#f4f4f4;padding:8px">{rows}</pre>
{''.join(imgs)}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


if __name__ == "__main__":
    print(export())
