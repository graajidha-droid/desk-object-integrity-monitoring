from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def record(log: dict, name: str, ok: bool, detail: str = "") -> bool:
    tag = "[PASS]" if ok else "[FAIL]"
    print(f"  {tag}  {name}" + (f"  ({detail})" if detail else ""))
    log.setdefault("tests", []).append({"name": name, "passed": bool(ok), "detail": detail})
    return bool(ok)


def save_log(log: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, indent=2), encoding="utf-8")


def make_grid(img_paths: list[Path], grid_path: Path, cols: int = 5, thumb_w: int = 320) -> None:
    thumbs = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        thumb = cv2.resize(img, (thumb_w, int(thumb_w * h / w)))
        thumbs.append(thumb)
    if not thumbs:
        return
    rows_needed = (len(thumbs) + cols - 1) // cols
    while len(thumbs) < rows_needed * cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[r * cols:(r + 1) * cols]) for r in range(rows_needed)]
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
