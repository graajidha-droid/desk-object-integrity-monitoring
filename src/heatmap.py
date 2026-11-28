"""Milestone 7 — spatial activity heatmap from object (or person) centres."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def accumulate(centres: list[tuple[int, int]], height: int, width: int) -> np.ndarray:
    acc = np.zeros((height, width), dtype=np.float32)
    for x, y in centres:
        if 0 <= x < width and 0 <= y < height:
            acc[y, x] += 1.0
    return acc


def render_heatmap(
    acc: np.ndarray,
    background: np.ndarray | None = None,
    blur_ksize: int = 51,
    blur_sigma: float = 12,
) -> np.ndarray:
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(acc, (k, k), blur_sigma)
    if blurred.max() > 0:
        norm = (blurred / blurred.max() * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(blurred, dtype=np.uint8)
    colour = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    if background is None:
        return colour
    bg = background.copy()
    if bg.shape[:2] != colour.shape[:2]:
        bg = cv2.resize(bg, (colour.shape[1], colour.shape[0]))
    return cv2.addWeighted(bg, 0.55, colour, 0.45, 0)


def save_heatmap(image: np.ndarray, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), image)
    return p
