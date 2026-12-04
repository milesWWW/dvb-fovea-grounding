"""Native 1:1 4K Foveal Saccade cropping and point-in-box evaluation utilities."""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

from PIL import Image


def crop_fovea(
    img: Image.Image,
    cx: float,
    cy: float,
    frac: float = 0.36,
    min_w: int = 640,
    min_h: int = 480,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Crop a native-resolution 1:1 foveal region centered around (cx, cy).

    Returns:
        (cropped_pil_image, (x1, y1, crop_w, crop_h))
    """
    w, h = img.size
    cw = min(w, max(min_w, int(w * frac)))
    ch = min(h, max(min_h, int(h * frac)))
    x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
    y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
    return img.crop((x1, y1, x1 + cw, y1 + ch)), (x1, y1, cw, ch)


def eval_point(px: float, py: float, bbox: Sequence[float]) -> Dict[str, object]:
    """Check whether (px, py) falls inside [x1, y1, x2, y2] and compute center distance."""
    x1, y1, x2, y2 = bbox
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return {
        "hit": bool(hit),
        "dist_px": round(math.hypot(px - cx, py - cy), 1),
    }
