"""Training-free Heterogeneous Spatial Kernel Consensus (0 extra VLM calls)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .fovea import eval_point

Point = Tuple[float, float]


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def spatial_kernel_consensus(
    proposals: Sequence[Tuple[Sequence[float], float]],
    radius_px: float = 20.0,
) -> Point:
    """Select the highest-support spatial cluster and return its weighted centroid.

    Args:
        proposals: Sequence of ((x, y), weight) tuples in native image pixel coordinates.
        radius_px: Spatial agreement radius in native image pixels (default: 20.0).

    Returns:
        Weighted centroid (x, y) of the winning proposal cluster.
    """
    best_score = -1.0
    best_pt: Point = (float(proposals[0][0][0]), float(proposals[0][0][1]))

    for p, _ in proposals:
        nbrs = [(q, wq) for q, wq in proposals if _dist(p, q) <= radius_px]
        score = sum(wq for _, wq in nbrs)
        if score > best_score:
            best_score = score
            best_pt = (
                sum(q[0] * wq for q, wq in nbrs) / score,
                sum(q[1] * wq for q, wq in nbrs) / score,
            )
    return best_pt


def evaluate_predictions(records: List[Dict[str, object]]) -> Dict[str, object]:
    """Compute official ScreenSpot-Pro micro-average, 6-domain Text/Icon, and size metrics."""
    n = len(records)
    hits = sum(int(r["hit"]) for r in records)
    summary: Dict[str, object] = {
        "n": n,
        "overall_acc": round(100.0 * hits / max(1, n), 2),
        "med_px": round(float(np.median([float(r["dist_px"]) for r in records])), 1),
        "by_group": {},
        "by_ui_type": {},
        "by_size": {},
    }

    by_group: Dict[str, Dict[str, object]] = {}
    for g in sorted(set(str(r["group"]) for r in records)):
        sub = [r for r in records if r["group"] == g]
        t_sub = [r for r in sub if r["ui_type"] == "text"]
        i_sub = [r for r in sub if r["ui_type"] == "icon"]
        by_group[g] = {
            "n": len(sub),
            "text": round(100.0 * sum(int(r["hit"]) for r in t_sub) / max(1, len(t_sub)), 2),
            "icon": round(100.0 * sum(int(r["hit"]) for r in i_sub) / max(1, len(i_sub)), 2),
            "avg": round(100.0 * sum(int(r["hit"]) for r in sub) / max(1, len(sub)), 2),
        }
    summary["by_group"] = by_group

    by_ui: Dict[str, Dict[str, object]] = {}
    for u in sorted(set(str(r["ui_type"]) for r in records)):
        sub = [r for r in records if r["ui_type"] == u]
        by_ui[u] = {
            "n": len(sub),
            "acc": round(100.0 * sum(int(r["hit"]) for r in sub) / max(1, len(sub)), 2),
        }
    summary["by_ui_type"] = by_ui

    by_size: Dict[str, Dict[str, object]] = {}
    for sz in ["tiny", "small", "medium"]:
        sub = [r for r in records if r.get("size_bucket") == sz]
        if sub:
            by_size[sz] = {
                "n": len(sub),
                "acc": round(100.0 * sum(int(r["hit"]) for r in sub) / len(sub), 2),
            }
    summary["by_size"] = by_size
    return summary
