#!/usr/bin/env python3
"""Fuse multi-model proposals with 5-Proposal Spatial Kernel Consensus and evaluate on ScreenSpot-Pro."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dvb_fovea.consensus import evaluate_predictions, spatial_kernel_consensus
from dvb_fovea.fovea import eval_point


def main() -> None:
    ap = argparse.ArgumentParser(description="Fuse multi-model proposals and compute official ScreenSpot-Pro metrics.")
    ap.add_argument("--bench_dir", default="data/screenspot_pro_full")
    ap.add_argument("--r27_jsonl", required=True, help="Primary macro VLM S0+S1 JSONL (e.g., Qwen3.8-27B)")
    ap.add_argument("--holo_jsonl", required=True, help="Holo1.5-3B S0+S1+Cross-Fovea JSONL")
    ap.add_argument("--r9_jsonl", default=None, help="Optional secondary VLM S0+S1 JSONL (e.g., Qwen3.5-9B)")
    ap.add_argument("--radius_px", type=float, default=20.0)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    bench = Path(args.bench_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(l) for l in open(bench / "tasks.jsonl", encoding="utf-8") if l.strip()]
    r27 = {r["id"]: r for r in (json.loads(l) for l in open(args.r27_jsonl, encoding="utf-8") if l.strip())}
    rh = {r["id"]: r for r in (json.loads(l) for l in open(args.holo_jsonl, encoding="utf-8") if l.strip())}
    r9 = (
        {r["id"]: r for r in (json.loads(l) for l in open(args.r9_jsonl, encoding="utf-8") if l.strip())}
        if args.r9_jsonl
        else {}
    )

    records = []
    official = []
    for t in tasks:
        tid = t["id"]
        if tid not in r27 or tid not in rh:
            continue
        proposals = [
            (r27[tid]["p1"], 2.2),
            (rh[tid]["p_cross"], 1.6),
            (rh[tid]["p1"], 1.3),
            (r27[tid]["p0"], 1.2),
        ]
        if tid in r9:
            proposals.append((r9[tid]["p1"], 1.1))

        px, py = spatial_kernel_consensus(proposals, radius_px=args.radius_px)
        ev = eval_point(px, py, t["bbox"])
        records.append(
            {
                "id": tid,
                "group": t["group"],
                "ui_type": t["ui_type"],
                "size_bucket": t["size_bucket"],
                "hit": ev["hit"],
                "dist_px": ev["dist_px"],
            }
        )
        official.append(
            {
                "id": tid,
                "img_filename": t["img_filename"],
                "instruction": t["instruction"],
                "pred_point": [round(px, 1), round(py, 1)],
                "bbox": t["bbox"],
                "correct": ev["hit"],
            }
        )

    summary = evaluate_predictions(records)
    (out / "summary_1581.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "official_predictions_1581.json").write_text(json.dumps(official), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
