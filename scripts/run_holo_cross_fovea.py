#!/usr/bin/env python3
"""Run Holo1.5-3B (S0 + Self-Fovea S1 + Cross-Model Foveal Saccade anchored by a macro VLM)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dvb_fovea.backends import LocalHolo15Grounder
from dvb_fovea.fovea import crop_fovea, eval_point


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Holo1.5-3B S0 + S1 + Cross-Fovea on CUDA or Apple MPS.")
    ap.add_argument("--bench_dir", default="data/screenspot_pro_full")
    ap.add_argument("--model_path", default="Hcompany/Holo1.5-3B")
    ap.add_argument("--anchor_jsonl", required=True, help="JSONL from macro VLM (provides p0 for Cross-Fovea)")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--device", default=None, help="cuda, mps, or cpu (auto-detected if omitted)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    bench = Path(args.bench_dir)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    tasks = [json.loads(l) for l in open(bench / "tasks.jsonl", encoding="utf-8") if l.strip()]
    anchors = {r["id"]: r for r in (json.loads(l) for l in open(args.anchor_jsonl, encoding="utf-8") if l.strip())}

    done_ids = set()
    h0 = h1 = hc = 0
    if args.resume and out_p.exists():
        for l in open(out_p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_ids.add(r["id"])
                h0 += int(r["e0"]["hit"])
                h1 += int(r["e1"]["hit"])
                hc += int(r["e_cross"]["hit"])

    grounder = LocalHolo15Grounder(args.model_path, device=args.device)
    n_done = len(done_ids)
    t_start = time.time()
    print(f"=== Holo1.5-3B Cross-Fovea | device={grounder.device} | resumed={n_done}/{len(tasks)} ===", flush=True)

    with open(out_p, "a", encoding="utf-8") as fout:
        for t in tasks:
            if t["id"] in done_ids:
                continue
            img = Image.open(bench / t["image"]).convert("RGB")

            # S0: Global overview
            p0x, p0y = grounder.localize(img, t["instruction"], rmax=2560)

            # S1: Self-anchored 36% 1:1 native fovea
            c_self, (sx1, sy1, _, _) = crop_fovea(img, p0x, p0y, frac=0.36)
            lx1, ly1 = grounder.localize(c_self, t["instruction"], rmax=1600)
            p1x, p1y = sx1 + lx1, sy1 + ly1

            # Cross-Fovea: 36% 1:1 native fovea anchored by macro VLM p0
            a0 = anchors[t["id"]]["p0"] if t["id"] in anchors else [p0x, p0y]
            c_cross, (cx1, cy1, _, _) = crop_fovea(img, a0[0], a0[1], frac=0.36)
            lcx, lcy = grounder.localize(c_cross, t["instruction"], rmax=1600)
            pcx, pcy = cx1 + lcx, cy1 + lcy

            e0 = eval_point(p0x, p0y, t["bbox"])
            e1 = eval_point(p1x, p1y, t["bbox"])
            ec = eval_point(pcx, pcy, t["bbox"])
            h0 += int(e0["hit"])
            h1 += int(e1["hit"])
            hc += int(ec["hit"])
            n_done += 1

            rec = {
                "id": t["id"],
                "idx": t["idx"],
                "p0": [round(p0x, 1), round(p0y, 1)],
                "p1": [round(p1x, 1), round(p1y, 1)],
                "p_cross": [round(pcx, 1), round(pcy, 1)],
                "e0": e0,
                "e1": e1,
                "e_cross": ec,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if n_done % 25 == 0 or n_done == len(tasks):
                rate = (time.time() - t_start) / max(1, n_done - len(done_ids))
                eta_min = rate * (len(tasks) - n_done) / 60.0
                print(
                    f"  [{n_done:4d}/{len(tasks)}] S0={100*h0/n_done:5.2f}% S1={100*h1/n_done:5.2f}% Cross={100*hc/n_done:5.2f}% | {rate:.2f}s/it | ETA={eta_min:.1f}m",
                    flush=True,
                )

    print(f"DONE Holo1.5-3B ({n_done}/{len(tasks)}): S0={100*h0/n_done:.2f}% S1={100*h1/n_done:.2f}% Cross={100*hc/n_done:.2f}%")


if __name__ == "__main__":
    main()
