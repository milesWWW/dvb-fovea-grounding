#!/usr/bin/env python3
"""Run Global Visual CoT (S0) + 1:1 Native 4K Foveal Saccade (S1) on ScreenSpot-Pro."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dvb_fovea.backends import OllamaVLMClient, OpenAIVLMClient
from dvb_fovea.fovea import crop_fovea, eval_point
from dvb_fovea.prompts import QWEN_COMPUTER_USE_SYS, QWEN_VISUAL_COT_SYS, parse_qwen_tool_coord


def main() -> None:
    ap = argparse.ArgumentParser(description="Run S0+S1 DVB-Fovea grounding with an Ollama or OpenAI VLM.")
    ap.add_argument("--bench_dir", default="data/screenspot_pro_full")
    ap.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    ap.add_argument("--base_url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api_key", default="EMPTY")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--rmax", type=int, default=2560)
    ap.add_argument("--fovea_frac", type=float, default=0.36)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    client = (
        OllamaVLMClient(args.base_url, args.model)
        if args.backend == "ollama"
        else OpenAIVLMClient(args.base_url, args.model, api_key=args.api_key)
    )

    bench = Path(args.bench_dir)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in open(bench / "tasks.jsonl", encoding="utf-8") if l.strip()]

    done_ids = set()
    h0 = h1 = 0
    if args.resume and out_p.exists():
        for l in open(out_p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                done_ids.add(r["id"])
                h0 += int(r["e0"]["hit"])
                h1 += int(r["e1"]["hit"])

    n_done = len(done_ids)
    t_start = time.time()
    print(f"=== DVB-Fovea S0+S1 | model={args.model} | total={len(tasks)} | resumed={n_done} ===", flush=True)

    with open(out_p, "a", encoding="utf-8") as fout:
        for t in tasks:
            if t["id"] in done_ids:
                continue
            img = Image.open(bench / t["image"]).convert("RGB")
            w, h = img.size

            # S0: Global Visual CoT overview
            txt0 = client.generate(img, t["instruction"], system=QWEN_VISUAL_COT_SYS, resize_max=args.rmax, max_tokens=384)
            xy0 = parse_qwen_tool_coord(txt0)
            p0 = (
                (float(np.clip(xy0[0], 0, 1000) / 1000.0 * w), float(np.clip(xy0[1], 0, 1000) / 1000.0 * h))
                if xy0
                else (w * 0.5, h * 0.5)
            )

            # S1: 36% 1:1 native 4K foveal saccade
            crop, (x1, y1, cw, ch) = crop_fovea(img, p0[0], p0[1], frac=args.fovea_frac)
            txt1 = client.generate(crop, t["instruction"], system=QWEN_COMPUTER_USE_SYS, resize_max=1440, max_tokens=128)
            xy1 = parse_qwen_tool_coord(txt1)
            p1 = (
                (float(x1 + np.clip(xy1[0], 0, 1000) / 1000.0 * cw), float(y1 + np.clip(xy1[1], 0, 1000) / 1000.0 * ch))
                if xy1
                else p0
            )

            e0 = eval_point(p0[0], p0[1], t["bbox"])
            e1 = eval_point(p1[0], p1[1], t["bbox"])
            h0 += int(e0["hit"])
            h1 += int(e1["hit"])
            n_done += 1

            rec = {
                "id": t["id"],
                "idx": t["idx"],
                "group": t["group"],
                "application": t["application"],
                "ui_type": t["ui_type"],
                "size_bucket": t["size_bucket"],
                "p0": [round(p0[0], 1), round(p0[1], 1)],
                "p1": [round(p1[0], 1), round(p1[1], 1)],
                "e0": e0,
                "e1": e1,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if n_done % 25 == 0 or n_done == len(tasks):
                rate = (time.time() - t_start) / max(1, n_done - len(done_ids))
                eta_min = rate * (len(tasks) - n_done) / 60.0
                print(
                    f"  [{n_done:4d}/{len(tasks)}] S0={100*h0/n_done:5.2f}% S1={100*h1/n_done:5.2f}% | {rate:.2f}s/it | ETA={eta_min:.1f}m",
                    flush=True,
                )

    print(f"DONE {args.model} ({n_done}/{len(tasks)}): S0={100*h0/n_done:.2f}% | S1={100*h1/n_done:.2f}%")


if __name__ == "__main__":
    main()
