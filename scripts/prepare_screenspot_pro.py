#!/usr/bin/env python3
"""Download the full 1,581-sample ScreenSpot-Pro benchmark from Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import snapshot_download
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare full 1,581 ScreenSpot-Pro dataset.")
    ap.add_argument("--out_dir", default="data/screenspot_pro_full", help="Output directory")
    ap.add_argument("--endpoint", default="https://huggingface.co", help="HF Hub endpoint or mirror")
    ap.add_argument("--workers", type=int, default=12, help="Parallel download threads")
    args = ap.parse_args()

    base = Path(args.out_dir)
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    snapshot_download(
        repo_id="likaixin/ScreenSpot-Pro",
        repo_type="dataset",
        allow_patterns=["annotations/*.json"],
        local_dir=str(raw),
        endpoint=args.endpoint,
    )

    ann_files = sorted((raw / "annotations").glob("*.json"))
    all_items = []
    for af in ann_files:
        for it in json.loads(af.read_text(encoding="utf-8")):
            d = dict(it)
            d["_app_file"] = af.stem
            all_items.append(d)

    needed_imgs = sorted(set(it["img_filename"] for it in all_items))
    print(f"Found {len(all_items)} tasks across {len(ann_files)} apps ({len(needed_imgs)} images).", flush=True)

    session = requests.Session()
    done = 0
    failed = []

    def _download(img_fn: str) -> None:
        nonlocal done
        dst = raw / "images" / img_fn
        if not dst.exists() or dst.stat().st_size < 1000:
            dst.parent.mkdir(parents=True, exist_ok=True)
            url = (
                f"{args.endpoint.rstrip('/')}/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
                + urllib.parse.quote(img_fn)
            )
            for att in range(3):
                try:
                    r = session.get(url, timeout=60, allow_redirects=True)
                    if r.status_code == 200 and len(r.content) > 1000:
                        tmp = dst.with_suffix(".tmp")
                        tmp.write_bytes(r.content)
                        tmp.replace(dst)
                        break
                except Exception:
                    time.sleep(1.0 * (att + 1))
            if not dst.exists() or dst.stat().st_size < 1000:
                failed.append(img_fn)
        done += 1
        if done % 100 == 0 or done == len(needed_imgs):
            print(f"  Images ready: {done}/{len(needed_imgs)} | failed={len(failed)} | {time.time()-t0:.1f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_download, needed_imgs))

    tasks = []
    for i, it in enumerate(all_items):
        rel_img = f"raw/images/{it['img_filename']}"
        full_img = base / rel_img
        if not full_img.exists():
            continue
        with Image.open(full_img) as im:
            w, h = im.size
        bbox = [float(x) for x in it["bbox"]]
        if max(bbox) <= 1.01:
            bbox = [bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h]
        bw, bh = max(1.0, bbox[2] - bbox[0]), max(1.0, bbox[3] - bbox[1])
        ms = min(bw, bh)
        bucket = "tiny" if ms <= 24 else ("small" if ms <= 40 else "medium")
        tasks.append(
            {
                "id": it.get("id", f"ssp_full_{i:04d}"),
                "idx": i,
                "group": it.get("group", it["_app_file"]),
                "application": it.get("application", it["_app_file"]),
                "ui_type": it.get("ui_type", "unknown"),
                "img_filename": it["img_filename"],
                "width": w,
                "height": h,
                "image": rel_img,
                "instruction": it["instruction"],
                "bbox": [round(x, 1) for x in bbox],
                "size_bucket": bucket,
            }
        )

    out_jsonl = base / "tasks.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Prepared {len(tasks)}/{len(all_items)} tasks -> {out_jsonl} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
