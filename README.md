# DVB-Fovea: Training-Free Cross-Model Foveal Saccade & Spatial Kernel Consensus for 4K GUI Grounding

[![Benchmark](https://img.shields.io/badge/ScreenSpot--Pro-74.38%25%20(N%3D1581)-brightgreen)](https://gui-agent.github.io/grounding-leaderboard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DVB-Fovea** is a lightweight, **training-free** inference framework for high-resolution (2K–5K) desktop GUI grounding. By combining **1:1 native-resolution foveal saccades**, **Cross-Model Foveal Saccade** (pairing a general VLM for macro semantic navigation with a lightweight GRPO GUI specialist for micro icon localization), and **zero-extra-call Spatial Kernel Consensus**, DVB-Fovea reaches **74.38% micro-average accuracy (`1,176 / 1,581`, `6.0px` median error)** on the full official **ScreenSpot-Pro** benchmark using only **consumer local hardware** (1× RTX 4090 24GB + 1× Mac Mini 24GB).

---

## Key Highlights

- **+7.02pp over strong 27B raw VLM** on the full 1,581-sample ScreenSpot-Pro benchmark (`67.36%` → **`74.38%`**), outperforming `Qwen3.5-122B-A10B` (`70.4%`) and `Holo1.5-72B` (`63.25%`) without any fine-tuning.
- **Cross-Model Foveal Saccade (`27B_S0 → Holo1.5-3B`)** lifts a 3B GUI grounder (`Holo1.5-3B`) from `51.93%` → `58.76%` (self-fovea) → **`63.00%`** (**+11.07pp**), matching the 24× larger `Holo1.5-72B` (`63.25%`) on the full 1,581-sample benchmark.
- **Zero VLM Self-Judge Calls**: Our ablation on stratified `N=150` shows unanchored side-by-side VLM judges hurt accuracy (`78.0% → 71.3%`), whereas pure non-parametric **Spatial Kernel Consensus (`R=20px`)** runs in `<1ms` on CPU and is insensitive to radius (`74.0%–74.57%` across `R = 15–30px`).
- **100% Consumer Local Hardware**: Zero cloud API calls; full 1,581-sample predictions and per-domain breakdowns are included in `results/`.

---

## Architecture

```text
Full-Resolution 4K/5K Screenshot (W × H) + Natural Language Instruction
   │
   ├──► [Macro VLM: Qwen3.8-27B (Q4_K_M, RTX 4090)]
   │      ├─ S0 (2560px Visual CoT Overview)      ──► p27_0  (67.36%)
   │      └─ S1 (36% 1:1 Native 4K Foveal Crop)   ──► p27_1  (72.74%)
   │
   ├──► [GRPO GUI Specialist: Holo1.5-3B (bf16, CUDA / Apple MPS)]
   │      ├─ S0 (2560px Global Overview)          ──► ph_0   (51.93%)
   │      ├─ S1 (36% 1:1 Self-Fovea Crop)         ──► ph_1   (58.76%)
   │      └─ Cross-Fovea (36% 1:1 around p27_0)   ──► ph_c   (63.00%)
   │
   ├──► [Lightweight VLM: Qwen3.5-9B-4bit (MLX, Mac Mini)]
   │      ├─ S0 (2560px Global Overview)          ──► p9_0   (50.66%)
   │      └─ S1 (36% 1:1 Native 4K Foveal Crop)   ──► p9_1   (57.69%)
   │
   ▼
[5-Proposal Spatial Kernel Consensus (CPU <1ms, R = 20px)]
   Proposals: {(p27_1, 2.2), (ph_c, 1.6), (ph_1, 1.3), (p27_0, 1.2), (p9_1, 1.1)}
   Output: Weighted centroid of highest-support spatial cluster ──► 74.38% (MedPx = 6.0px)
```

---

## Full Official ScreenSpot-Pro Results (N = 1,581)

### 1. Component Ablation (Full 1,581 Tasks)

| Model / Pipeline | Raw `S0` | + Self-Fovea `S1` | + Cross-Fovea / Consensus | Net Gain |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B-4bit` | 50.66% | **57.69%** | — | +7.03pp |
| `Holo1.5-3B` | 51.93% | 58.76% | **63.00%** (`27B_S0 → Holo1.5-3B`) | **+11.07pp** |
| `Qwen3.8-27B` | 67.36% | **72.74%** | — | +5.38pp |
| **DVB-Fovea (5-Prop Kernel, `R=20px`)** | — | — | **74.38%** (`1,176 / 1,581`) | **+7.02pp vs 27B Raw** |
| *3-Model Oracle Union* | — | — | *85.58% (`1,353 / 1,581`)* | — |

### 2. Domain & Element Breakdown (`74.38%`, N = 1,581)

| Domain | Samples | Text | Icon | **Average** |
| :--- | :---: | :---: | :---: | :---: |
| **Office** | 230 | 92.66% | 75.47% | **88.70%** |
| **Dev** | 299 | 92.21% | 63.45% | **78.26%** |
| **OS** | 196 | 83.18% | 64.04% | **74.49%** |
| **Scientific** | 254 | 86.11% | 55.45% | **72.83%** |
| **Creative** | 341 | 81.82% | 49.65% | **68.33%** |
| **CAD** | 261 | 74.11% | 43.75% | **66.67%** |
| **Overall (Micro-Avg)** | **1,581** | **84.65%** (977) | **57.78%** (604) | **74.38%** |

- **By Target Size**: `tiny (<=24px, n=835)` **71.26%** | `small (24–40px, n=502)` **77.69%** | `medium (>40px, n=244)` **78.28%**.
- **Median Center Error**: **6.0 px** on native 2K–5K screenshots.

---

## Quickstart & Reproduction

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Full Official ScreenSpot-Pro (1,581 Samples)
```bash
python scripts/prepare_screenspot_pro.py --out_dir data/screenspot_pro_full
```

### 3. Run Inference (Supports `--resume`)
```bash
# Stage 1: Macro VLM (e.g., Ollama qwen3.8:27b)
python scripts/run_vlm_s0s1.py \
  --bench_dir data/screenspot_pro_full \
  --backend ollama --base_url http://127.0.0.1:11434 --model qwen3.8:27b \
  --out_jsonl runs/r27_s0s1.jsonl --resume

# Stage 2: GRPO GUI Specialist with Cross-Model Foveal Saccade (CUDA or Apple MPS)
python scripts/run_holo_cross_fovea.py \
  --bench_dir data/screenspot_pro_full \
  --model_path Hcompany/Holo1.5-3B \
  --anchor_jsonl runs/r27_s0s1.jsonl \
  --out_jsonl runs/r_holo_full.jsonl --resume

# Stage 3 (Optional, parallel): Secondary VLM (OpenAI-compatible / MLX server)
python scripts/run_vlm_s0s1.py \
  --bench_dir data/screenspot_pro_full \
  --backend openai --base_url http://127.0.0.1:8090 --model Qwen3.5-9B-4bit \
  --out_jsonl runs/r9_s0s1.jsonl --resume
```

### 4. Fuse & Evaluate
```bash
python scripts/fuse_and_eval.py \
  --bench_dir data/screenspot_pro_full \
  --r27_jsonl runs/r27_s0s1.jsonl \
  --holo_jsonl runs/r_holo_full.jsonl \
  --r9_jsonl runs/r9_s0s1.jsonl \
  --radius_px 20.0 --out_dir results
```

---

## Repository Structure

```text
dvb-fovea-grounding/
├── dvb_fovea/
│   ├── prompts.py                 # Qwen Visual CoT / <tool_call> & Holo1.5 schemas + parsers
│   ├── fovea.py                   # 1:1 native 4K foveal cropping & point-in-box evaluation
│   ├── consensus.py               # 5-Proposal Spatial Kernel Consensus & ScreenSpot-Pro metrics
│   └── backends.py                # Ollama, OpenAI-compatible, and local PyTorch Holo1.5 backends
├── scripts/
│   ├── prepare_screenspot_pro.py  # Full 1,581-sample dataset downloader
│   ├── run_vlm_s0s1.py            # S0 + S1 runner with --resume
│   ├── run_holo_cross_fovea.py    # Holo1.5-3B S0 + S1 + Cross-Fovea runner (CUDA / MPS)
│   └── fuse_and_eval.py           # Final consensus fusion & official metric generation
├── results/
│   ├── summary_1581.json          # Verified official 1,581-sample metrics (74.38%)
│   └── official_predictions_1581.json  # Complete 1,581-sample predictions
└── leaderboard/
    ├── screenspot_pro.yaml        # Hugging Face .eval_results YAML
    └── PR_TEMPLATE.md             # Ready-to-submit GitHub PR description
```

---

## Citation

If you find DVB-Fovea useful in your research or computer-use agent pipeline, please cite:

```bibtex
@misc{dvbfovea2026,
  title={DVB-Fovea: Training-Free Cross-Model Foveal Saccade and Spatial Kernel Consensus for 4K GUI Grounding},
  year={2026},
  note={ScreenSpot-Pro Full 1,581 Official Evaluation: 74.38\%}
}
```
