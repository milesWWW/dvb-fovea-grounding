# DVB-Fovea: Training-Free Multi-Resolution Cross-Model Foveal Saccade & Spatial Kernel Consensus for 4K GUI Grounding

[![Benchmark](https://img.shields.io/badge/ScreenSpot--Pro-80.52%25%20(N%3D1581)-brightgreen)](https://gui-agent.github.io/grounding-leaderboard/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DVB-Fovea** is a lightweight, **training-free** inference framework for high-resolution (2K–5K) desktop GUI grounding. By combining **1:1 native-resolution foveal saccades**, **Cross-Model Foveal Saccade** (pairing a macro VLM with specialized GUI grounders), and **zero-extra-call Spatial Kernel Consensus**, DVB-Fovea reaches **80.52% micro-average accuracy (`1,273 / 1,581`, `3.8px` median error)** on the full official **ScreenSpot-Pro** benchmark using only **consumer local hardware** (1× RTX 4090 24GB + 1× Mac Mini 24GB; single-4090-only achieves **80.33%**).

---

## Key Highlights

- **80.52% Full Official ScreenSpot-Pro (`1,273 / 1,581`)** — **+5.88pp** over single-model `Indeed-UI-8B@3072` (`74.64%`) and **+13.16pp** over `Qwen3.8-27B` raw (`67.36%`) on consumer 24GB hardware, surpassing `Holo2-235B-A22B` (`78.49%`), `MAI-UI-32B` (`77.46%`), and `AdaZoom-GUI-4B + Qwen3.5-397B` (`76.79%`).
- **Single-4090-Only (`80.33%`) & No-27B Edge Mode (`76.60%`)**: Dropping the Mac Mini (`Qwen3.5-9B`) retains **80.33%** (`1,270 / 1,581`) on a single 24GB RTX 4090; dropping `27B` entirely still reaches **76.60%** (`1,211 / 1,581`).
- **Zero VLM Self-Judge Calls**: Pure non-parametric **Spatial Kernel Consensus (`R=20px`)** runs in `<1ms` on CPU and is insensitive to radius (`80.14%–80.52%` across `R = 15–25px`, step & Gaussian kernels).
- **100% Reproducible**: Full code and all 1,581 item-by-item predictions are included in `results/`.

---

## Architecture

```text
Full-Resolution 4K/5K Screenshot (W × H) + Natural Language Instruction
   │
   ├──► [GUI Specialist: Indeed-UI-8B (bf16 + SDPA, 1× RTX 4090)]
   │      ├─ Multi-Res Overview S0 (@3072px & @2560px)   ──► p_ind3_0, p_ind2_0
   │      └─ 50% 1:1 Native Foveal Saccade S1            ──► p_ind3_1, p_ind2_1 (74.64%)
   │
   ├──► [Macro VLM: Qwen3.8-27B (Q4_K_M, 1× RTX 4090)]
   │      ├─ S0 (2560px Visual CoT Overview)              ──► p27_0  (67.36%)
   │      └─ S1 (36% 1:1 Native 4K Foveal Crop)           ──► p27_1  (72.74%)
   │
   ├──► [GRPO GUI Specialist: Holo1.5-3B (bf16, CUDA / Apple MPS)]
   │      ├─ S1 (36% 1:1 Self-Fovea Crop)                 ──► ph_1   (58.76%)
   │      └─ Cross-Fovea (36% 1:1 around p27_0)           ──► ph_c   (63.00%)
   │
   ├──► [Lightweight VLM: Qwen3.5-9B-4bit (MLX, Optional)]
   │      └─ S1 (36% 1:1 Native 4K Foveal Crop)           ──► p9_1   (57.69%)
   │
   ▼
[9-Proposal Spatial Kernel Consensus (CPU <1ms, R = 20px)]
   Output: Weighted centroid of highest-support spatial cluster ──► 80.52% (MedPx = 3.8px)
```

---

## Full Official ScreenSpot-Pro Results (N = 1,581)

### 1. Progressive System Ablation (Full 1,581 Tasks)

| Configuration | Overall | Text | Icon | Median Error |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B-4bit` (`S0 → S1`) | `50.66% →` **57.69%** | — | — | — |
| `Holo1.5-3B` (`S0 → S1 → Cross-Fovea`) | `51.93% → 58.76% →` **63.00%** | — | — | — |
| `Qwen3.8-27B` (`S0 → S1`) | `67.36% →` **72.74%** | — | — | — |
| `Indeed-UI-8B` (`bf16@3072`, `S0 → S1`) | `69.39% →` **74.64%** | — | — | — |
| `DVB-Fovea v1` (`27B + HoloCross + 9B`) | **74.38%** (`1,176/1,581`) | 84.65% | 57.78% | 6.0px |
| `DVB-Fovea v2 (No-27B)` (`Indeed + Holo + 9B`) | **76.60%** (`1,211/1,581`) | — | — | 4.1px |
| `DVB-Fovea v2 (Single-4090 Only)` (`Indeed + 27B + Holo`) | **80.33%** (`1,270/1,581`) | — | — | 3.8px |
| **`DVB-Fovea v2 (Full Multi-Res)`** | **80.52%** (`1,273/1,581`) | **90.38%** | **64.57%** | **3.8px** |

### 2. Domain & Element Breakdown (`80.52%`, N = 1,581)

| Domain | Samples | Text | Icon | **Average** |
| :--- | :---: | :---: | :---: | :---: |
| **Office** | 230 | 95.48% | 75.47% | **90.87%** |
| **Dev** | 299 | 94.16% | 75.17% | **84.95%** |
| **Scientific** | 254 | 90.97% | 61.82% | **78.35%** |
| **CAD** | 261 | 85.79% | 54.69% | **78.16%** |
| **OS** | 196 | 87.85% | 62.92% | **76.53%** |
| **Creative** | 341 | 88.38% | 57.34% | **75.37%** |
| **Overall (Micro-Avg)** | **1,581** | **90.38%** (977) | **64.57%** (604) | **80.52%** |

- **By Target Size**: `tiny (<=24px, n=835)` **77.25%** | `small (24–40px, n=502)` **83.07%** | `medium (>40px, n=244)` **86.48%**.
- **Verification**: `results/official_predictions_1581.json` (`SHA-256: 7a4d56dfeb06387b00f22939020fff4821e8638ffa3c5531aeb96ecbc7f803f0`).

---

## Quickstart & Reproduction

```bash
pip install -r requirements.txt
python scripts/prepare_screenspot_pro.py --out_dir data/screenspot_pro_full
```

See `scripts/` for full `--resume`-capable runners (`run_vlm_s0s1.py`, `run_holo_cross_fovea.py`, `fuse_and_eval.py`).

## Citation

```bibtex
@misc{dvbfovea2026,
  title={DVB-Fovea: Training-Free Multi-Resolution Cross-Model Foveal Saccade and Spatial Kernel Consensus for 4K GUI Grounding},
  year={2026},
  note={ScreenSpot-Pro Full 1,581 Official Evaluation: 80.52\%}
}
```
