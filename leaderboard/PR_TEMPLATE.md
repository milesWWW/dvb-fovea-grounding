# Submission: DVB-Fovea (74.38% overall on ScreenSpot-Pro, N=1,581)

## Method Summary
- **Method Name**: DVB-Fovea (Cross-Model Foveal Saccade + 5-Proposal Spatial Kernel Consensus)
- **Type**: Training-Free Inference Framework (Open-Weights Local Models)
- **Base Models**:
  - `Qwen3.8-27B` (Q4_K_M via Ollama, 1× RTX 4090 24GB)
  - `Hcompany/Holo1.5-3B` (bf16 via Apple M6 MPS / CUDA)
  - `Qwen3.5-9B-4bit` (MLX, 1× Mac Mini 24GB)
- **Hardware**: 100% consumer local hardware (1× RTX 4090 + 1× Mac Mini), zero fine-tuning, zero VLM self-judge calls.
- **Reproducibility**: Full code and all 1,581 predictions are provided in this repository (`results/official_predictions_1581.json`, `results/summary_1581.json`).

## Full Official ScreenSpot-Pro Results (N = 1,581)

| Method | Dev (Text / Icon / Avg) | Creative (Text / Icon / Avg) | CAD (Text / Icon / Avg) | Scientific (Text / Icon / Avg) | Office (Text / Icon / Avg) | OS (Text / Icon / Avg) | Overall (Text / Icon / Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DVB-Fovea (27B + Holo1.5-3B + 9B)** | 92.21 / 63.45 / **78.26** | 81.82 / 49.65 / **68.33** | 74.11 / 43.75 / **66.67** | 86.11 / 55.45 / **72.83** | 92.66 / 75.47 / **88.70** | 83.18 / 64.04 / **74.49** | 84.65 / 57.78 / **74.38** |

## Component Ablation on Full ScreenSpot-Pro (N = 1,581)
- `Qwen3.5-9B-4bit`: `50.66%` (`S0`) -> **`57.69%`** (`+ DVB-Fovea S1`, `+7.03pp`)
- `Holo1.5-3B`: `51.93%` (`S0`) -> `58.76%` (`+ Self-Fovea S1`, `+6.83pp`) -> **`63.00%`** (`+ Cross-Fovea from 27B_S0`, `+11.07pp`)
- `Qwen3.8-27B`: `67.36%` (`S0`) -> **`72.74%`** (`+ DVB-Fovea S1`, `+5.38pp`)
- **DVB-Fovea 5-Proposal Spatial Kernel Consensus (`R=20px`)**: **`74.38%`** (`1,176 / 1,581`, `+7.02pp` over 27B raw, median error `6.0px`)
