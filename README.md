# Asymmetric Dual-Tower & Layer-12 `v-v` Dual-Readout for Few-Shot Remote Sensing Scene Classification

Lightweight, BiMoRS-free parameter-efficient CLIP ViT-B/16 adaptation framework for **Few-Shot Remote Sensing Base-to-New Generalization**.

## Key Highlights (RSICD 16-Shot, 3-Seed Mean)

| Version | Method Summary | Trainable Params | Inference Speed | Base (%) | New (%) | **H (%)** |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Reproduced BiMoRS (`high_frozen`, lr=0.009) | >1.8M | ~150 img/s | 95.22 | 67.20 | 78.79 |
| Milestone 1 | `rsicd_native768_excl_attr_fusion_8_11_20261209` (best BiMoRS-based) | ~1.8M | ~150 img/s | 96.20 | 71.57 | 82.08 |
| Milestone 2 | `rsicd_0llm_iso_asym_vv12_5_11_20261209` (**0-LLM** pure RS templates) | 0.471M | 764 img/s | 96.96 | 71.00 | 81.97 |
| Milestone 3 | `rsicd_asym_dual_8_11_20261209` (ultra-light 4-layer decoupled) | **0.335M** | **688 img/s** | **96.93** | 71.53 | 82.32 |
| Milestone 4 | `rsicd_asym_dual_5_11_20261209` (7-layer decoupled, `CLS` only) | 0.585M | 631 img/s | 96.80 | 72.00 | 82.58 |
| **Champion** | **`rsicd_asym_vv12_5_11_20261209` (`CLS + v-v` end-to-end)** | **0.585M** | **621 img/s** | **96.78** | **72.64** | **82.99** |
| **+ Gram Whitening** | `asym_vv12_5_11` + Intra-Class Gram Whitening ($\lambda = 0.2$, zero-retrain) | **0.585M** | **621 img/s** | **96.71** | **72.86** | **83.11** |

## Repository Structure

- `EXPERIMENTS.md`: Consolidated experiment log with full 3-seed metrics, ablations, negative controls, LLM description aggregation benchmarks, and checkpoint inventory.
- `src/`: Core CLIP ViT-B/16, Dassl trainer (`train.py`, `trainers/bimors.py`), datasets (`datasets/`), configs (`configs/`), and caption utilities (`gen_caption/`).
- `runner/`: Shared training/evaluation runner helpers (`run.py`, `base_launch.py`, `diagnosis_entry.py`).
- `descriptions/`: Qwen3.7-plus class descriptions (`descriptions.json`, `descriptions_fica.json`) and pre-encoded frozen CLIP text feature cache (`class_features.pt`, 192 KB).
- `experiments/`: Clean `entry.py`, `launch.py`, `protocol.json`, and `comparison.json` for the 5 kept non-duplicate milestone models (binary weights `*.pth.tar` are excluded via `.gitignore` and archived on the training server).
