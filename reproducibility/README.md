# External Baseline Reproducibility & Extended Subset Manifests

This directory archives the deterministic extended-subset evaluation manifests and the local reproduction, hardware-profiling, and few-shot transfer evaluation records for the **four official open-source external competitors** (**LAVT**, **RMSIN**, **FIANet**, and **CADFormer**) evaluated in our *Symmetry* manuscript.

> **Data Availability Boundary:** This directory intentionally contains only public RIS-LAD sample-ID manifests and evaluation logs for the four open-source external baselines. Model weights and internal cross-domain fine-tuning records are available from the corresponding author upon reasonable request.

---

## Directory Structure

```text
reproducibility/
├── README.md
├── manifests/
│   └── rislad_subset_manifests.json          # Deterministic RIS-LAD test sample IDs (Figs. 9 & 11)
└── external_baselines/
    ├── rislad_metrics/                       # 20-epoch RIS-LAD re-training & subset metrics (4 JSONs)
    │   ├── LAVT_rislad_metrics.json
    │   ├── RMSIN_rislad_metrics.json
    │   ├── FIANet_rislad_metrics.json
    │   └── CADFormer_rislad_metrics.json
    ├── efficiency_profiles/                  # Unified RTX 3080 Ti CUDA-sync profiling (Table 3, 4 JSONs)
    │   ├── profile_LAVT.json
    │   ├── profile_RMSIN.json
    │   ├── profile_FIANet.json
    │   └── profile_CADFormer.json
    └── fewshot_metrics/                      # 3-seed 100-shot RefSegRS & RRSIS-D transfer (Tables 7–8, 8 JSONs)
        ├── fewshot_RefSegRS_LAVT.json
        ├── fewshot_RefSegRS_CADFormer.json
        ├── fewshot_RefSegRS_RMSIN.json
        ├── fewshot_RefSegRS_FIANet.json
        ├── fewshot_RRSIS-D_LAVT.json
        ├── fewshot_RRSIS-D_CADFormer.json
        ├── fewshot_RRSIS-D_RMSIN.json
        └── fewshot_RRSIS-D_FIANet.json
```

---

## 1. Official Open-Source External Codebases & RIS-LAD Reproduction

All four external competitors were re-trained from scratch on the official RIS-LAD training split (`9,712` samples) for 20 epochs, selected strictly by official validation mIoU (`1,396` samples), and evaluated once on the official test split (`2,763` samples). Methods without publicly available executable code (e.g., SAARN and ASDA) are cited strictly in Table 2 and Figure 6 as literature benchmarks and are excluded from all locally executed experiments.

| Method | Official PyTorch Repository | Best Val Epoch | Test mIoU (%) | Test oIoU (%) | Fig. 9 Small (`n=1,932`) | Fig. 9 Larger (`n=831`) | Fig. 11 Distractor mIoU / P@0.5 (`n=2,297`) | Record |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LAVT** | `https://github.com/yz93/LAVT-RIS` | 19 / 20 | 32.27 | 45.11 | 23.42 | 52.85 | 28.53 / 29.43 | [JSON](external_baselines/rislad_metrics/LAVT_rislad_metrics.json) |
| **RMSIN** | `https://github.com/Lsan2401/RMSIN` | 11 / 20 | 38.94 | 46.34 | 30.67 | 58.17 | 35.61 / 36.48 | [JSON](external_baselines/rislad_metrics/RMSIN_rislad_metrics.json) |
| **FIANet** | `https://github.com/Shaosifan/FIANet` | 18 / 20 | 37.24 | 45.79 | 28.25 | 58.16 | 33.66 / 36.57 | [JSON](external_baselines/rislad_metrics/FIANet_rislad_metrics.json) |
| **CADFormer** | `https://github.com/zxk688/CADFormer` | 19 / 20 | 38.47 | 44.31 | 30.54 | 56.89 | 35.36 / 38.27 | [JSON](external_baselines/rislad_metrics/CADFormer_rislad_metrics.json) |

---

## 2. Single-GPU RTX 3080 Ti Efficiency Profiling (Table 3)

Measured on a single NVIDIA GeForce RTX 3080 Ti (`Python 3.12.3`, `PyTorch 2.8.0+cu128`, `CUDA 12.8`, `cuDNN 9.10.2`, `batch size = 1`, `FP32` with `TF32` disabled, `30` warm-up + `100` explicit `torch.cuda.synchronize()` runs):

| Method | Internal Input | Params (M) | FLOPs (G) | Latency Mean ± Std (ms) | Median (ms) | FPS | Record |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LAVT** | `480 × 480` | 227.74 | 200.91 | 41.57 ± 0.45 | 41.47 | 24.05 | [JSON](external_baselines/efficiency_profiles/profile_LAVT.json) |
| **RMSIN** | `480 × 480` | 240.04 | 205.98 | 50.12 ± 1.10 | 49.75 | 19.95 | [JSON](external_baselines/efficiency_profiles/profile_RMSIN.json) |
| **FIANet** | `480 × 480` | 256.17 | 217.25 | 68.48 ± 1.33 | 68.08 | 14.60 | [JSON](external_baselines/efficiency_profiles/profile_FIANet.json) |
| **CADFormer** | `480 × 480` | 359.25 | 377.82 | 66.68 ± 0.81 | 66.51 | 15.00 | [JSON](external_baselines/efficiency_profiles/profile_CADFormer.json) |

---

## 3. External 3-Seed 100-Shot Transfer Records & Split SHA-256 Verification (Tables 7–8)

All four external competitors were initialized from their locally re-trained RIS-LAD checkpoints and fine-tuned on identical 3-seed splits (`seed = 0, 1, 2`; `100` training + `20` validation annotations per seed):

- **RefSegRS (`1,817` test samples) split SHA-256:** Seed 0 `ffd68b452dc4396d` · Seed 1 `024751b79ae29219` · Seed 2 `c41ec9fdc947f082`
- **RRSIS-D (`3,477` valid test samples) split SHA-256:** Seed 0 `19647d97e9c24573` · Seed 1 `5f2d0381d30c8647` · Seed 2 `44000b78ce381577`

| Dataset | Method | Seed 0 (mIoU / oIoU) | Seed 1 (mIoU / oIoU) | Seed 2 (mIoU / oIoU) | Mean ± Std mIoU (%) | Mean ± Std oIoU (%) | Record |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| RefSegRS | **LAVT** | 18.21 / 40.03 | 9.92 / 32.09 | 17.94 / 33.49 | 15.36 ± 3.85 | 35.20 ± 3.46 | [JSON](external_baselines/fewshot_metrics/fewshot_RefSegRS_LAVT.json) |
| RefSegRS | **CADFormer** | 20.51 / 32.92 | 22.05 / 36.62 | 18.17 / 28.69 | 20.24 ± 1.60 | 32.74 ± 3.24 | [JSON](external_baselines/fewshot_metrics/fewshot_RefSegRS_CADFormer.json) |
| RefSegRS | **RMSIN** | 22.31 / 34.83 | 22.44 / 34.83 | 20.24 / 25.45 | 21.66 ± 1.01 | 31.70 ± 4.42 | [JSON](external_baselines/fewshot_metrics/fewshot_RefSegRS_RMSIN.json) |
| RefSegRS | **FIANet** | 22.09 / 38.90 | 22.63 / 39.72 | 20.46 / 33.38 | 21.73 ± 0.92 | 37.33 ± 2.82 | [JSON](external_baselines/fewshot_metrics/fewshot_RefSegRS_FIANet.json) |
| RRSIS-D | **LAVT** | 20.74 / 35.72 | 19.44 / 30.51 | 15.96 / 29.62 | 18.71 ± 2.02 | 31.95 ± 2.69 | [JSON](external_baselines/fewshot_metrics/fewshot_RRSIS-D_LAVT.json) |
| RRSIS-D | **CADFormer** | 23.25 / 34.71 | 23.78 / 33.22 | 26.57 / 33.38 | 24.53 ± 1.46 | 33.77 ± 0.67 | [JSON](external_baselines/fewshot_metrics/fewshot_RRSIS-D_CADFormer.json) |
| RRSIS-D | **RMSIN** | 24.45 / 37.24 | 21.95 / 30.01 | 27.48 / 35.15 | 24.63 ± 2.26 | 34.13 ± 3.04 | [JSON](external_baselines/fewshot_metrics/fewshot_RRSIS-D_RMSIN.json) |
| RRSIS-D | **FIANet** | 19.56 / 31.03 | 17.88 / 27.03 | 22.27 / 32.87 | 19.90 ± 1.81 | 30.31 ± 2.44 | [JSON](external_baselines/fewshot_metrics/fewshot_RRSIS-D_FIANet.json) |

---

## 4. Deterministic Extended Subset Manifests (Figs. 9 & 11)

`manifests/rislad_subset_manifests.json` lists the exact RIS-LAD test sample IDs generated deterministically from official `ris_lad/instances.json` without referencing any model predictions:

- **Fig. 9 Small (`r < 0.5%`):** `1,932` test samples (`185` with `r < 0.1%`, `1,747` with `0.1% ≤ r < 0.5%`)
- **Fig. 9 Larger (`r ≥ 0.5%`):** `831` test samples (`353` with `0.5% ≤ r < 1.0%`, `478` with `r ≥ 1.0%`)
- **Fig. 11 Same-Class Distractors:** `2,297` test samples (source image contains `≥ 2` annotated instances of the target category)
