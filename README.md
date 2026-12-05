<div align="center">

# MRENet

### Low-Altitude UAV Referring Image Segmentation<br>via Multiscale Contextual Pixel Enhancement<br>and Referentially Guided Ensemble Prediction

**Shuo Zhang · Quanzhen Chen · Ming Li · Mengyu Song**<br>
**Haoyu Pan · Zhiyi Shi · Edmond Q. Wu**

**Multiscale context. Parallel decoding. Referential candidate selection.**

![Task](assets/badges/task.svg)
![Domain](assets/badges/domain.svg)
![Framework](assets/badges/framework.svg)
![Encoders](assets/badges/encoders.svg)

**[Prepare Data](#data-preparation) &nbsp;·&nbsp; [Getting Started](#getting-started)**

[Dataset](#dataset) &nbsp;·&nbsp; [Overview](#overview) &nbsp;·&nbsp; [Method](#method) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Getting Started](#getting-started) &nbsp;·&nbsp; [Few-Shot Transfer](#few-shot-transfer) &nbsp;·&nbsp; [Code Guide](#code-guide)

</div>

---

## Dataset

**RIS-LAD** is the primary benchmark for low-altitude UAV referring image segmentation in this study. It covers eight object categories, including pedestrians, vehicles, and vessels. Each sample pairs an image with a natural-language expression and the mask of the referred target. Small objects, dense groups of similar instances, and complex backgrounds make precise segmentation challenging.

The study uses the official RIS-LAD splits for training, model selection, and testing, and evaluates few-shot transfer on **RefSegRS** and **RRSIS-D**. Counts below are referring samples from Table 1 of the manuscript.

| Dataset | Train | Validation | Test | Role |
| :--- | ---: | ---: | ---: | :--- |
| **RIS-LAD** | 9,712 | 1,396 | 2,763 | Source training and primary evaluation |
| **RefSegRS** | 2,172 | 431 | 1,817 | Few-shot adaptation and transfer evaluation |
| **RRSIS-D** | 12,181 | 1,740 | 3,481 | Few-shot adaptation and transfer evaluation |

Target-domain training counts describe the sampling pools. The main transfer experiments use **100 training annotations + 20 validation annotations per target domain**, with results averaged over three random seeds (`0, 1, 2`).

<details>
<summary><b>Data availability and valid samples</b></summary>

Obtain each dataset from its original provider, then follow [Prepare Data](#data-preparation). This repository does not redistribute raw dataset images or annotations:
- **RIS-LAD:** [Official Google Drive](https://drive.google.com/file/d/1PmtaQH_F0AUoGWgpmDSpPu27E2XSdGd4/view)
- **RefSegRS:** [Hugging Face Dataset](https://huggingface.co/datasets/JessicaYuan/RefSegRS)
- **RRSIS-D:** [Official Google Drive](https://drive.google.com/drive/folders/1Xqi3Am2Vgm4a5tHqiV9tfaqKNovcuK3A)

The conversion retains all RefSegRS samples. After excluding 17 RRSIS-D records with empty masks or mismatched image/mask dimensions, the effective train, validation, and test counts are **12,170 / 1,738 / 3,477**. Dataset layouts and conversion rules are documented in [docs/DATA_PREPARATION.md](docs/DATA_PREPARATION.md).

</details>

## Overview

MRENet segments the target specified by a natural-language expression in low-altitude UAV imagery. It addresses two coupled challenges: **limited spatial detail in small targets** and **visual ambiguity among quasi-symmetric instances of the same class**.

Built on GroundingDINO, the framework integrates **MCPE** to enhance pixel representations, **SPED** to generate complementary candidate query sets through symmetric parallel branches with asymmetric denoising, and **RCA** to assess referential consistency before probability-mask fusion.

<table align="center">
  <tr>
    <th align="center">48.85%</th>
    <th align="center">52.41%</th>
    <th align="center">+6.17 pp</th>
  </tr>
  <tr>
    <td align="center">RIS-LAD Test mIoU</td>
    <td align="center">RIS-LAD Test oIoU</td>
    <td align="center">mIoU gain over Baseline</td>
  </tr>
</table>

## Method

MRENet connects **pixel enhancement**, **complementary candidate generation**, and **referential selection** in one single-pass segmentation pipeline.

<p align="center">
  <a href="assets/figures/figure1-overview.png">
    <img src="assets/figures/figure1-overview.png" alt="Figure 1: Overall architecture of the MRENet framework" width="100%">
  </a>
</p>
<p align="center"><sub><b>Figure 1.</b> Overall architecture of the proposed framework for low-altitude referring image segmentation.</sub></p>

| Component | Role |
| :--- | :--- |
| **GroundingDINO · Swin-T + BERT** | Extract visual and text features, perform cross-modal interaction, and initialize language-conditioned queries and reference boxes. |
| **Multiscale Contextual Pixel Enhancement (MCPE)** | Re-encode three asymmetric spatial paths, jointly model context with four-directional symmetric selective scanning (`SS2D`), reinject context into aligned stage features, and fuse shallow spatial detail. |
| **Shared Parallel Ensemble Decoder (SPED)** | Reconnect six pretrained decoder layers as one shared layer and five independent parallel branches, retaining all six candidate sets. |
| **Referential Consistency Assessment (RCA)** | Apply one shared scoring MLP and independently select the highest-scoring query within each candidate set. |
| **Auxiliary denoising (DN)** | Reconstruct targets from perturbed reference boxes during training, with stochastic branch-wise regeneration (`p = 0.5`) of the DN input set. |
| **Probability-mask fusion** | Restore each selected mask to the original image size, apply sigmoid, average the six probability masks with equal weights, and threshold at `> 0.5`. |

<details>
<summary><b>How the six predictions are selected and fused</b></summary>

Each query set selects its own candidate index independently:

1. Score ordinary queries using the shared `Linear(D, D) → ReLU → Linear(D, 1)` head.
2. Select the highest-scoring query independently in each of the six sets.
3. Combine each selected mask embedding with the shared MCPE pixel features.
4. Restore logits to the padded canvas, remove padding, and resize to the original image dimensions.
5. Apply sigmoid to each restored mask, average probabilities with equal weights, and binarize at `0.5`.

During training, each ordinary output uses its own Hungarian assignment to supervise token classification, boxes, masks, and RCA scores. DN queries use known target correspondences, are isolated from ordinary queries via attention masks, and are omitted at inference.

</details>

## Results

### RIS-LAD benchmark

**Segmentation performance on the official RIS-LAD test split (`%`).**

| Method | Category / Backbone | mIoU ↑ | oIoU ↑ | Provenance |
| :--- | :--- | ---: | ---: | :--- |
| LAVT | Specialist (Swin-B + BERT) | 30.14 | 41.97 | Cited from RIS-LAD [1] † |
| ASDA | Specialist (Swin-B + BERT) | 33.33 | 37.53 | Cited from RIS-LAD [1] † |
| RMSIN | Specialist (Swin-B + BERT) | 39.60 | 48.82 | Cited from RIS-LAD [1] † |
| VATEX | Specialist (Swin-B + CLIP) | 18.53 | 24.27 | Cited from RIS-LAD [1] † |
| LGCE | Specialist (Swin-B + BERT) | 26.17 | 40.75 | Cited from RIS-LAD [1] † |
| FIANet | Specialist (Swin-B + BERT) | 37.44 | 43.39 | Cited from RIS-LAD [1] † |
| RSRefSeg | Specialist (SAM + CLIP) | 41.16 | 47.71 | Cited from RIS-LAD [1] † |
| CADFormer | Specialist (Swin-B + BERT) | 39.32 | 46.47 | Cited from RIS-LAD [1] † |
| SAARN | Specialist (Swin-B + BERT) | 41.67 | 49.60 | Cited from RIS-LAD [1] † |
| **Baseline (Ours)** | Specialist (GroundingDINO Swin-T) | 42.68 | 48.37 | Project baseline (`configs/baseline_rislad.py`) |
| **MRENet (Ours)** | Specialist (GroundingDINO Swin-T) | **48.85** | **52.41** | Proposed method (`configs/mrenet_rislad.py`) |
| ReSaP-8B | 8B MLLM + GRPO | 45.62 | 53.44 | Cited from Lv et al. (J-STARS 2026) ‡ |
| DeCo-L | BEiT-3 Large (Multi-task) | 50.20 | 54.80 | Cited from Lu et al. (arXiv 2026) ‡ |
| DRA-SAM | SAM3-I (Two-pass active crop) | 52.34 | 53.45 | Cited from Dang et al. (arXiv 2026) ‡ |

<sub>† Directly cited from Table II of the RIS-LAD benchmark paper (Ye et al., AAAI 2026). ‡ Cited from the respective original publications on the official RIS-LAD test split. This repository provides the implementation of **MRENet** and **Baseline**, along with unified subset-evaluation and hardware-profiling utilities (`tools/evaluate_subsets.py`, `tools/profile_efficiency.py`). External open-source baselines re-evaluated for subset, efficiency, and transfer analyses use their respective official repositories as documented in the manuscript; our standalone PyTorch reproduction of **SAARN** is available via [Google Drive](https://drive.google.com/file/d/1xYu1xLZRh-1yEspLDjSdhbiG9SPmN324/view?usp=drive_link).</sub>

<details>
<summary><b>Precision at different IoU thresholds (MRENet)</b></summary>

`Prec@X` measures the percentage of test samples whose predicted mask achieves `IoU >= X`:

| Prec@0.5 ↑ | Prec@0.6 ↑ | Prec@0.7 ↑ | Prec@0.8 ↑ | Prec@0.9 ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 55.01 | 52.73 | 48.35 | 41.77 | 27.80 |

</details>

<details>
<summary><b>Module and denoising ablations</b></summary>

RIS-LAD test results from Table 4 of the manuscript (`Baseline` = `configs/baseline_rislad.py`):

| Configuration | MCPE | SPED | RCA | Denoising | mIoU ↑ | oIoU ↑ |
| :--- | :---: | :---: | :---: | :--- | ---: | ---: |
| A · Baseline | — | — | — | Disabled | 42.68 | 48.37 |
| B | ✓ | — | — | Disabled | 44.62 | 49.53 |
| C | — | ✓ | — | Disabled | 44.03 | 49.28 |
| D | ✓ | ✓ | — | Disabled | 45.86 | 50.26 |
| E | ✓ | ✓ | ✓ | Disabled | 47.58 | 51.54 |
| F | ✓ | ✓ | ✓ | Enabled, p = 0 | 48.32 | 52.01 |
| **G · Full model** | **✓** | **✓** | **✓** | **Enabled, p = 0.5** | **48.85** | 52.41 |
| H | ✓ | ✓ | ✓ | Enabled, p = 1 | 48.53 | **52.46** |

</details>

<details>
<summary><b>Few-shot transfer to remote sensing datasets</b></summary>

Target-domain adaptation with 100 training and 20 separate validation annotations per dataset, averaged over seeds `0, 1, 2`:

| Target domain | Train / validation annotations | Baseline mIoU / oIoU | MRENet mIoU / oIoU |
| :--- | :---: | ---: | ---: |
| RefSegRS | 100 / 20 | 34.58 / 49.76 | **39.12 / 54.93** |
| RRSIS-D | 100 / 20 | 33.71 / 44.62 | **38.46 / 49.08** |

</details>

## Getting Started

### 1. Installation

Run commands from the repository root (`Python 3.12`, `PyTorch 2.8.0`, `CUDA 12.8`):

```bash
conda create -n mrenet python=3.12 -y
conda activate mrenet

python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
bash scripts/download_weights.sh
```

MCPE uses differentiable native PyTorch operations for selective scanning and requires no external Mamba CUDA compilation. On CUDA systems, the GroundingDINO multiscale deformable-attention C++/CUDA extension can optionally be compiled:

```bash
bash scripts/build_groundingdino.sh
```

<details>
<summary><b>Pretrained initialization layout</b></summary>

```text
weights/
├── groundingdino_swint_ogc.pth
└── bert-base-uncased/
    ├── config.json
    ├── vocab.txt
    ├── tokenizer_config.json
    ├── tokenizer.json
    └── model.safetensors
```

</details>

<a name="data-preparation"></a>

### 2. Prepare data

Place the original datasets under `data/`, then generate unified JSONL annotations:

```bash
python tools/prepare_rislad.py --root data/RIS-LAD
python tools/prepare_remote_sensing.py --dataset refsegrs --data-root data
python tools/prepare_remote_sensing.py --dataset rrsisd --data-root data
```

RIS-LAD layout:

```text
data/RIS-LAD/
├── ris_lad/
│   ├── instances.json
│   └── refs(unc).p
├── images/ris_lad/
└── b0/                         # Generated annotations
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl
```

See [docs/DATA_PREPARATION.md](docs/DATA_PREPARATION.md) for RefSegRS and RRSIS-D layouts and validity filtering details.

### 3. Train

Train the full model on RIS-LAD:

```bash
python tools/train.py --config configs/mrenet_rislad.py
```

| Setting | Full-model configuration |
| :--- | :--- |
| Input resizing | Shorter side 800; maximum longer side 1333; preserve aspect ratio |
| Augmentation | Random horizontal flipping disabled (`hflip = 0.0`) |
| Optimizer | AdamW; weight decay `1e-4` |
| Learning rates | Visual backbone `1e-5`; other trainable modules `1e-4` |
| Text encoder | BERT frozen |
| Training schedule | 50 epochs; learning rate multiplied by 0.1 after epoch 30 |
| Batch size / accumulation | 4 / 1 |
| Training features | AMP, auxiliary losses, and DN (`p = 0.5`) enabled |
| Model selection | Validation mIoU |

Checkpoints and logs are written to `work_dirs/mrenet_rislad/`.

<details>
<summary><b>Configurations and ablation switches</b></summary>

| Configuration | Purpose | Entry point |
| :--- | :--- | :--- |
| [mrenet_rislad.py](configs/mrenet_rislad.py) | Full source-domain model | `tools/train.py` |
| [mrenet_refsegrs.py](configs/mrenet_refsegrs.py) | Few-shot transfer to RefSegRS | `tools/finetune.py` |
| [mrenet_rrsisd.py](configs/mrenet_rrsisd.py) | Few-shot transfer to RRSIS-D | `tools/finetune.py` |
| [baseline_rislad.py](configs/baseline_rislad.py) | Sequential-decoder FPN baseline (50-epoch schedule) | `tools/train.py` |
| [baseline_refsegrs.py](configs/baseline_refsegrs.py) · [baseline_rrsisd.py](configs/baseline_rrsisd.py) | Baseline few-shot transfer configurations | `tools/finetune.py` |

```bash
# Disable RCA: independently select each set by its maximum eligible-token probability
python tools/train.py --config configs/mrenet_rislad.py --opts use_rca=False

# Keep DN supervision but inherit all branch DN states from the shared layer (p = 0)
python tools/train.py --config configs/mrenet_rislad.py --opts dn.reinit_rate=0
```

</details>

### 4. Evaluate, Subset Analysis, and Efficiency Profiling

Evaluate a trained checkpoint on the validation or test set:

```bash
# Validation split
python tools/train.py --config configs/mrenet_rislad.py --eval-only --resume work_dirs/mrenet_rislad/best.pth --opts gdino_ckpt=None

# Test split
python tools/train.py --config configs/mrenet_rislad.py --eval-only --resume work_dirs/mrenet_rislad/best.pth --opts gdino_ckpt=None val_data.path=data/RIS-LAD/b0/test.jsonl output_dir=work_dirs/test_rislad
```

Evaluate target-scale groups (`r < 0.5%` vs. `r >= 0.5%`, Figure 9) and the same-class distractor subset (Figure 11) from either a project checkpoint or saved external prediction masks:

```bash
# Evaluate a project checkpoint and export subset manifest
python tools/evaluate_subsets.py --rislad-root data/RIS-LAD --config configs/mrenet_rislad.py --ckpt work_dirs/mrenet_rislad/best.pth --out-json work_dirs/subsets_mrenet.json

# Evaluate saved <ref_id>.png binary masks from an external baseline on the identical subsets
python tools/evaluate_subsets.py --rislad-root data/RIS-LAD --pred-dir work_dirs/external_preds/RMSIN --out-json work_dirs/subsets_rmsin.json
```

Measure parameter count, FLOPs (`1 MAC = 1 op`), and CUDA-synchronized inference latency (`30` warm-up + `100` timed runs, `FP32` with `TF32` disabled, Tables 3 and 6):

```bash
python tools/profile_efficiency.py --config configs/mrenet_rislad.py --name MRENet --out-json work_dirs/profile_mrenet.json
python tools/profile_efficiency.py --config configs/baseline_rislad.py --name Baseline --out-json work_dirs/profile_baseline.json
```

### 5. Single-Image Prediction

```bash
python tools/infer.py --ckpt work_dirs/mrenet_rislad/best.pth --image example.jpg --text "the white car on the left" --out work_dirs/prediction.jpg
```

## Few-Shot Transfer

RefSegRS and RRSIS-D are adapted **independently** from the checkpoint selected on the RIS-LAD validation set.

```bash
# 1. Generate deterministic 3-seed nested subsets (20 / 100 / 200 train + 20 val)
python tools/prepare_fewshot.py --root data/RefSegRS
python tools/prepare_fewshot.py --root data/RRSIS-D

# 2. Run two-stage progressive adaptation (repeat over --seed 0, 1, 2)
python tools/finetune.py --config configs/mrenet_refsegrs.py --source-ckpt work_dirs/mrenet_rislad/best.pth --shots 100 --seed 0 --eval-test
python tools/finetune.py --config configs/mrenet_rrsisd.py --source-ckpt work_dirs/mrenet_rislad/best.pth --shots 100 --seed 0 --eval-test
```

## Code Guide

| Component | Implementation |
| :--- | :--- |
| Main architecture and checkpoint loading | [model.py](rrs/model.py) |
| MCPE pixel enhancement & native PyTorch SS2D | [mcpe.py](rrs/mcpe.py) · [selective_scan.py](rrs/selective_scan.py) |
| SPED shared parallel decoder & training-only DN | [hed_decoder.py](rrs/hed_decoder.py) · [dn.py](rrs/dn.py) |
| RCA scoring head, postprocessing, and metrics | [ref_score_head.py](rrs/ref_score_head.py) · [evaluate.py](rrs/evaluate.py) |
| Matching and training losses | [criterion.py](rrs/criterion.py) |
| Few-shot sampling and progressive adaptation | [adaptation.py](rrs/adaptation.py) · [prepare_fewshot.py](tools/prepare_fewshot.py) · [finetune.py](tools/finetune.py) |
| Scale & distractor subset evaluator (Figs. 9 & 11) | [evaluate_subsets.py](tools/evaluate_subsets.py) |
| Synchronized complexity & latency profiler (Tables 3 & 6) | [profile_efficiency.py](tools/profile_efficiency.py) |
| Standalone SAARN PyTorch reproduction | [Google Drive](https://drive.google.com/file/d/1xYu1xLZRh-1yEspLDjSdhbiG9SPmN324/view?usp=drive_link) |
| Architecture & equation mapping | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Dataset conversion & validity filtering | [DATA_PREPARATION.md](docs/DATA_PREPARATION.md) |

Run the unit and regression test suite (`111` tests) or offline synthetic pipeline check:

```bash
python -m unittest discover -s tests -v
python tools/smoke_synthetic.py
```

## Citation

```bibtex
@article{zhang2026mrenet,
  title   = {Low-Altitude UAV Referring Image Segmentation via Multiscale
             Contextual Pixel Enhancement and Referentially Guided
             Ensemble Prediction},
  author  = {Zhang, Shuo and Chen, Quanzhen and Li, Ming and Song, Mengyu and
             Pan, Haoyu and Shi, Zhiyi and Wu, Edmond Q.},
  journal = {Symmetry},
  year    = {2026}
}
```

## Acknowledgements and License

This project builds on [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO), with Swin-T and BERT for visual and language encoding. Upstream copyright notices and licenses are retained in [third_party](third_party/README.md). Original project code is released under the [MIT License](LICENSE).

<p align="center"><a href="#mrenet">Back to top ↑</a></p>
