# Dataset Preparation & Format Conversion

This repository uses a unified line-delimited JSON (`JSONL`) annotation format across **RIS-LAD**, **RefSegRS**, and **RRSIS-D**. Each dataset should be downloaded from its original authors (links in `README.md`) and placed under `data/` prior to running the conversion scripts.

## 1. Directory Layout & Sample Counts

Running `tools/prepare_rislad.py` and `tools/prepare_remote_sensing.py` generates standardized `train.jsonl`, `val.jsonl`, and `test.jsonl` manifests without modifying any raw dataset files:

| Dataset | Output Directory | Train | Validation | Test | Total Valid Samples |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **RIS-LAD** | `data/RIS-LAD/b0/` | 9,712 | 1,396 | 2,763 | 13,871 |
| **RefSegRS** | `data/RefSegRS/b0/` | 2,172 | 431 | 1,817 | 4,420 |
| **RRSIS-D** (valid subset) | `data/RRSIS-D/b0/` | 12,170 | 1,738 | 3,477 | 17,385 |

## 2. Conversion & Validity Filtering Rules

- **RIS-LAD (`tools/prepare_rislad.py`):**
  Reads the official `ris_lad/instances.json` and `ris_lad/refs(unc).p` files, preserving the original train/validation/test splits (`9,712 / 1,396 / 2,763`) and polygon/RLE target masks.

- **RefSegRS (`tools/prepare_remote_sensing.py --dataset refsegrs`):**
  Preserves the full referring expressions from the official text annotations, binarizes the single-target foreground mask from the RGB `.tif` mask files, encodes masks into COCO RLE format, and computes tight `xywh` bounding boxes directly from the binary foreground masks. All `4,420` official samples are retained.

- **RRSIS-D (`tools/prepare_remote_sensing.py --dataset rrsisd`):**
  Associates images and masks via `image_id` and `ann_id` from the official `refs(unc).p` and `instances.json` splits, merges multi-part RLE segments into a single target mask per referring expression, and computes tight `xywh` bounding boxes from the decoded masks.
  As noted in Table 1 of the manuscript, `17` corrupted records (`3` with empty ground-truth masks and `14` with mismatched image and mask dimensions) are excluded cleanly and logged to `data/RRSIS-D/b0/excluded_samples.jsonl` alongside `conversion_report.json`:

  | RRSIS-D Split | Official Count | Empty Masks Excluded | Dimension Mismatch Excluded | Effective Valid Count |
  | :--- | ---: | ---: | ---: | ---: |
  | Train | 12,181 | 2 | 9 | 12,170 |
  | Validation | 1,740 | 0 | 2 | 1,738 |
  | Test | 3,481 | 1 | 3 | 3,477 |

## 3. Commands

```bash
# Convert RIS-LAD
python tools/prepare_rislad.py --root data/RIS-LAD

# Convert both remote sensing datasets (or pass --dataset refsegrs / --dataset rrsisd)
python tools/prepare_remote_sensing.py --data-root data

# Generate deterministic 3-seed nested few-shot manifests (20 / 100 / 200 train + 20 val)
python tools/prepare_fewshot.py --root data/RefSegRS
python tools/prepare_fewshot.py --root data/RRSIS-D
```
