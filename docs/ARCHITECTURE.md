# Architecture & Module Mapping

This document maps each methodological component and training/evaluation protocol in the manuscript to its corresponding implementation in `rrs/` and `tools/`.

## Module Correspondence

| Manuscript Section | Component / Equation | Source File | Description |
| :--- | :--- | :--- | :--- |
| **Sec. 3.3, Eq. (1)** | Stage alignment & pre-aggregation | `rrs/mcpe.py` (`forward_mlp_decoder`) | Position-wise linear projections for 1/8, 1/16, and 1/32 features, bilinear alignment to 1/8 scale, concatenation, and `1×1` compression to 128 channels. |
| **Sec. 3.3, Eqs. (2)–(3)** | Spatial re-encoding & joint SS2D context modeling | `rrs/mcpe.py` (`forward_winssm`) · `rrs/selective_scan.py` | Three asymmetric spatial re-encoding paths (`PU4`, `Conv3×3(s=2)+PU2`, `Conv5×5(s=4)`), channel compression to 384 channels, four-directional selective state-space scanning (`SS2D`), and bilinear upsampling. |
| **Sec. 3.3, Eq. (4)** | Context reinjection & aggregation | `rrs/mcpe.py` (`forward_winssm`) | Reinjection of projected context into retained stage features (`A_8`, `A_16`, `A_32`), concatenated with shortcut, global average pooling, and unprojected context (`1408 → 128` channels). |
| **Sec. 3.3, Eq. (5)** | Shallow detail fusion | `rrs/mcpe.py` (`forward`) | Nearest-neighbor upsampling to the 1/4 shallow backbone feature `F_s`, element-wise addition, `3×3` refinement, and `1×1` output projection (`256` channels). |
| **Sec. 3.4, Eqs. (6)–(8)** | Shared Parallel Ensemble Decoder (SPED) | `rrs/hed_decoder.py` · `rrs/model.py` | One shared decoder layer followed by five independent parallel decoder branches initialized from pretrained GroundingDINO layers `0` and `1–5`, outputting six candidate query sets (`6 × N × D`). |
| **Sec. 3.4, Eqs. (9)–(11)** | Training-only denoising & stochastic regeneration | `rrs/dn.py` · `rrs/hed_decoder.py` | Positive/negative denoising groups, box perturbation, block-diagonal query attention mask isolation, and independent branch-wise Bernoulli regeneration (`p = 0.5`). |
| **Sec. 3.5, Eqs. (12)–(14)** | Referential Consistency Assessment (RCA) | `rrs/ref_score_head.py` · `rrs/evaluate.py` | Shared `Linear(D, D) → ReLU → Linear(D, 1)` scoring head applied across all six query sets with independent `argmax` target selection per set. |
| **Sec. 3.5, Eqs. (15)–(16)** | Probability-mask generation & fusion | `rrs/evaluate.py` (`postprocess_hed`) | Dot product between selected mask embeddings and shared MCPE pixel features, unpadding and bilinear restoration to original image dimensions, per-branch sigmoid, equal-weight six-mask averaging, and `> 0.5` thresholding. |
| **Sec. 3.6, Eq. (17)** | Joint training objectives | `rrs/criterion.py` | Independent Hungarian matching per ordinary output supervising token focal, L1, GIoU, point-sampled mask BCE/Dice, and RCA focal losses, plus encoder and DN auxiliary losses. |
| **Sec. 4.2.1 & Sec. 4.3** | Source training, subset analysis & profiling | `configs/mrenet_rislad.py` · `tools/evaluate_subsets.py` · `tools/profile_efficiency.py` | Full RIS-LAD training configuration, scale-grouped (`r < 0.5%` vs. `r >= 0.5%`) and same-class distractor subset evaluation, and CUDA-synchronized runtime/complexity profiling. |
| **Sec. 4.5.1** | Progressive few-shot cross-domain adaptation | `rrs/adaptation.py` · `tools/prepare_fewshot.py` · `tools/finetune.py` | Image-grouped nested sampling across seeds `0, 1, 2` (`20 / 100 / 200` training + `20` validation annotations) and two-stage progressive backbone unfreezing with plateau scheduling and early stopping. |

## Implementation Details

- **Selective-scan numerical precision:** Inside the four-directional selective scan recurrence (`rrs/selective_scan.py`), `autocast` is disabled so state transitions execute in `FP32` for numerical stability while outer modules support mixed-precision (`AMP`) training.
- **Spatial padding & coordinate preservation:** Inputs whose spatial dimensions at `1/8` scale are not divisible by `4` use replication padding prior to `PU4` / stride-4 downsampling and are cropped back to the exact pre-scan spatial grid immediately after bilinear restoration.
- **Candidate ranking stability:** At inference, `argmax` selection over raw logits `z_{lq}` is mathematically identical to `argmax` over monotonic `sigmoid(z_{lq})` probabilities while avoiding floating-point tie saturation for high-confidence logits.
- **Checkpoint compatibility:** `configs/mrenet_rislad.py` uses canonical configuration keys (`use_sped`, `use_mcpe`, `use_rca`, `mcpe`, `sped_mask_mode`), while `rrs/model_mode.py` retains backward-compatible aliases (`use_hed`, `use_mmscope`, `use_ref_score`) for earlier ablation configurations.
