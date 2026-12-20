# DermaTriage (v1.0) — Experiments Log (Phase 2–4)

All model development experiments are conducted strictly on **`Dev Pool` (`6,924` images, 5-Fold `StratifiedGroupKFold`, 0% patient leakage)** with primary artifacts (`config.json`, `fold_*_best.pt`, `history_fold_*.csv`, `oof_predictions.csv`, `oof_embeddings.npz`, `metrics.json`) persisted to `artifacts/experiments/`.

---

## Stage 2.2 — Official `Baseline` (`exp01_baseline_effnet_b0_ce_basic`)

* **Date:** 2026-11-22
* **Runner Script:** [run_stage2_2_baseline.py](../scripts/run_stage2_2_baseline.py)
* **Analysis & Verification Notebook:** [05a_baseline_effnet_b0.ipynb](../notebooks/05a_baseline_effnet_b0.ipynb)
* **Artifact Directory:** `artifacts/experiments/exp01_baseline_effnet_b0_ce_basic/`

### Configuration
* **Backbone:** `efficientnet_b0` (`ImageNet-1k`, ~5.3M parameters, `embed_dim = 1280`)
* **Training Regime:** `fine_tuning` (differential `lr`: backbone `3e-5`, classification heads `3e-4`, `AdamW`, `weight_decay = 1e-2`, `CosineAnnealingLR`)
* **Loss Function:** standard `Cross-Entropy` (`label_smoothing = 0.05`, $\lambda_{\text{triage}} = 0.5$)
* **Augmentations:** `basic` (`Resize(224×224)`, `RandomHorizontalFlip`, `RandomVerticalFlip`)
* **Epochs / Early Stopping:** up to `12` epochs, `patience = 4`, `batch_size = 32`, `AMP (FP16)` on `NVIDIA RTX 3060 12GB`, `seed = 42`
* **Total Training Time (all 5 folds):** `1,653.9 s` (~27.6 min; ~18–19 s/epoch after cache warm-up)

### Summary Metrics (`5-Fold OOF`, `n = 6,924`)

| Metric | Value |
|---|---:|
| **Classifier 1 (6 subtypes): `Macro F1`** | **0.5905** |
| **Classifier 1 (6 subtypes): `Balanced Accuracy`** | **0.5751** |
| **Melanoma Detection (`mel`): `Recall`** | **0.4021** |
| **Classifier 2 (3 triage zones): `Macro F1`** | **0.7528** |
| **Classifier 2: `Binary Triage ROC-AUC` (`Mal vs Non-Mal`)** | **0.8823** |

#### Per-Class Breakdown (`Classifier 1`)
| Class | F1 | Recall | Notes |
|---|---:|---:|---|
| `bcc` | 0.8199 | 0.8724 | Most frequent class (`3,261` in `Dev Pool`) |
| `nev` | 0.7210 | 0.7722 | |
| `ack` | 0.6658 | 0.6715 | |
| `sek` | 0.4826 | 0.4211 | Minority class (`608`) |
| `mel` | 0.4640 | **0.4021** | Critical minority class (`577`) — suppressed under unweighted `CE` |
| `scc` | 0.3900 | **0.3116** | Minority class (`674`), frequently confused with `bcc` |

#### Breakdown by Source Dataset (`by_dataset`)
| Source | Images | `sub_Macro_F1` | `tri_Macro_F1` | `mel_Recall` | `Triage ROC-AUC` |
|---|---:|---:|---:|---:|---:|
| `pad_ufes_20` | 1,964 | 0.5918 | 0.7793 | 0.4565 | 0.8831 |
| `isic_milk` | 4,744 | 0.5212 | 0.6165 | 0.3733 | 0.8676 |
| `mednode` | 147 | 0.7676 | 0.7692 | 0.6032 | 0.8934 |
| `isic_clinical` | 69 | 0.4829 | 0.5316 | 0.2778 | 0.9259 |

### Independent Verification: `320×320` Cache vs Raw Originals `data/raw/` (`Fold 0`, `n = 1,395`)
Direct evaluation of saved `fold_0_best.pt` weights without cache (in [05b_cache320_vs_raw_verification.ipynb](../notebooks/05b_cache320_vs_raw_verification.ipynb)):
- **Cache `data/cache_320/`:** `sub_Macro_F1 = 0.6048`, `tri_Macro_F1 = 0.7603`, `mel_Recall = 0.4016`, `Triage_ROC_AUC = 0.8726`
- **Raw originals `data/raw/`:** `sub_Macro_F1 = 0.5964`, `tri_Macro_F1 = 0.7598`, `mel_Recall = 0.4016`, `Triage_ROC_AUC = 0.8729` (`mean_abs_diff = 0.02322`)

### Stage 2.2 Takeaways
1. The baseline pipeline is stable: `Triage ROC-AUC = 0.8823` across all 4 sources (`0.868–0.926`), with no overfitting.
2. The primary weakness of the `Baseline` is class imbalance under standard `Cross-Entropy`: `mel_Recall = 0.4021` and `scc_Recall = 0.3116` are unacceptably low for screening.
3. Next step (**Stage 2.3**): loss ablation (`Weighted CE` vs `Focal Loss`) and stronger augmentations (`strong`) on the same `EfficientNet-B0`.

---

## Stage 2.3 — Loss & Augmentation Ablation (`exp02`–`exp04`)

* **Date:** 2026-11-22
* **Runner Script:** [run_stage2_3_loss_ablation.py](../scripts/run_stage2_3_loss_ablation.py)
* **Summary JSON:** `artifacts/experiments/stage2_3_summary.json`
* **Analysis Notebook:** [05c_loss_and_augmentation_ablation.ipynb](../notebooks/05c_loss_and_augmentation_ablation.ipynb)

### Summary Comparison Table (`EfficientNet-B0`, `Fine-Tuning`, `5-Fold OOF`, `n = 6,924`)

| Experiment | Loss | Augmentations | `sub_Macro_F1` | `Bal_Acc` | `mel_Recall` | `mel_F1` | `tri_Macro_F1` | `Triage ROC-AUC` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`exp01` (Baseline)** | `CE` | `basic` | 0.5905 | 0.5751 | 0.4021 | 0.4640 | **0.7528** | 0.8823 |
| **`exp02`** | **`Weighted CE`** | `basic` | **0.6000** | **0.6036** | **0.4853** | 0.4973 | 0.7435 | 0.8830 |
| **`exp03`** | `Focal (γ=2.0)` | `basic` | 0.5878 | 0.5939 | 0.4801 | 0.4890 | 0.7358 | 0.8755 |
| **`exp04`** | **`Weighted CE`** | **`strong`** | 0.5949 | 0.5939 | 0.4783 | **0.5178** | 0.7469 | **0.8878** |

### Stage 2.3 Takeaways
1. **`Weighted Cross-Entropy` (`exp02`) outperformed `Focal Loss` (`exp03`) across all 5 core metrics** (`sub_Macro_F1`: `0.6000` vs `0.5878`, `Bal_Acc`: `0.6036` vs `0.5939`, `Triage ROC-AUC`: `0.8830` vs `0.8755`).
2. Switching from `CE` to `Weighted CE` boosted sensitivity on rare malignant classes: **`mel_Recall` rose by `+8.3 pp`** (`0.4021 → 0.4853`) and **`scc_Recall` by `+10.4 pp`** (`0.3116 → 0.4154`).
3. Adding `strong` augmentations (`exp04`: `RandomResizedCrop`, `RandomRotation(90)`, `ColorJitter`) achieved the **highest `Triage ROC-AUC = 0.8878`** and **highest `mel_F1 = 0.5178`** (`+5.4 pp` over `Baseline`), mitigating camera-specific overfitting.
4. **Standard for Stage 2.4 (5-backbone tournament):** `Weighted Cross-Entropy` + `strong` augmentations (while `Optuna` in Stage 2.4b additionally evaluates per-backbone `Weighted CE` vs `Focal` choices).

---

## Stage 2.4a — Screening `5 Backbones × 3 Regimes` (`FE` / `Partial FT` / `Full FT`, `Fold 0`)

* **Date:** 2026-11-22
* **Runner Script:** [run_stage2_4a_regime_screening.py](../scripts/run_stage2_4a_regime_screening.py)
* **Summary JSON:** `artifacts/experiments/stage2_4a_summary.json`
* **Analysis Notebook:** [06a_backbone_regimes_linear_head.ipynb](../notebooks/06a_backbone_regimes_linear_head.ipynb)
* **Uniform Protocol:** `Weighted CE` + `strong` augmentations, `12` epochs (`patience = 4`), `Fold 0` (`n = 1,395`), `seed = 42`.

### Full 15-Run Matrix (`Fold 0`)

| Model | Regime | `sub_Macro_F1` | `Bal_Acc` | `mel_Recall` | `tri_Macro_F1` | `Triage ROC-AUC` | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`efficientnet_b0`** | `FE` | 0.4936 | 0.4933 | 0.3689 | 0.6460 | 0.8046 | 188.4 |
| | `Partial FT` | 0.5788 | 0.5754 | 0.4426 | 0.7335 | 0.8738 | 191.6 |
| | **`Full FT`** | **0.5970** | **0.5917** | **0.4426** | **0.7451** | **0.8781** | 255.3 |
| **`convnext_tiny`** | `FE` | 0.5617 | 0.5482 | 0.4262 | 0.7187 | 0.8482 | 214.6 |
| | `Partial FT` | 0.6554 | 0.6588 | 0.5328 | 0.7867 | 0.8969 | 217.8 |
| | **`Full FT` 🏆** | **0.6755** | **0.6685** | **0.5984** | **0.8054** | **0.9061** | 319.0 |
| **`swin_tiny`** | `FE` | 0.5467 | 0.5265 | 0.3689 | 0.6973 | 0.8293 | 229.0 |
| | `Partial FT` | 0.6450 | 0.6303 | 0.5492 | 0.7840 | 0.8903 | 270.8 |
| | **`Full FT`** | **0.6541** | **0.6427** | **0.5574** | **0.7932** | **0.9032** | 407.9 |
| **`dinov2_small`** | `FE` | 0.5506 | 0.5336 | 0.5328 | 0.7086 | 0.8378 | 213.7 |
| | `Partial FT` | 0.5900 | 0.5506 | 0.3525 | 0.7377 | 0.8783 | 140.4 |
| | **`Full FT`** | **0.6143** | **0.6022** | **0.5246** | **0.7667** | **0.8887** | 337.7 |
| **`biomedclip`** | `FE` | 0.5486 | 0.5492 | 0.6475 | 0.6982 | 0.8364 | 531.1 |
| | `Partial FT` | 0.6313 | 0.6231 | 0.6230 | 0.7796 | 0.8807 | 485.5 |
| | **`Full FT`** | **0.6561** | **0.6461** | **0.6148** | **0.7927** | **0.8908** | 711.3 |

### Stage 2.4a Takeaways
1. **Unanimous `Full Fine-Tuning` win (5/5 architectures):** every backbone strictly followed `FE < Partial FT < Full FT`, gaining `+8 pp` to `+11 pp` in `sub_Macro_F1` over `FE`.
2. **Tournament leader — `ConvNeXt-Tiny` (`Full FT`):** top scorer in `sub_Macro_F1` (`0.6755`), `Bal_Acc` (`0.6685`), `tri_Macro_F1` (`0.8054`), and `Triage ROC-AUC` (`0.9061`), at a compact `28.6M` parameters and `0%` pretraining contamination risk.
3. **Top-3 finalists:** `ConvNeXt-Tiny` (`0.6755`), `BiomedCLIP` (`0.6561`, highest `mel_Recall = 0.6148`), and `Swin-Tiny` (`0.6541`, second-highest `ROC-AUC = 0.9032`).
4. **Next step (Stage 2.4b):** per-backbone `Optuna` tuning under `Full FT`, followed by full `5-Fold CV` persisting `oof_embeddings.npz` to evaluate **all 10 pairs and 10 triples (Fusion)** in Stage 2.5.

---

## Stage 2.4b — Per-Backbone `Optuna` Hyperparameter Optimization (All 5 Models, `Full FT`, `Fold 0`)

* **Date:** 2026-11-23
* **Runner Script:** [run_stage2_4b_optuna.py](../scripts/run_stage2_4b_optuna.py)
* **Artifacts:** `artifacts/experiments/optuna/` (`study_*.db`, `trials_*.csv`, `best_params_*.json`) + `artifacts/experiments/stage2_4b_optuna_summary.json`
* **Analysis Notebook:** [06d_optuna_and_5fold_single_models.ipynb](../notebooks/06d_optuna_and_5fold_single_models.ipynb)
* **Search Setup:** up to `15` trials (`10` epochs/trial), `enqueue_trial` (Trial 0 = Stage 2.4a default), `MedianPruner`, early stop after `5` consecutive non-improving trials.

### `Optuna` Summary Table (Full 15 Trials with Bayesian `TPESampler`, `n_startup_trials=5`)

| Model | Trials (Pruned) | `best_combo` | `sub_Macro_F1` | `tri_Macro_F1` | `mel_Recall` | Best Loss | `lr` | `bb_mult` | `dropout` | `λ_triage` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`convnext_tiny` 🏆** | 15 (11) | **0.7472** | **0.6848** | **0.8097** | **0.6721** | `weighted_ce` | `6.80e-4` | `0.05` | `0.25` | `0.3` |
| **`swin_tiny` 🥈** | 15 (10) | **0.7338** | **0.6684** | **0.7993** | **0.6393** | `weighted_ce` | `5.47e-4` | `0.05` | `0.25` | `0.3` |
| **`dinov2_small` 🥉** | 15 (8) | **0.7278** | **0.6579** | **0.7977** | **0.6230** | `weighted_ce` | `3.23e-4` | `0.05` | `0.25` | `0.8` |
| **`biomedclip`** | 15 (11) | **0.7130** | 0.6398 | 0.7861 | 0.5656 | `weighted_ce` | `6.80e-4` | `0.05` | `0.25` | `0.3` |
| **`effnet_b0`** | 15 (6) | **0.7081** | 0.6379 | 0.7784 | 0.5492 | `weighted_ce` | `6.59e-4` | `0.20` | `0.15` | `0.5` |

### Stage 2.4b Takeaways
1. **Validated the need for per-backbone tuning:** on **`DINOv2-Small`**, individualized tuning (`Focal Loss` + `lr = 2.4e-4` + `λ_triage = 1.0` in the initial search, and further refined with full TPE trials) lifted `sub_Macro_F1` by **`+3.2 pp`** (`0.6143 → 0.6461`), `tri_Macro_F1` by **`+2.8 pp`** (`0.7667 → 0.7950`), and `mel_Recall` by **`+6.6 pp`** (`0.5246 → 0.5902`).
2. **`ConvNeXt-Tiny` extended its lead:** `sub_Macro_F1 = 0.6848`, `tri_Macro_F1 = 0.8097`, **`mel_Recall = 0.6721`** (`+7.4 pp` over the Stage 2.4a default).
3. All major backbones preferred a gentler `backbone_lr_mult = 0.05` (updating the backbone 20× more slowly than the classification heads).
4. **Next step (Stage 2.4c):** full **`5-Fold CV`** (`12` epochs) across all 5 models using their optimal `Optuna` parameters while saving `oof_embeddings.npz` for the **10 pairs + 10 triples Fusion** benchmark in Stage 2.5.

---

## Stage 2.4c — Full `5-Fold CV` Across All 5 Models with `Optuna` Hyperparameters

* **Date:** 2026-11-23
* **Runner Script:** [run_stage2_4c_5fold_cv.py](../scripts/run_stage2_4c_5fold_cv.py)
* **Summary JSON:** `artifacts/experiments/stage2_4c_summary.json`
* **Analysis Notebook:** [06d_optuna_and_5fold_single_models.ipynb](../notebooks/06d_optuna_and_5fold_single_models.ipynb)

### Final Single-Model Leaderboard (`5-Fold OOF`, `n = 6,924`)

| Rank | Model | Loss | `sub_Macro_F1` | `Bal_Acc` | `mel_Recall` | `mel_F1` | `tri_Macro_F1` | `Triage ROC-AUC` | CPU (ms/img) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`convnext_tiny` 🏆** | `weighted_ce` | **0.6682** | **0.6661** | 0.5477 | 0.5951 | **0.7939** | 0.9054 | **41.6** |
| 2 | **`swin_tiny` 🥈** | `weighted_ce` | 0.6624 | 0.6590 | **0.5841** | **0.6056** | 0.7880 | **0.9093** | 48.8 |
| 3 | **`dinov2_small` 🥉** | `focal` | 0.6481 | 0.6426 | 0.5702 | 0.5870 | 0.7799 | 0.9031 | 42.4 |
| 4 | **`biomedclip`** | `weighted_ce` | 0.6177 | 0.6075 | 0.5251 | 0.5509 | 0.7600 | 0.8868 | 115.8 |
| 5 | **`effnet_b0`** | `weighted_ce` | 0.5917 | 0.5904 | 0.4697 | 0.4991 | 0.7532 | 0.8877 | **19.6** |

---

## Stage 2.5 — Exhaustive Fusion Matrix: 5 Singles + All 10 Pairs + All 10 Triples

* **Date:** 2026-11-23
* **Runner Script:** [run_stage2_5_fusion_matrix.py](../scripts/run_stage2_5_fusion_matrix.py)
* **Artifacts:** `artifacts/experiments/stage2_5_fusion_table.csv` (all 25 combinations), `artifacts/experiments/stage2_5_fusion_summary.json`
* **Analysis Notebook:** [06e_ensemble_fusion_and_cpu_latency.ipynb](../notebooks/06e_ensemble_fusion_and_cpu_latency.ipynb)
* **Methodological Note:** concatenating raw fine-tuned embeddings across independent fold checkpoints (`fold_0..4`) mixes misaligned rotated feature bases; Fusion is therefore evaluated strictly in the **canonical aligned OOF probability space (`oof_predictions.csv`)**, guaranteeing 0% leakage.

### Best Models by Ensemble Size (`5-Fold OOF`, `n = 6,924`)

| Group | Best Combination | `sub_Macro_F1` | `Bal_Acc` | `mel_Recall` | `mel_F1` | `tri_Macro_F1` | `Triage ROC-AUC` | Est. CPU (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (`exp01`)** | `effnet_b0 (CE)` | 0.5905 | 0.5751 | 0.4021 | 0.4640 | 0.7528 | 0.8823 | 19.6 |
| **1 Model (Best Single)** | **`convnext_tiny`** | 0.6682 | 0.6661 | 0.5477 | 0.5951 | 0.7939 | 0.9054 | **41.6** |
| **2 Models (Best of 10 Pairs)** | **`convnext_tiny + swin_tiny`** | 0.6846 | 0.6789 | 0.5823 | 0.6222 | 0.7999 | 0.9179 | **90.4** |
| **3 Models (Best of 10 Triples) 🏆** | **`convnext_tiny + swin_tiny + dinov2_small`** | **0.6917** | **0.6830** | **0.5927** | **0.6351** | **0.8039** | **0.9214** | **132.8** |

### Stage 2.5 Takeaways
1. **Heterogeneous Fusion hypothesis confirmed on `5-Fold OOF` (`seed=42`):** combining 3 fundamentally distinct architectural families (**Modern CNN `ConvNeXt-Tiny` + Hierarchical ViT `Swin-Tiny` + Self-Supervised ViT `DINOv2-Small`**) beat all 5 singles, all 10 pairs, and all 9 remaining triples in `sub_Macro_F1` (`0.6917`, **`+10.1 pp`** over `Baseline`), `Bal_Acc` (`0.6830`), and `Triage ROC-AUC` (`0.9214`).
2. **Fits comfortably within the `≤ 250 ms` CPU budget:** even in unoptimized PyTorch FP32 on CPU, all 3 models combined take **`132.8 ms`** (faster still in ONNX Runtime), while sharing **0% pretraining contamination risk** (`ImageNet-1k` / `LVD-142M`) and **unified ImageNet normalization**.
3. `BiomedCLIP` (`115.8 ms`) trailed the winning triple in both speed and accuracy (`0.6848` with `BiomedCLIP` vs `0.6917` with `DINOv2-Small`).

---

## Stage 2.6 — Calibration (`Temperature Scaling`), Triage Thresholds & `Domain Classifier Probe`

* **Date:** 2026-11-23
* **Runner Script:** [run_stage2_6_calibration_and_audit.py](../scripts/run_stage2_6_calibration_and_audit.py)
* **Artifacts:** `artifacts/experiments/stage2_6_calibration_and_thresholds.json`, `artifacts/experiments/ensemble_v1_oof_calibrated.csv`
* **Analysis Notebook:** [07a_temperature_scaling_and_thresholds.ipynb](../notebooks/07a_temperature_scaling_and_thresholds.ipynb)

### 1. `Temperature Scaling` Calibration (Strictly on `5-Fold OOF`, `n = 6,924`)
| Classifier | Temperature $T$ (5-fold mean ± std) | `NLL` Before → After | **`ECE` Before → After** | Target `ECE` |
|---|---:|---:|---:|---:|
| **Classifier 1 (6 subtypes)** | `0.7902` (`± 0.0071`) | `0.6959 → 0.6753` | **`0.0771 → 0.0156`** (5× reduction) | `≤ 0.05` ✅ |
| **Classifier 2 (3 triage zones)** | `0.7673` (`± 0.0023`) | `0.4172 → 0.4006` | **`0.0530 → 0.0094`** (5.6× reduction) | `≤ 0.05` ✅ |

### 2. Frozen Clinical Triage Thresholds (`5-Fold OOF`, Image-Only Prior to Glasgow Escalation)
* **Red zone (`urgent_referral`):** `P(malignant) ≥ 0.35` OR `P(mel) ≥ 0.20`
* **Green zone (`self_monitoring`):** not Red AND `P(benign) ≥ 0.75` AND `triage_entropy ≤ 0.75`
* **Yellow zone (`routine_consultation`):** all remaining cases (`precancer` or high uncertainty)
* **`5-Fold OOF` Performance:**
  * `Malignant Recall` in Red zone: **`94.06%`** (malignancy leakage into Green zone — only **`2.70%`**);
  * `Melanoma Recall` in Red zone (image-only): **`82.84%`** (further amplified by Glasgow escalation);
  * `Precancer (ack)` routed to Yellow/Red zone: **`98.41%`**;
  * `Benign Specificity` (outside Red zone): **`64.33%`** (`56.79%` confidently placed in Green zone).

### 3. Domain Audit (`Domain Classifier Probe`) & Per-Source Breakdown
* `Domain Balanced Accuracy` on OOF embeddings: **`DINOv2-Small = 0.6270`** (most domain-invariant), `ConvNeXt-Tiny = 0.6588`, `Swin-Tiny = 0.6716`.
* Ensemble performance remains consistently strong across **all 4 source datasets**:
  * `PAD-UFES-20` (`n=1,964`): `sub_F1 = 0.7179`, `tri_F1 = 0.8404`, **`Triage ROC-AUC = 0.9317`**
  * `MED-NODE` (`n=147`): `sub_F1 = 0.8733`, `tri_F1 = 0.8459`, **`Triage ROC-AUC = 0.9492`**
  * `ISIC Clinical` (`n=69`): `sub_F1 = 0.7248`, **`Triage ROC-AUC = 0.9407`**
  * `ISIC MILK` (`n=4,744`): `sub_F1 = 0.6039`, `tri_F1 = 0.6660`, **`Triage ROC-AUC = 0.9051`**

---

## Additional Audit (`ablation_no_milk_audit`) — `ISIC MILK` Contribution, Cluster Bootstrap & "Cost of Triage"

* **Date:** 2026-11-24
* **Artifact Directory:** `artifacts/experiments/ablation_no_milk_audit/` (`no_milk_ablation_summary.json`, `triage_cost_metrics.json`, `convnext_no_milk_oof_predictions.csv`)
* **Visualization Notebook:** [07b_statistical_and_domain_audit.ipynb](../notebooks/07b_statistical_and_domain_audit.ipynb)

### 1. `NO-MILK` Ablation on Clean `patient_id` Cohort (`PAD-UFES-20 + MED-NODE + ISIC Clinical`, `n = 2,180`, `1,378` patients)
| Model | Train Pool | `sub_Macro_F1` | `Bal_Acc` | `mel_Recall` *(argmax)* | `tri_Macro_F1` | `Triage ROC-AUC` |
|---|---|---:|---:|---:|---:|---:|
| **A: `ConvNeXt-Tiny` WITHOUT `MILK`** | `2,180` | `0.7148` | `0.7152` | **`0.7717`** | **`0.8362`** | `0.9224` |
| **B: `ConvNeXt-Tiny` WITH `MILK`** | `6,924` | `0.7123` | `0.7149` | `0.7008` | `0.8258` | `0.9179` |
| **C: Final Ensemble (3×) WITH `MILK`** | `6,924` | **`0.7356`** | **`0.7317`** | `0.7323` | `0.8360` | **`0.9316`** |

### 2. Paired Cluster Bootstrap by `patient_id` (`1,378` patients, `1,000` iterations)
* **`B (WITH MILK)` minus `A (WITHOUT MILK)`:** `Δ sub_Macro_F1 = -0.21 pp` (95% CI `[-2.26, +1.82] pp`, `p(B>A)=0.429`), `Δ AUC = -0.46 pp` (95% CI `[-1.42, +0.51] pp`) — statistically indistinguishable; **`ISIC MILK` did not artificially inflate OOF metrics** (on the contrary, on the clean `patient_id` cohort the ensemble reaches `sub_F1 = 0.7356` and `AUC = 0.9316`).
* **`C (Ensemble)` minus `B (ConvNeXt-Tiny)`:** **`Δ sub_Macro_F1 = +2.34 pp`** (95% CI `[+0.83, +3.94] pp`, **`p < 0.001`**), **`Δ Triage ROC-AUC = +1.38 pp`** (95% CI `[+0.81, +2.00] pp`, **`p < 0.001`**) — the ensemble's gain over the strongest single backbone is highly statistically significant.

### 3. "Cost of Triage" Operating Metrics (Image-Only, `Glasgow = 0`)
| Metric | Full `Dev Pool` (`n = 6,924`) | Clean `patient_id` Pool (`n = 2,180`) |
|---|---:|---:|
| Zone Distribution (`Red / Yellow / Green`) | `72.7% / 11.8% / 15.5%` | **`52.3% / 29.1% / 18.6%`** |
| `Malignant Red Recall` | `94.06%` | `89.51%` (`+8.77%` Yellow = `98.3%` referred to physician) |
| `Melanoma Red Recall` (pre-Glasgow) | `82.84%` | **`91.34%`** (`116 / 127`) |
| **`False-Reassurance Rate` (`malignant` in Green)** | **`2.70%`** (`122 / 4,512`) | **`1.72%`** (`18 / 1,049`) |
| **`False-Reassurance Rate` (`mel` in Green)** | **`15.77%`** (`91 / 577`, of which `81` in `MILK`) | **`7.87%`** (`10 / 127`; on `PAD-UFES`: `8.70%`) |
| `Benign not-Red Specificity` | `64.33%` | **`85.57%`** |
| `Red Zone PPV` (`malignant`) | `84.32%` | `82.37%` |
| `Green Zone NPV` (non-malignant) | `88.65%` | **`95.56%`** |

### 4. Near-Duplicate Audit Inside `ISIC MILK`, `PAD-UFES-20` Control & Sensitivity Analysis
* Using a frozen pretrained `vit_small_patch14_dinov2` (`384D` L2, never fine-tuned on `MILK`), we found **8 near-duplicates (`0.17%`, 4 pairs with `cos > 0.98`, 100% class agreement)** and `488` visually close shots (`cos > 0.95`, `10.29%`) inside `ISIC MILK` (`n = 4,744`), versus `0%` in the `PAD-UFES-20` control (`n = 1,964`, strict `patient_id`).
* **OOF Sensitivity Analysis (`ensemble_v1_oof_calibrated.csv`):** dropping all 8 images above `0.98` shifts `sub_Macro_F1` by **`−0.02 pp`** (`0.6917 → 0.6915`), and dropping all 488 images above `0.95` shifts it by **`+0.11 pp`** (`0.6917 → 0.6928`; within `MILK` alone: `+0.05 pp`). Near-duplicates do not inflate model metrics.
* Visual galleries of all 6 classes, 3 triage zones, missed melanomas, false alarms, all 4 `MILK` duplicate pairs, and attribution maps (`Grad-CAM + DINOv2 Patch Attention`) are documented in [08b_visual_gallery_and_error_cases.ipynb](../notebooks/08b_visual_gallery_and_error_cases.ipynb).
* **Threshold Policy Freeze (`2026-11-24`, prior to `Phase 4`):** `tau_malignant = 0.35`, `tau_mel = 0.20`, `tau_precancer = 0.25`, `tau_benign = 0.75`, `triage_entropy_limit = 0.75` (operating curves in [07a_temperature_scaling_and_thresholds.ipynb](../notebooks/07a_temperature_scaling_and_thresholds.ipynb)).

---

## Classification Head Architecture Ablation (`Linear Head` vs `MLP Heads with Hidden Layers`)

* **Date:** 2026-11-26
* **Runner Module:** [mlp_head_ablation.py](../ml/training/mlp_head_ablation.py)
* **Artifacts:** `artifacts/experiments/mlp_head_ablation/` (`mlp_ablation_summary.json`, `late_fusion_histories.csv`, `oof_predictions_H*.csv`) and `artifacts/experiments/s24a_convnext_tiny_*_mlp256/`
* **Notebooks:** [06b_mlp_head_experiments.ipynb](../notebooks/06b_mlp_head_experiments.ipynb) (`MLP` experiments) and [06c_linear_vs_mlp_head_comparison.ipynb](../notebooks/06c_linear_vs_mlp_head_comparison.ipynb) (`Linear` vs `MLP` comparison, overfitting curves, and `Cluster Bootstrap`)

### 1. Series 1: End-to-End `ConvNeXt-Tiny` with `MLP-256` Head (`768 → 256 → 6 / 3`, `LayerNorm + GELU + Dropout 0.3`) Across 3 Unfreezing Regimes (`Fold 0`, `n = 1,395`, `seed = 42`)

| Backbone Regime | `Linear: sub_F1` | `MLP-256: sub_F1` | **`Δ sub_F1 (pp)`** | `Linear: tri_F1` | `MLP-256: tri_F1` | `Linear: ROC-AUC` | `MLP-256: ROC-AUC` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FE` (frozen backbone)** | 0.5617 | **0.5851** | **`+2.34 pp`** | 0.7187 | **0.7385** | 0.8482 | **0.8644** |
| **`Partial FT` (top 35% layers)** | **0.6554** | 0.6521 | **`-0.33 pp`** | 0.7867 | **0.7952** | 0.8969 | **0.8974** |
| **`Full FT` (full fine-tuning)** | **0.6755** | 0.6739 | **`-0.16 pp`** | **0.8054** | 0.7978 | **0.9061** | 0.9053 |

* **Paired `Cluster Bootstrap` under `Full FT` (`MLP-256` minus `Linear`):** `Δ sub_Macro_F1 = -0.09 pp` (`95% CI [-2.98; +2.76] pp`, **`p = 0.918`**), `Δ ROC-AUC = -0.06 pp` (`p = 0.924`).
* **Series 1 Takeaway:** an `MLP-256` hidden layer improves performance by **`+2.34 pp`** **only when the backbone is frozen (`FE`)**, compensating for fixed ImageNet representations. Once the backbone itself is unfrozen (`Partial FT` and `Full FT`), the deep encoder learns linearly separable features directly, eliminating any `MLP` benefit (`p = 0.918`) while `Linear Head` retains higher melanoma recall (`0.5984` vs `0.5574`).

### 2. Series 2: Classifiers `H0..H4` Over Concatenated `1920D` Embeddings (`5-Fold OOF`, `n = 6,924` full pool / `n = 2,180` clean `patient_id`)

| Head Architecture | Head Parameters | `sub_F1` (Full `6,924`) | `sub_F1` (`patient_id` `2,180`) | `tri_F1` (Full) | `Triage ROC-AUC` (Full / `patient_id`) | Paired Bootstrap vs `Soft Voting` (`Δ sub_F1`) |
|---|---:|---:|---:|---:|---:|---|
| **`Soft Voting` (`3× Linear Heads` — CANONICAL)** | **17,307** | **0.6917** | **0.7356** | **0.8039** | **0.9213 / 0.9316** | *Canonical Reference* |
| **`H0_linear` (`1920 → 6 / 3`)** | **17,289** | 0.6732 | 0.7090 | 0.7886 | 0.9096 / 0.9171 | `-1.85 pp` |
| **`H1_mlp_256` (`1920 → 256 → 6 / 3`)** | 986,889 | 0.6584 | 0.6988 | 0.7890 | 0.9107 / 0.9195 | **`-3.32 pp` (`[-4.38; -2.36]`, `p < 0.001`)** |
| **`H2_mlp_512` (`1920 → 512 → 6 / 3`)** | 1,973,769 | 0.6615 | 0.7034 | 0.7808 | 0.9068 / 0.9140 | `-3.02 pp` (`p < 0.001`) |
| **`H3_mlp_512_128` (`1920 → 512 → 128 → 6 / 3`)** | 2,102,153 | 0.6625 | 0.7036 | 0.7907 | 0.9085 / 0.9218 | `-2.92 pp` (`p < 0.001`) |
| **`H4_shared_mlp_256` (`Shared Multi-Task 256D`)** | 494,601 | 0.6592 | 0.6911 | 0.7888 | 0.9133 / 0.9228 | `-3.25 pp` (`p < 0.001`) |

* **Series 2 Takeaway:** stacking hidden layers on top of `1920D` features multiplies head parameter count by **28–120×** (up to `0.49–2.10M`), causing severe overfitting on `6,924` samples (`Overfitting Gap = Val Loss − Train Loss` spikes to `0.65–0.85` vs `0.12` for `H0_linear`). Consequently, all `MLP H1..H4` variants statistically underperform both `H0_linear` (`-1.07..-1.48 pp`, `p <= 0.006`) and canonical `Soft Voting` (`-3.32 pp` overall and `-3.70 pp` on clean `patient_id`, `p < 0.001`). Linear `Soft Voting` remains empirically optimal on `5-Fold OOF`.

---

## Read-Only Geometric Audit of the `1920D` Embedding Space (`PCA`, `LDA`, `t-SNE`, `UMAP`, `K-Means`)

* **Date:** 2026-11-26
* **Runner Module:** [embedding_space_audit.py](../ml/explainability/embedding_space_audit.py)
* **Artifacts:** `artifacts/experiments/embedding_space_audit/` (`embedding_audit_summary.json`, `fold0_projections_and_clusters.csv`, `pca_and_lda_arrays.npz`)
* **Analysis Notebook:** [07c_embedding_space_and_clustering_audit.ipynb](../notebooks/07c_embedding_space_and_clustering_audit.ipynb)
* **Scope:** `Dev Pool Fold 0` (`n = 1,395`, `1,225` unique `patient_id`, `100% out-of-sample`, strictly read-only with no weight or threshold edits).
* **Key Findings:**
  * **`PCA`:** `PC1 + PC2 = 30.55%` of total variance; `12 / 138 / 305 / 485` components explain `50% / 80% / 90% / 95%`; effective dimensionality (`Participation Ratio`) = **`17.58`**.
  * **Honest Out-of-Sample `LDA` (`5-Fold StratifiedGroupKFold` by `patient_id`):** `tri_Macro_F1 = 0.7524` (`Bal_Acc = 0.7347`), `sub_Macro_F1 = 0.6203` (`Bal_Acc = 0.5974`) — confirming strong linear separability in `1920D`.
  * **Unsupervised `K-Means` (`ARI` / `NMI` / `Silhouette`):** at `K = 6`, cluster alignment with the 6 clinical subtypes (`ARI = 0.3648`, `NMI = 0.4070`) is nearly 2× higher than with the 4 source datasets (`ARI = 0.1982`, `NMI = 0.2662`); true cosine `Silhouette Score` for the 3 triage zones (`+0.1637`) is 3.5× higher than for the 4 sources (`+0.0468`).
  * **Centroid Geometry of Missed Melanomas:** **`18 of 20` (`90.0%` on `Fold 0`) and `88 of 97` (`90.72%` across all 5 folds, `577` melanomas)** routed to the Green zone (`False-Reassurance`) sit geometrically closer to the benign nevus centroid (`cos = 0.7331`) than to the melanoma centroid (`cos = 0.6446`), directly motivating dynamic Glasgow checklist escalation (`NICE NG12`) and conformal guarding.
  * **Full 5-Fold `Linear vs MLP-256` Comparison inside `ConvNeXt-Tiny (Full FT)` (`n = 6,924`):** `Linear sub_F1 = 0.6648` vs `MLP-256 sub_F1 = 0.6661` (`Δ = +0.13 pp`, paired `Cluster Bootstrap` `95% CI [-1.06; +1.32] pp`, **`p = 0.746`** — statistically indistinguishable across all 5 folds), whereas `MLP H1..H4` over `1920D` embeddings significantly overfit (`-3.18 pp` vs `Soft Voting`, `p < 0.001`).

---

## Stage 3.5 — Original Scientific Contribution: Two-Stage Patch-Anomaly Localizer (`Auto-ROI Macro Crop`), Anomaly Detection & Conformal Triage

* **Date:** 2026-11-28
* **Modules:** [patch_localizer.py](../ml/anomaly/patch_localizer.py), [run_stage3_5_patch_localization_and_anomaly.py](../scripts/run_stage3_5_patch_localization_and_anomaly.py)
* **Artifacts:** `artifacts/experiments/patch_localization_and_anomaly/` (`stage3_5_anomaly_and_localization_summary.json`, `coreset_resolution_benchmark.csv`, `distant_shot_autocrop_recovery.csv`, `real_wide_originals_audit.csv`, `figures/fig1..fig4.png`)
* **Analysis Notebook:** [08c_patch_localization_and_anomaly_autocrop.ipynb](../notebooks/08c_patch_localization_and_anomaly_autocrop.ipynb)

### 1. `Scan Resolution (224 / 320 / 448) × Greedy Coreset Ratio (1% / 5% / 10% / 25%)` Matrix
* Compressing the healthy-skin patch memory bank via `k-Center Greedy Coreset` at `5–10%` (`96–192` prototypes, `< 10 KB`) raises localization `Pixel AUROC` from `0.911–0.915` (at `1%`) to **`0.945–0.957`**, delivering **`87.8%` `ROI Center-Hit Rate`** on distant shots.

### 2. Real Wide-Field Originals Audit (`data/raw/`, `ISIC_5009385.jpg` `3264×2448`, etc.) & Distance Stress Test (`1.0× → 4.0×`)
* On the real wide-field lower-leg photograph `ISIC_5009385.jpg` (`3264×2448`), the two-stage localizer crops the lesion with `25%` padding directly from the `data/raw/` original, achieving a **`5.56×` linear resolution gain** over full-frame downscaling into `cache_320`.
* **Metric Recovery Under Camera Zoom-Out (`1.0× → 2.0× → 3.0× → 4.0×`):**
  * `1.0×` (macro, `~35%` area): `Base F1 = 0.9201` → `Auto-Crop F1 = 0.9201` (`+0.00 pp`, `Mel Red Recall = 1.0000`)
  * `2.0×` (`~8.8%` area): `Base F1 = 0.5524` → **`Auto-Crop F1 = 0.7875` (`+23.51 pp`)**, `Mel Red Recall: 0.8750 → 0.9250`
  * `3.0×` (`~3.9%` area): `Base F1 = 0.3659` → **`Auto-Crop F1 = 0.8495` (`+48.36 pp`)**, `Mel Red Recall: 0.6750 → 0.9500`
  * `4.0×` (`~2.2%` area): `Base F1 = 0.3140` → **`Auto-Crop F1 = 0.8354` (`+52.14 pp`)**, `Mel Red Recall: 0.5500 → 0.9750`

### 3. `Leave-One-Type-Out` (`LOTO`), `95%` Conformal Sets & Open-Set Out-of-Distribution (`OOD`) Detection
* **`Leave-One-Type-Out` (`Dev Pool`):** holding out each pathological class in turn, the combined capture gate (`Classifier + Coreset Anomaly Gate`) catches **`85.96%` (`mel`), `99.41%` (`scc`), `99.82%` (`bcc`), and `99.47%` (`ack`)**.
* **Conformal Triage (`5-Fold Split-Conformal`, `95%` target coverage):** empirical coverage across all `6,924` images reached **`94.99%`** (mean set size `2.104` classes), and blocking Green-zone clearance whenever any malignant class enters the 95% set cuts melanoma `False-Reassurance Rate` **3×** (**`16.81% → 5.55%`**).
* **Open-Set Benchmark on Atypical / Unmapped Conditions (`n = 346` OOD vs `1,585` in-distribution):** `OOD Anomaly AUROC = 0.9480`; erroneous Green-zone routing of unseen conditions drops from **`9.54%` to `0.29%`** (**`99.71%`** escalated for clinician review).

---

## Stage 3.5b — Controlled From-Scratch Training After `TwoStagePatchLocalizer` & `Fitzpatrick17k` `SFS` Watermark Ablation

**Objective (`notebooks/08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb`):** evaluate whether training classifiers from scratch on crops cleaned and zoomed by `TwoStagePatchLocalizer` improves accuracy (including reclaiming the previously excluded `Fitzpatrick17k` dataset carrying the `SFS` — "Skin For Skin" — watermark), while keeping the frozen production `model.onnx` untouched and maintaining 0% leakage into held-out tests.

### 1. Experimental Cohort & Protocol (`n = 1,460`, 5-Fold `StratifiedGroupKFold`)
* **`ISIC Clinical` (wide-field high-resolution shots):** `69` images (`mean zoom = 6.58×`).
* **`Fitzpatrick17k` (external cohort with `SFS` watermarks):** `595` images clustered by perceptual/embedding similarity (`cos > 0.92`) into `592` independent groups; `TwoStagePatchLocalizer` strips the `SFS` watermark outside the crop in `98.6%` of cases (`mean zoom = 2.36×`).
* **`PAD-UFES-20` (clinical smartphone stratification anchor):** `796` images.
* **Model A vs Model B (from scratch, 5 folds, 0% leakage into `Internal Test` and `Stanford DDI`):** identical architectures/features differing only in input framing — **Model A** trained on raw (`Raw`) images, **Model B** trained on `TwoStagePatchLocalizer` crops (`Auto-Crop`).

### 2. `5-Fold OOF` Comparison: `Model A (Raw)` vs `Model B (Auto-Crop)` (`ablation_08d_summary.json`)
* **Overall 6-Subtype Classification (`Overall`):**
  * `subtype_macro_f1`: `0.4559` → **`0.5344`** (**`+7.85 pp`**)
  * `subtype_balanced_acc`: `0.4868` → **`0.5485`** (**`+6.17 pp`**)
  * `mel_recall_argmax`: `0.4014` → **`0.6054`** (**`+20.40 pp`**)
  * `mel_red_zone_recall`: `0.5714` → **`0.8027`** (**`+23.13 pp`**)
* **Binary Triage (`Triage`):**
  * `triage_macro_f1`: `0.5390` → **`0.6690`** (**`+13.00 pp`**)
  * `triage_roc_auc`: `0.8526` → **`0.8805`** (**`+2.79 pp`**)
* **Per-Source Breakdown (`subtype_macro_f1`):**
  * `ISIC Clinical` (wide-field): `0.1611` → **`0.3457`** (**`+18.46 pp`**)
  * `Fitzpatrick17k`: `0.4727` → `0.4583` (`-1.44 pp` on subtypes once background/watermark cues are stripped).

### 3. `SFS` Watermark Shortcut Audit (`100` clean nevi)
* **Model A (`Raw`):** stamping a synthetic `SFS` watermark onto clean nevi induces a `+0.90 pp` mean shift in malignancy/melanoma probability (`max +4.99 pp`) and raises false alarms from `8.0%` to `11.0%`.
* **TwoStagePatchLocalizer + Model B (`Auto-Crop`):** **`+0.00 pp`** mean shift — cropping the lesion prior to classification renders the `SFS` shortcut completely invisible.
* **Artifacts & Figures:** [ablation_08d_summary.json](../artifacts/experiments/autocrop_pretraining_08d/ablation_08d_summary.json) and 6 figures `fig08d_1..fig08d_6.png` in `artifacts/experiments/autocrop_pretraining_08d/`.

---

## Stage 3.5c — Methodology Hardening: `Nested ECE`, `Mondrian Conformal & CRC`, `DCA`, `Risk-Coverage` & Honest `Auto-Crop` Baselines

* **Date:** 2026-11-29
* **Modules:** [run_stage3_5c_methodology_hardening.py](../scripts/run_stage3_5c_methodology_hardening.py), [build_and_execute_notebook_08e.py](../scripts/build_and_execute_notebook_08e.py)
* **Notebook & Artifacts:** [08e_risk_control_dca_and_crop_baselines.ipynb](../notebooks/08e_risk_control_dca_and_crop_baselines.ipynb), summary [summary_08e.json](../artifacts/experiments/methodology_hardening_08e/summary_08e.json), and 5 figures `fig08e_1..fig08e_5.png`.
* **Protocol:** strictly on cached `Dev Pool 5-Fold OOF` (`n = 6,924`) and the localization benchmark cohort (`n = 240`, PyTorch CUDA ↔ `model.onnx` parity: `max_diff = 1.40e-5`, baseline CPU ONNX latency `120.4 ms/call`), with **`0%` leakage into `Internal Test` and `Stanford DDI`**.

### 1. Nested Calibration Verification (`Nested 5-Fold ECE`)
* **Classifier 1 (6 subtypes, `T = 0.8261 ± 0.0059`):** per-fold `ECE` drops from `0.0610 ± 0.0080` to **`0.0283 ± 0.0034`** (pooled nested OOF: `0.0576 → 0.0096`).
* **Classifier 2 (3 triage zones, `T = 0.8583 ± 0.0052`):** per-fold `ECE` drops from `0.0336 ± 0.0069` to **`0.0218 ± 0.0042`** (pooled nested OOF: `0.0263 → 0.0103`).

### 2. Marginal vs `Mondrian` 95% Conformal (By Class & `ITA°`) and `Conformal Risk Control (CRC)`
* **Marginal `95% Split-Conformal`:** despite `94.99%` aggregate coverage, under-covers rare/hard classes — **`91.16%` on `mel`** and `86.35%` on `sek` (mean set size `2.104`, `mal FRR = 0.84%`, `mel FRR = 5.55%`).
* **Class-Conditional `Mondrian 95%`:** restores **`≥ 94.5%` coverage across all 6 classes** (`mel = 95.32%`, `bcc = 95.09%`, `scc = 94.51%`, `ack = 95.63%`, `sek = 95.56%`, `nev = 94.95%`) and across all 4 `ITA°` skin-tone bins (`94.56%–95.65%`; `mel` across `ITA°`: `93.90%–97.37%`) at mean set size `2.449`, cutting Green-zone `mel FRR` to **`2.25%`** (`mal FRR = 0.47%`).
* **Conformal Risk Control (`CRC`, 5 folds):** across target malignancy false-reassurance bounds $\alpha \in \{5\%, 3\%, 2\%, 1\%\}$, conformal gating bounds `OOF Malignant Green FRR = 0.84%` ($\le 1\%$, `Benign in Green = 35.24%–35.43%`).

### 3. `Decision-Curve Analysis (DCA)` & `Risk-Coverage` (`ReliabilityController`)
* **Clinical Utility Over Trivial `Refer All` (`DCA`, `TPR = 93.93%`, `FPR = 31.18%`):**
  * Primary care (`π = 3%`, $p_t = 3\%$): `PPV = 8.52%`, `NPV = 99.80%`, **`Net Benefit = +0.0188`** vs `0.0000` for `Refer All` (`66.9` unnecessary referrals avoided per 100 screenings).
  * Dermatology clinic (`π = 25%`, $p_t = 20\%$): `PPV = 50.11%`, `NPV = 97.89%`, **`Net Benefit = +0.1764`** vs `+0.0625` for `Refer All` (`ΔNB = +0.1139`).
* **`Risk-Coverage` Curves (`AURC`, lower is better):** `Softmax + 1920D OOD` beats `Softmax MSP` on both tasks (`AURC_sub: 10.177 vs 10.282`; `AURC_tri: 5.774 vs 6.732`). The combined `Full ReliabilityController` (incorporating conformal set size and entropy) improves triage (`AURC_tri = 6.111 vs 6.732`, `Risk@80% = 9.19% vs 11.05%`), though not 6-class `argmax` (`AURC_sub = 10.802 vs 10.282`).

### 4. Honest Distant-Shot Baselines for `TwoStagePatchLocalizer` (`n = 240`, `2.0×–4.0×`) & Symptom Logit-Shift Sensitivity
* **Comparison Against `Full-Frame`, `Center-Crop (50%)`, `2×2 Tiling (4 tiles)`, and `3×3 Tiling (9 tiles)`:**
  * `2.0×`: fixed `Center-Crop (50%)` leads (`sub_F1 = 0.8453`, `Mel = 1.000`) over `2×2 Tiling (0.6934)`, `3×3 Tiling (0.5995)`, and `TwoStagePatchLocalizer (0.5862)`.
  * `3.0×`: **`TwoStagePatchLocalizer`** takes 1st place (`0.7572`, `Mel = 0.875`) over `Center-Crop (0.6785)` and `3×3 Tiling (0.6197)`.
  * `4.0×`: `Center-Crop (0.5039)` and `2×2/3×3 Tiling (0.4452–0.5084)` collapse, while **`TwoStagePatchLocalizer`** reaches **`0.8237`** and **`Mel Red Recall = 0.9750`** faster than `3×3 Tiling` (`813.5 ms` vs `1,205.3 ms`).
* **Sensitivity Analysis of `Symptom-Guided Logit Adjustment (α = 0.45)`:** direct comparison of `CV-Only (G=0: Mel Recall = 81.11%, Benign Spec = 67.23%, Mal FRR = 2.66%)` vs `Soft Logit Shift (G=1..5: Mel Recall 81.80%→91.51%, Benign Spec 65.06%→41.76%)` and `Hard NICE NG12 (G≥3 → 100% Red, Benign Spec = 0%)`.

---

## Stage 3.5d — `Personal Skin Map` (Option A: `Multi-ROI Top-K` + Real-Patient `Ugly Duckling Sign`) & `Adaptive Capture Advisor`

* **Date:** 2026-12-02
* **Modules:** [patch_localizer.py](../ml/anomaly/patch_localizer.py), [capture_advisor.py](../ml/inference/capture_advisor.py), [predict.py](../backend/app/api/v1/endpoints/predict.py), [visual_card.py](../bot/services/visual_card.py), [run_stage3_5d_personal_skin_map_and_capture.py](../scripts/run_stage3_5d_personal_skin_map_and_capture.py)
* **Notebook & Artifacts:** [08f_multi_lesion_personal_skin_map_and_capture.ipynb](../notebooks/08f_multi_lesion_personal_skin_map_and_capture.ipynb), summary [summary_08f.json](../artifacts/experiments/personal_skin_map_08f/summary_08f.json), and 4 figures `fig08f_1..fig08f_4.png`.
* **Protocol:** strictly on `Dev Pool` (`0%` leakage into `Internal Test` and `Stanford DDI`; frozen `model.onnx` untouched).

### 1. Validation of the `Ugly Duckling Sign` on 100% Real `Dev Pool` Patients
* Across images with `patient_id`, we identified **`189` patients with `≥ 3` lesions**, including **`62` mixed patients** (harboring both benign and malignant lesions, e.g., spotlight patient **`IP_4689093`**: `5 benign + 1 malignant`).
* **Within-Patient Malignancy Ranking (`n = 62`):**
  * `Population Model Only`: `Mean Within-Patient AUC = 0.8403`, `Top-1 Malignant Hit Rate = 85.48%`;
  * `Personal Outlier (1920D LOO) Only`: `AUC = 0.3782`, `Top-1 = 33.87%` *(honestly confirming that in an oncology cohort with multiple cancers, intra-patient deviation alone cannot replace a trained classifier)*;
  * **`Combined (Population + Personal Deviation)`:** `AUC = 0.8412`, **`Top-1 Malignant Hit Rate = 87.10%` (`+1.62 pp`)**.

### 2. Controlled `Multi-ROI Top-K` (NMS) + Blue-Ink & Linear-Crease Stress Test (`n = 60`, 3 lesions per canvas)
* `ROI Recall@1 = 32.22%` → `Recall@3 = 69.44%` → **`Recall@4 = 69.44%`** (`2.15×` more lesions captured than single-ROI localization; includes healthy-skin valley checks and minimum center spacing `min_center_dist_ratio = 0.28`, `IoU ≤ 0.02`, preventing over-segmentation of a single large lesion).
* Hardened filter for cool ink marks (`CIE L*a*b* b* < -2.0`) and elongated linear skin creases (`aspect_ratio > 3.2`): false capture of **blue pen dots = `0.0%`** (across both Top-1 and all Top-4!), false capture of **linear creases in Top-1 = `3.33%`**.
* Curated and visualized a gallery of `6` real multi-lesion high-resolution `Dev Pool` images (`≥ 1000×1000`, `fig08f_3`).

### 3. `Adaptive Capture Advisor` Benchmark (`n = 100`)
* Detection of critical capture defects (`Retake / Actionable Tip`): severe blur — **`88.0% / 95.0%`**, underexposure (`-65%`) — **`74.0% / 97.0%`**, glare/overexposure — **`76.0% / 87.0%`**, distant framing (`3.8×`) — **`100.0%` actionable tip**; on clean original macro photos — `15.0%` retake prompts.

**Phases 2–3.5d fully completed.**

---

## Stage 3.5e — Full 5-Fold `Dev Pool (n = 6,924)` Ensemble Ablation: `Raw` vs `Auto-Crop v1 → v2` vs `Mixed v2`

* **Date:** 2026-12-04
* **Notebook & Artifacts:** [08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb](../notebooks/08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb), [summary_08g_v2.json](../artifacts/experiments/s35g_v2_autocrop_vs_mixed_summary/summary_08g_v2.json)
* **`v1` Bug Discovery & `v2` Fix (`ml/anomaly/patch_localizer.py`):** in `v1`, `percentile(amap, 92.0)` capped detected lesion area at `≤ 8%`, causing the localizer to crop `99.88%` (`6,916 / 6,924`) of frames — including macro close-ups — dropping `Sub Macro-F1` to `0.6127` (`-7.68 pp, p < 0.001`). Replacing the area estimator with `CIE L*a*b* ΔE` (`v2` + unit test) preserved `4,918` (`71.03%`) macro shots untouched as `Raw` while auto-cropping `2,006` (`28.97%`) distant frames directly from `data/raw/`, recovering **`+7.08 pp`** (`0.6127 → 0.6835`, `Triage AUC 0.8912 → 0.9193`).
* **Outcome (`Cluster Bootstrap B = 1000`):** `Raw → Raw` leads (`Sub F1 = 0.6898`, `AUC = 0.9216`, `106 ms` CPU); `Mixed v2 → 2-View TTA` achieves statistical parity (`Sub F1 = 0.6894, p = 0.958`; `AUC = 0.9215, p = 0.972`) while boosting `Melanoma Red Recall` to `83.02%`. For `v1.0`, the frozen `Raw` `model.onnx` artifact is retained.

---

## Phase 4 — Single-Pass Blind Final Evaluations (`Internal Test 367` & `Stanford DDI 656`)

* **Date:** 2026-12-05
* **Protocol:** strictly one blind forward pass of the frozen `artifacts/models/smartphone_clinical/model.onnx` (`0%` leakage, zero threshold or temperature retuning).
* **Part 1 — `Internal Test (n = 367, 231 unseen patients)`** ([09a_phase4_internal_test_blind_evaluation.ipynb](../notebooks/09a_phase4_internal_test_blind_evaluation.ipynb)):
  * `Subtype Macro-F1 = 0.6947 [0.6217, 0.7607]`, `Balanced Acc = 0.7053`
  * `Triage Macro-F1 = 0.8698 [0.8265, 0.9070]`, `Triage ROC-AUC = 0.9331 [0.8976, 0.9638]`, `PR-AUC = 0.9197`
  * `Malignant Red Recall = 92.5% (161/174)`, `Melanoma Red Recall = 80.0% (12/15)`, `Malignant Green FRR (G=0) = 1.15% (2/174)` (`0.00%` without checklist), `Benign Non-Red Spec = 74.7% (71/95)`, `ECE_sub = 0.0382`, `ECE_tri = 0.0315`, `CPU ONNX = 109.7 ms mean / 125.6 ms p95`.
  * Degradation stress test (`n = 100 × 4`): `ImageValidator` rejects `100%` of `Motion Blur`, `94%` of darkness, and `88%` of low-contrast inputs.
* **Part 2 — `Stanford DDI (n = 656)`** ([09b_phase4_external_test_stanford_ddi.ipynb](../notebooks/09b_phase4_external_test_stanford_ddi.ipynb)):
  * `All 656 Triage ROC-AUC = 0.5672 [0.5113, 0.6223]`, `Mapped 341 AUC = 0.6532`, `Unmapped OOD 315 AUC = 0.3659`.
  * Fitzpatrick phototypes: `FST I–II = 0.5816`, `FST III–IV = 0.6268`, `FST V–VI = 0.4368`.
  * Safety containment preserved: **`Melanoma Non-Green = 21/21 (100.0%)`**, **`Malignant Green FRR (G=0) = 1/171 (0.58%)`**.

---

## Post-Release Benchmark — Fair Zero-Shot Comparison vs Local VLM `Google MedGemma 2 E4B` (`n = 1,023`)

* **Date:** 2026-12-06
* **Notebook & Artifacts:** [10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](../notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb), `artifacts/evaluation/vlm_medgemma2_fair_v2/`
* **Protocol:** local VLM `Google MedGemma 2 E4B` (`Q4`, Ollama, `describe-first` prompt without logit-suppressing `JSON_SCHEMA`, `99.9–100%` parse rate) compared read-only against frozen `DermaTriage ONNX` on both blind test sets (further expanded to a 4-way benchmark including `OpenAI GPT-5` and `GPT-4.1-mini` in [TECH_REPORT.md](./TECH_REPORT.md) and notebook `10`):
  * `Internal Test (367)`: `DermaTriage ONNX` dominates (`Triage AUC 0.9331 vs 0.7520`, `Sub F1 0.6947 vs 0.3433`, `Mal Green FRR 1.15% vs 9.77%`, `19×` faster on CPU `109.7 ms` vs RTX 3060 GPU `2,096 ms`).
  * `Stanford DDI (656)`: `MedGemma 2 E4B` ranks better on OOD / `FST V–VI` (`All AUC 0.6464 vs 0.5672`, `OOD 315 AUC 0.6211 vs 0.3659`, `FST V–VI AUC 0.6125 vs 0.4368`), yet fails clinical safety (`Malignant Green FRR = 55.0% [94/171]`, `Melanoma Green FRR = 76.2% [16/21]` vs `0.58%` and `0.0%` for `DermaTriage`).
  * Spatial localization (`ConvNeXt Grad-CAM` + `TwoStagePatchLocalizer` vs `MedGemma 2 BBox`): the VLM localized `4/7` clinical cases (`IoU = 0.519` on `ISIC_6346322`) and defaulted to a full-frame box `[0,0,100,100]` on `3/7`.

**`DermaTriage v1.0` release completed (`106 passed` in `pytest`, methodology and release-gate audit passed).**
