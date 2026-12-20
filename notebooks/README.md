# DermaTriage (v1.0) — Reproducible Jupyter Notebooks (Evidence & Audit Trail)

This directory contains all **25 pre-executed, reproducible Jupyter notebooks** for **DermaTriage (v1.0)** covering multi-source data analysis, hypothesis validation, ablations, calibration, deployment verification, blind testing, and VLM benchmarking (`Phase 1–4`).

## Conventions & Methodology Rules
1. **Single-responsibility design (`one notebook = one experiment`):** Each notebook focuses on a clearly scoped question with self-explanatory naming and rendered outputs/figures.
2. **Modular codebase & relative paths:** All reusable model, training, localizer, inference, and triage logic lives in documented Python modules under [`../ml/`](../ml/); notebooks use strictly relative paths (`Path("..").resolve()`).
3. **Strict test-set isolation (`Phase 4`):** `Internal Test (n = 367)` and `External Test Stanford DDI (n = 656)` were held strictly blind and never used for model selection, temperature fitting, or threshold tuning prior to final single-shot evaluation.

---

## Notebook Registry

### Block 1 (`Phase 1`): EDA, Source Auditing, Cleaning & Zero-Leakage Splits
- [`01_eda_datasets.ipynb`](./01_eda_datasets.ipynb) — Initial EDA across the 4 baseline datasets (`PAD-UFES-20`, `ISIC Clinical`, `MED-NODE`, `Stanford DDI` — `4,423` images).
- [`02_eda_candidate_datasets.ipynb`](./02_eda_candidate_datasets.ipynb) — Metadata & licensing audit of candidate open datasets (`ISIC clinical: close-up`, `Fitzpatrick17k`, `Google SCIN`).
- [`03_eda_full_v2_pool.ipynb`](./03_eda_full_v2_pool.ipynb) — Intermediate EDA of the expanded physical pool (`9,762` images) and visual discovery of the `SFS` watermark artifact in `Fitzpatrick17k`.
- [`04_data_cleaning_and_splits.ipynb`](./04_data_cleaning_and_splits.ipynb) — Full EDA of the cleaned dataset (`7,291` working images + `656` `Stanford DDI`), class imbalance profiling, feature distributions, and patient-grouped `StratifiedGroupKFold` splitting (`0%` patient leakage).

### Block 2 (`Phase 2.2–2.3`): Official Baseline, Cache Integrity & Loss/Augmentation Ablations
- [`05a_baseline_effnet_b0.ipynb`](./05a_baseline_effnet_b0.ipynb) — Official `Baseline` (`exp01`, `EfficientNet-B0`, `Cross-Entropy + basic`, `5-Fold OOF`: learning curves, metrics, and confusion matrices).
- [`05b_cache320_vs_raw_verification.ipynb`](./05b_cache320_vs_raw_verification.ipynb) — Independent fidelity audit verifying `data/cache_320/` (`320×320`) against full-resolution originals in `data/raw/`.
- [`05c_loss_and_augmentation_ablation.ipynb`](./05c_loss_and_augmentation_ablation.ipynb) — Loss function (`CE` vs `Weighted CE` vs `Focal Loss`) and augmentation (`basic` vs `strong`) ablation (`exp01`–`exp04`).

### Block 3 (`Phase 2.4–2.5`): Backbone Tournament, `Linear vs MLP` Heads, `Optuna` & Ensemble Fusion
- [`06a_backbone_regimes_linear_head.ipynb`](./06a_backbone_regimes_linear_head.ipynb) — Tournament of 5 vision backbones (`EfficientNet-B0`, `ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small`, `BiomedCLIP`) across 3 unfreezing regimes (`FE`, `Partial FT`, `Full FT`) with a linear head (`15` runs).
- [`06b_mlp_head_experiments.ipynb`](./06b_mlp_head_experiments.ipynb) — Non-linear `MLP` classification heads (`LayerNorm + GELU + Dropout`) across `FE / Partial FT / Full FT` on `ConvNeXt-Tiny` and `H1..H4` heads over concatenated `1920D` embeddings.
- [`06c_linear_vs_mlp_head_comparison.ipynb`](./06c_linear_vs_mlp_head_comparison.ipynb) — Head-to-head `Linear vs MLP` comparison: regime effects, generalization gap (`Overfitting Gap = Val Loss − Train Loss`), and paired `Cluster Bootstrap` by `patient_id`.
- [`06d_optuna_and_5fold_single_models.ipynb`](./06d_optuna_and_5fold_single_models.ipynb) — Individual `Optuna TPE` hyperparameter tuning and full `5-Fold CV` across all 5 single-backbone architectures (`n = 6,924`).
- [`06e_ensemble_fusion_and_cpu_latency.ipynb`](./06e_ensemble_fusion_and_cpu_latency.ipynb) — Ensemble `Fusion` matrix (`25` combinations: 5 single models + 10 pairs + 10 triplets) and the Accuracy vs CPU Latency (`<= 250 ms`) Pareto frontier.

### Block 4 (`Phase 2.6`): Probability Calibration, Triage Thresholds & Statistical/Geometric Audits
- [`07a_temperature_scaling_and_thresholds.ipynb`](./07a_temperature_scaling_and_thresholds.ipynb) — Post-hoc `Temperature Scaling`, Reliability Diagrams (`ECE`), clinical triage threshold selection, and Operating Curve analysis.
- [`07b_statistical_and_domain_audit.ipynb`](./07b_statistical_and_domain_audit.ipynb) — Domain & statistical audit: `Domain Classifier Probe`, `NO-MILK` ablation, paired `Cluster Bootstrap` over `1,378` patients, and `False-Reassurance Rate` triage cost analysis.
- [`07c_embedding_space_and_clustering_audit.ipynb`](./07c_embedding_space_and_clustering_audit.ipynb) — Read-only geometric audit of the `1920D` embedding space (`Dev Pool Fold 0`, `n = 1,395`): `PCA` variance & effective dimensionality, out-of-sample `LDA`, `t-SNE` and `UMAP` projections (by 6 subtypes and 4 sources), unsupervised `K-Means` (`ARI`, `NMI`, `Silhouette`), and centroid analysis of missed melanomas.

### Block 5 (`Phase 3` & Stage 3.5 Hardening): Production ONNX Export, `k-NN`, Patch Localizer (`Auto-Crop`) & Risk Control
- [`08a_onnx_export_knn_and_triage_demo.ipynb`](./08a_onnx_export_knn_and_triage_demo.ipynb) — Final 3-backbone refit on `100% Dev Pool`, `PyTorch ↔ ONNX` parity check (`max_abs_diff = 1.07e-6`), CPU latency benchmark, zero-leakage audit of `knn_index.npz` (`2,033` images), `Top-3 k-NN` retrieval, and 5 deterministic Glasgow (`NICE NG12`) triage scenarios.
- [`08b_visual_gallery_and_error_cases.ipynb`](./08b_visual_gallery_and_error_cases.ipynb) — Visual error gallery (`Dev Pool OOF`): representative samples across all 6 classes and 3 triage zones, missed melanomas (`False-Reassurance`), false positives, subtype confusions (`scc → bcc`, `mel → nev`), `ISIC MILK` near-duplicates, and explainability heatmaps (`Grad-CAM + DINOv2 16×16 Patch Attention`).
- [`08c_patch_localization_and_anomaly_autocrop.ipynb`](./08c_patch_localization_and_anomaly_autocrop.ipynb) — Training-free `TwoStagePatchLocalizer` (`k-Center Greedy Coreset 1%..25% × 224/320/448` over `12D CIE L*a*b* + Sobel` patch descriptors, 8-compass surround contrast, and `ITA°` skin-tone gating) with padded `Auto-Crop` on full originals (`ISIC_5009385.jpg`, `3264×2448`), multi-scale zoom stress-test (`1.0× → 4.0×`), `Leave-One-Type-Out` & `1920D` Open-Set OOD detection on `1,220` unmapped `ISIC Clinical` images, `95%` Conformal Prediction Sets, and soft Glasgow logit-shift analysis.
- [`08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb`](./08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb) — Controlled from-scratch training ablation with `TwoStagePatchLocalizer` and `SFS` watermark shortcut stress-test on `Fitzpatrick17k` (`n = 1,460`, `+7.85 pp` Subtype F1, `+18.46 pp` on `ISIC Clinical`, `+0.00 pp` `SFS` shift on nevi).
- [`08e_risk_control_dca_and_crop_baselines.ipynb`](./08e_risk_control_dca_and_crop_baselines.ipynb) — Methodological hardening: `Nested 5-Fold ECE`, class-conditional `Mondrian 95%` Conformal & `Conformal Risk Control (CRC)`, `Decision-Curve Analysis (DCA)`, `Risk-Coverage (AURC)`, and fair `Auto-Crop` vs `Center-Crop`, `2×2`, and `3×3 Tiling` baselines.
- [`08f_multi_lesion_personal_skin_map_and_capture.ipynb`](./08f_multi_lesion_personal_skin_map_and_capture.ipynb) — `Personal Skin Map` (`Multi-ROI Top-K` with blue-pen/fold rejection + intra-patient "ugly duckling" ranking across `62` multi-lesion `Dev Pool` patients) and `Adaptive Capture Advisor` benchmark.
- [`08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb`](./08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb) — Full `5-Fold` ensemble ablation on `100% Dev Pool (n = 6,924)`: `Raw` vs `Auto-Crop v1 → v2` (diagnosing & fixing the `v1` macro-crop bug, recovering `+7.08 pp`) vs `Mixed v2 → 2-View TTA` (statistical parity `p = 0.958`, bootstrap `B = 1000`).

### Block 6 (`Phase 4` & VLM Benchmark): Final Blind Evaluations & 4-Way VLM/LLM Comparison
- [`09a_phase4_internal_test_blind_evaluation.ipynb`](./09a_phase4_internal_test_blind_evaluation.ipynb) — Single-shot blind evaluation of frozen `model.onnx` on **`Internal Test (n = 367, 231 unseen patients, 0% leakage)`**: `Sub F1 = 0.6947`, `Triage AUC = 0.9331`, `Mal Green FRR = 1.15%`, `CPU = 109.7 ms`, image degradation stress-test, and error gallery.
- [`09b_phase4_external_test_stanford_ddi.ipynb`](./09b_phase4_external_test_stanford_ddi.ipynb) — Single-shot blind external stress-test on **`Stanford DDI (n = 656, 0% leakage)`**: `Domain Shift` audit (`All AUC = 0.5672`, `Mapped 341 = 0.6532`, `Unmapped OOD 315 = 0.3659`), Fitzpatrick skin-type disparity (`FST V–VI = 0.4368`), and `21/21` melanoma non-Green safety retention (`Mal FRR = 0.58%`).
- [`10_vlm_medgemma2_vs_dermatriage_onnx.ipynb`](./10_vlm_medgemma2_vs_dermatriage_onnx.ipynb) — Fair 4-way `describe-first` Zero-Shot benchmark comparing **`DermaTriage ONNX` (CPU)** against **`OpenAI GPT-5`**, local **`Google MedGemma 2 E4B`**, and **`OpenAI GPT-4.1-mini`** across all `1,023` blind test images (`Internal Test 367` + `Stanford DDI 656`) plus spatial localization comparison (`ConvNeXt Grad-CAM` + `TwoStagePatchLocalizer` vs `MedGemma 2 BBox`).
