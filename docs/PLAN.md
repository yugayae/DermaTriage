# DermaTriage (v1.0): Development Plan & Reproducibility Protocol

**Approval Date:** 2026-11-21  
**Project Version:** `v1.0` (initial system release)

---

## 1. Experimentation & Production Governance Rules
1. Every experiment must persist its configuration, random seed(s), model weights (`.pt`/`.onnx`), and per-sample predictions (`predictions.csv` on `Val` and `Test`) to disk.
2. No manual transcription tables or ad-hoc recalculations without backing primary CSV artifacts.
3. The **exact model artifact** evaluated on `Internal Test` and `External Test` is the one deployed to the production API (`Evaluated Artifact == Deployed Artifact`).

---

## 2. Datasets & Zero-Leakage Splitting Protocol

### 2.1. Selected Datasets in `data/raw/`
1. **`PAD-UFES-20`** (`2,298` images, `CC BY 4.0`) — 1,373 patients; smartphone clinical photos; `ack`: 730, `bcc`: 845, `nev`: 244, `sek`: 235, `scc`: 192, `mel`: 52.
2. **`ISIC Clinical Close-up`** (`79` target-class images, `CC-0`/`CC-BY`) — `bcc`: 29, `mel`: 20, `nev`: 15, `scc`: 15 with `patient_id`.
3. **`MED-NODE`** (`170` images, `research_ok`) — 170 patients; `mel`: 70, `nev`: 100.
4. **`ISIC MILK`** (`4,744` images, `CC-BY-NC`) — 6 target classes only (`bcc`: 2,522, `nev`: 755, `scc`: 491, `mel`: 450, `sek`: 403, `ack`: 123); lacks `patient_id` and is restricted strictly to `Dev Pool`.
5. **`Stanford DDI`** (`656` images, `CC BY-NC 4.0`) — 171 malignant (including **21 melanomas**), 481 benign, 4 precancer; Fitzpatrick skin phototypes `FST I–VI`.

### 2.2. Split Scheme
1. **`Internal Test` (`367` images, ~15% of patients from `PAD-UFES-20 + ISIC Clinical + MED-NODE`):** partitioned via `StratifiedGroupKFold` strictly by `patient_id` (0% leakage).
2. **`Dev Pool` (`6,924` images):** remaining 85% of patients + `ISIC MILK`, partitioned into 5 `StratifiedGroupKFold` folds for model selection, loss/augmentation ablations, and threshold calibration.
3. **`External Test` (`656` `Stanford DDI` images):** completely locked until final evaluation (single blind pass at the end with 95% CIs and breakdown across skin phototypes `FST I–II`, `III–IV`, `V–VI`).

---

## 3. System Architecture (Hybrid Approach)
1. **Visual Multi-Task Neural Network (`ONNX Runtime` on CPU):**
   - **Classifier 1 (6 subtypes):** `bcc`, `scc`, `ack`, `sek`, `mel`, `nev`.
   - **Classifier 2 (3 triage zones):** `Malignant` (`mel`, `bcc`, `scc`), `Precancer` (`ack`), `Benign` (`nev`, `sek`).
   - **Embedding output (`embedding`):** L2-normalized feature vector for retrieving **Top-3 visually similar verified cases** (`k-NN`).
2. **Clinical Rules Module (Glasgow 7-Point Checklist, NICE NG12):**
   - Independent assessment of lesion dynamics and symptoms (growth, shape/color change, bleeding, itching; referral threshold $\ge 3$ points).
   - Combined with `Classifier 2` via a deterministic decision matrix (`Red / Yellow / Green` zone) without leaking synthetic questionnaire answers into neural network weights.
3. **Clinician Encounter Memo PDF (`Zero Anchoring`)** for in-person dermatology consultations.

---

## 4. Detailed Phase 2 Roadmap (Model Training & Hyperparameter Tuning)

| Stage | Name | Scope & Artifacts |
|---|---|---|
| **2.1** | **Training Infrastructure (`ml/`)** | Unified Multi-Task pipeline (`Classifier 1: 6 subtypes` + `Classifier 2: 3 zones` + `L2-embedding`), AMP on RTX 3060, auto-saving `config.json`, `.pt` weights, `oof_predictions.csv`, `oof_embeddings.npz`, and `metrics.json` (including per-source breakdown). Smoke test (1 epoch). |
| **2.2** | **Official `Baseline`** | `EfficientNet-B0` (`Fine-Tuning`, `Cross-Entropy`, basic augmentations) on `5-Fold CV`. Notebooks `notebooks/05a_baseline_effnet_b0.ipynb` and `notebooks/05b_cache320_vs_raw_verification.ipynb`. |
| **2.3** | **Loss & Augmentation Ablation** | Controlled comparison of `Cross-Entropy` vs `Weighted CE` vs `Focal Loss` + basic vs strong augmentations on `Baseline`. Notebook `notebooks/05c_loss_and_augmentation_ablation.ipynb`. |
| **2.4a** | **Screening `5 Backbones × 3 Regimes` & `Linear vs MLP` Ablation** | Comparing `FE` vs `Partial FT` vs `Full FT` across 5 models (15 runs, `notebooks/06a_backbone_regimes_linear_head.ipynb`) + controlled ablation of `Linear Head` vs nonlinear `MLP` heads with hidden layers (`notebooks/06b_mlp_head_experiments.ipynb`, `notebooks/06c_linear_vs_mlp_head_comparison.ipynb`). |
| **2.4b** | **`Optuna` Tuning for All 5 Backbones** | Per-backbone hyperparameter optimization (`lr`, `backbone_lr_mult`, `weight_decay`, `dropout`, `loss_type`, `lambda_triage`) across all 5 models (`Full FT`, up to 15 trials, `enqueue_trial`, `MedianPruner`). |
| **2.4c** | **`5-Fold CV` with Optimal Hyperparameters** | Full `5-Fold CV` across all 5 models using `Optuna`-tuned parameters + persisting `oof_embeddings.npz` (`notebooks/06d_optuna_and_5fold_single_models.ipynb`). |
| **2.5** | **Fusion Matrix (10 Pairs + 10 Triples)** | Exhaustive evaluation of all $C_5^2 = 10$ pairs and $C_5^3 = 10$ triples on `5-Fold OOF` + CPU latency benchmarking → selection of the `v1.0` ensemble winner (`notebooks/06e_ensemble_fusion_and_cpu_latency.ipynb`). |
| **2.6** | **Calibration, Thresholds & Statistical/Geometric Audit** | `Temperature Scaling` (`ECE`), clinical threshold selection and freeze (`notebooks/07a_temperature_scaling_and_thresholds.ipynb`), `Domain Classifier Probe`, `NO-MILK` ablation and paired `Cluster Bootstrap` (`notebooks/07b_statistical_and_domain_audit.ipynb`), plus read-only `1920D` embedding space audit (`PCA`, `LDA`, `t-SNE`, `UMAP`, `K-Means` `ARI/NMI/Silhouette` in `notebooks/07c_embedding_space_and_clustering_audit.ipynb`). |

### 4.1. I/O Engineering Optimization (`data/cache_320/`)
During the initial Stage 2.1 smoke test (`efficientnet_b0`, `Fold 0`, `num_workers=0`), a single epoch took `198.6 s` due to repeated decoding of high-resolution originals (`2000–3000 px`) from external drive `F:\`. To eliminate this CPU/I/O bottleneck:
- Raw originals in `data/raw/` remain **100% immutable**.
- `scripts/build_image_cache.py` builds a one-time **`320×320`** downscaled cache (`LANCZOS`, `JPEG quality=95`) for `Dev Pool` in `data/cache_320/` (git-ignored), paired with multi-worker data loading (`num_workers=4`, `persistent_workers=True`).
- The `320×320` headroom over the `224×224` network input (~43% per side) preserves visual fidelity under `RandomResizedCrop` and rotations.
- Final evaluation on `Internal Test` and `External Test (Stanford DDI)` (Phase 4), as well as production inference, always operate **directly on raw originals**.
