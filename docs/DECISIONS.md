# Architectural Decision Records (ADR) — DermaTriage (v1.0)

## ADR-001: Zero-Leakage Dataset Governance & Strict Artifact Cleaning
- **Status**: Approved (Phase 1)
- **Context**: Combining open dermatology datasets risks patient leakage across splits, domain skew from unmapped labels, and shortcut learning from watermarks.
- **Decision**:
  1. Exclude `1,220` `unmapped` images from `ISIC Clinical Close-up` (retaining `79` verified 6-class images) and `595` images from `Fitzpatrick17k` (due to `SFS` watermarks and 92.8% malignant skew).
  2. Restrict `ISIC MILK` (`4,744` images, lacking `patient_id`) strictly to `Dev Pool`, excluding it from `Internal Test` and from the `k-NN` index.
  3. Split `PAD-UFES-20 + ISIC Clinical + MED-NODE` via `StratifiedGroupKFold` strictly by `patient_id` (`0%` leakage): `Dev Pool` (`6,924`, 5 folds), `Internal Test` (`367`), and locked `External Test` (`656` `Stanford DDI`).
- **Consequences**: Reproducible, leak-free splits (`data/splits/v2/split_manifest.json`, `0` SHA-256 duplicates, `0` patient overlap).

---

## ADR-002: Dual-Classifier Multi-Task Architecture (`6 Subtypes + 3 Triage Zones + Embedding`)
- **Status**: Approved (Phase 1–2)
- **Context**: A single 6-class head allows probability leakage between malignant subtypes (`bcc`, `scc`, `mel`) and discards precancer (`ack`) in binary setups.
- **Decision**: Every vision model outputs three tensors from a shared backbone (`ml/models/dermatriage_multitask.py`):
  1. **Classifier 1 (`classifier_subtype`)**: 6 classes (`bcc`, `scc`, `ack`, `sek`, `mel`, `nev`).
  2. **Classifier 2 (`classifier_triage`)**: 3 clinical zones (`malignant`, `precancer`, `benign`).
  3. **Embedding**: L2-normalized feature vector for `k-NN` retrieval and domain auditing.
  No hidden MLP layers are added on top of the backbone in production (`Dropout` + `Linear`). Controlled ablation (`ml/training/mlp_head_ablation.py`, `notebooks/06b`–`06c`) confirmed that a 2-layer `MLP-256` (`LayerNorm + GELU + Dropout 0.3`) improves `sub_Macro_F1` by `+2.34 pp` only under a frozen backbone (`FE`), yields zero gain under `Full FT` (`-0.16 pp`, paired cluster bootstrap `p = 0.918`, while dropping `mel_Recall` by `-4.10 pp`), and significantly overfits when stacked over `1920D` embeddings (`0.49–2.10M` head parameters, `-3.32 pp` vs `Soft Voting`, `p < 0.001`).
- **Consequences**: Direct clinical risk aggregation without discarding `ack`, clean transfer learning, and shared embeddings without a second inference model.

---

## ADR-003: Decoupled Clinical Triage (`Classifier 2 + Glasgow 7-Point Checklist NICE NG12`)
- **Status**: Approved (Phase 1–2)
- **Context**: Public skin lesion datasets do not include Glasgow 7-point checklist answers; synthesizing questionnaire answers from labels causes target leakage.
- **Decision**: Keep clinical anamnesis strictly outside neural network weights. Combine calibrated `Classifier 2` probabilities with the weighted Glasgow 7-point checklist (NICE NG12: major features = 2 pts, minor = 1 pt, referral threshold `>= 3`) via a deterministic unilateral escalation matrix (`Red / Yellow / Green + inconclusive_quality`). Glasgow can only escalate risk, never downgrade visual model alerts.
- **Consequences**: Transparent, auditable clinical logic; final thresholds and wording require dermatologist review prior to any clinical use.

---

## ADR-004: Training on Windows GPU (`data/cache_320/`), CPU ONNX Inference on Linux VPS
- **Status**: Approved (Phase 2)
- **Context**: Local training runs on Windows 11 with NVIDIA RTX 3060 12GB, while production deployment targets a cost-effective Linux VPS without GPU (`≤ 250 ms/image`).
- **Decision**: Train in PyTorch + CUDA + AMP using a one-time `320×320` LANCZOS training cache (`data/cache_320/`, keeping `data/raw/` immutable) for `Dev Pool`, while final evaluation (`Internal Test`, `DDI`) and production inference always read raw originals. Export the winning ensemble to CPU-optimized ONNX Runtime.
- **Consequences**: ~2.3–10× faster epoch I/O during CV without distorting validation metrics (verified on `Fold 0` originals: `mean_abs_diff = 0.023`).

---

## ADR-005: Heterogeneous 3-Model Probability Ensemble (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`) & 100% Dev Pool Production Retraining
- **Status**: Approved (Phase 2–3, Stages 2.4a–3.1)
- **Context**: Systematic 5-backbone tournament (`EfficientNet-B0`, `ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small`, `BiomedCLIP`) across `FE / Partial FT / Full FT`, 15-trial Bayesian `TPE` `Optuna` tuning, `5-Fold CV`, and all 25 fusion combinations (`5` singles + `10` pairs + `10` triples). To satisfy `Evaluated Procedure == Deployed Artifact` (`CB-1`), the production `model.onnx` cannot cherry-pick single validation folds.
- **Decision**: Adopt equal-weight probability-level Soft Voting of **3 distinct architectural families** (`Modern CNN ConvNeXt-Tiny` + `Hierarchical ViT Swin-Tiny` + `Self-Supervised ViT DINOv2-Small`), and retrain each of the 3 winning backbones on **100% of `Dev Pool` (`n = 6,924`)** using their exact 5-fold validated hyperparameters for the median best epoch across the 5 CV folds (`convnext_tiny: 8`, `swin_tiny: 10`, `dinov2_small: 11`):
  - Achieved best `5-Fold OOF` performance: `sub_Macro_F1 = 0.6898` (`0.7353` on clean `patient_id` pool), `tri_Macro_F1 = 0.8058` (`0.8387` clean `patient_id`), `Triage ROC-AUC = 0.9216` (`0.9305` clean `patient_id`).
  - **0% pretraining contamination** (`ImageNet-1k` / `LVD-142M`), unified ImageNet normalization, and total CPU ONNX Runtime FP32 latency **`106.05 ms` mean / `112.11 ms` p95** (well within the `≤ 250 ms` budget).
- **Consequences**: All 3 100%-Dev-Pool models are packaged into a single unified ONNX graph (`model.onnx`) verified by SHA-256 startup checks (`OnnxPredictor`).

---

## ADR-006: Out-of-Fold `Temperature Scaling`, Prior Shift Audit & Soft Glasgow Logit Shift
- **Status**: Approved (Phase 2, Stage 2.6)
- **Context**: Label smoothing and probability averaging shift raw softmax confidences, and raw `argmax` misses flat melanomas.
- **Decision**: Fit scalar temperatures strictly out-of-fold on `5-Fold OOF` (`T_subtype = 0.8262`, `T_triage = 0.8583`), reducing `ECE` to **`0.0096`** (Classifier 1) and **`0.0103`** (Classifier 2). Set clinical operating thresholds (`tau_malignant = 0.35`, `tau_mel = 0.20`, `tau_precancer = 0.25`, `tau_benign = 0.75`, `triage_entropy_limit = 0.75`), achieving `93.93%` Malignant Red-zone Recall (`2.66%` False-Reassurance Rate). Provide explicit Bayesian `Prior Shift` tables across `1%–20%` target prevalences and support continuous Soft Glasgow Logit Shifting (`logit_malignant + alpha * glasgow_score`).
- **Consequences**: Honest calibrated probabilities, explicit prior-shift transparency, and high oncological sensitivity before Glasgow escalation.

---

## ADR-007: Strictly Isolated `Dev Pool` `k-NN` Retrieval (No Destructive Hair Removal)
- **Status**: Approved (Phase 1–3)
- **Context**: Showing visually similar cases improves UX transparency, but test leakage into the index or false reassurance from benign neighbors is hazardous; morphological hair removal risks erasing fine pigment structures.
- **Decision**: Omit morphological hair removal. Build the `k-NN` index strictly from verified permissive `Dev Pool` images (`PAD-UFES-20` + `ISIC Clinical`, `0` test images, verified by `pytest`), display confirmation method and a mandatory disclaimer that visual similarity is not a diagnosis, and never allow `k-NN` to lower triage alertness.
- **Consequences**: Safe, auditable visual reference retrieval with zero extra vision backbones.

---

## ADR-008: Zero Raw Photo Retention & Salted Telemetry
- **Status**: Approved
- **Decision**: Process user photos strictly in RAM (`io.BytesIO`) and Docker `tmpfs` (`/tmp:size=2G`). Persist only anonymized metadata (`HMAC-SHA256` salted `client_hash`, `request_id`, timestamp, model version, triage zone, latency) to PostgreSQL 16.

---

## ADR-009: Zero Cognitive Anchoring in Doctor Encounter Memo PDF
- **Status**: Approved
- **Decision**: Generate in-memory PDF memos (`bot/services/pdf_report.py`) containing the lesion photo, Glasgow checklist answers, consultation questions, and regulatory disclaimer, while strictly omitting raw AI class probabilities so they do not bias an in-person dermatologist.

---

## ADR-010: Trilingual Localization (`EN / RU / KO`) & Telegram-First Interface
- **Status**: Approved
- **Decision**: Deliver primary user interaction via Telegram Bot (`aiogram 3`) with a full trilingual UI (`EN / RU / KO` — English, Russian, Korean; `bot/locales/`), keeping `miniapp/` (Vite + TypeScript) as a planned extension.

---

## ADR-011: Two-Stage Patch-Anomaly Localizer (`Auto-ROI Macro Crop`) & Open-Set Coreset / Conformal Anomaly Gate
- **Status**: Approved (Phase 3.5 — Original Scientific Contribution)
- **Context**: Standard 224×224 classifiers fail when users capture wide-field / distant smartphone photographs (e.g., `ISIC_5009385.jpg` `3264×2448` lower leg where the lesion occupies `< 1%` of the frame and shrinks to `5×5` pixels under full-frame resize) or when patients submit dermatoses outside the 6 trained classes (`1,220` `ISIC Clinical unmapped` images). Supervised object detectors cannot be trained honestly without ground-truth bounding boxes.
- **Decision**:
  1. Implement `TwoStagePatchLocalizer` (`ml/anomaly/patch_localizer.py`) combining a **PatchCore-style `k-Center Greedy Coreset Memory Bank` (`10%` normal skin patch prototypes)** at `448×448` scan resolution (`32×32` patch grid) with `DINOv2` self-attention and intra-image `CIE L*a*b*` skin-context contrast (plus physiological `ITA°` skin-tone estimation).
  2. When a focal lesion occupies a small fraction of a wide-field frame (`regime == "distant_auto_cropped"`), apply adaptive thresholding + `25%` context padding to **crop the square macro ROI directly from the full-resolution original image (`data/raw/`)** before passing to the 6-class classifier (`+48.36 pp` `sub_Macro_F1` and `+27.50 pp` `Melanoma Red Recall` recovery at `3.0×` camera distance; `89.6%` ROI Center-Hit Rate).
  3. Guard the Green zone against unknown dermatoses using `OpenSetSemanticAnomalyDetector` (`1920D Coreset + Class Centroid Distance + 95% Split-Conformal Prediction Sets`), validated via `Leave-One-Type-Out` (`LOTO`) and on all `1,220` real `ISIC Clinical (unmapped)` photographs with zero exposure to `Internal Test` or `Stanford DDI`.
