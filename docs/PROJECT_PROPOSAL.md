# Project Proposal & Technical Specification

**Project:** `DermaTriage` (v1.0)  
**Topic:** Hybrid Smartphone Skin Lesion Analysis and Clinical Routing (Triage) System Based on a Computer Vision Ensemble (`ONNX`) and the Glasgow 7-Point Checklist (`NICE NG12`)

> **Medical Disclaimer:** DermaTriage is an experimental scientific research prototype. It is **NOT a medical device**, does NOT provide a clinical diagnosis, and does NOT replace an in-person consultation with a board-certified dermatologist or oncologist.

---

## 1. Introduction

Early detection of malignant skin neoplasms (melanoma, basal cell carcinoma, and squamous cell carcinoma) directly determines treatment outcomes. At the primary care and self-screening stage, however, patients frequently delay clinical visits or capture low-quality smartphone photographs (taken from too far away, under poor illumination, or with motion blur).

The goal of this project is to build an open-source, reproducible, privacy-preserving system for primary screening and clinical routing (triage) of skin lesions. The system never retains user photographs on disk, validates image quality prior to inference, analyzes lesions using a calibrated heterogeneous vision ensemble, and combines the visual model score with patient responses to the clinical Glasgow 7-point checklist (`NICE NG12`) to deliver an actionable routing recommendation and a structured clinician encounter PDF memo.

---

## 2. Project Goal, Objectives, and Results

### Goal
Develop an end-to-end system (`Telegram Bot` + `FastAPI` + `ONNX Runtime`) that accepts a smartphone clinical photograph of a skin lesion together with responses to the Glasgow 7-point checklist, estimates risk across 3 clinical triage zones and 6 nosological subtypes, retrieves 3 visually similar verified reference cases, and generates a structured encounter memo for a dermatologist.

### Core Objectives
1. Collect, clean, and verify open clinical dermatology datasets using strict patient-level splitting (`0%` data leakage).
2. Engineer a unified Multi-Task training pipeline performing simultaneous 6-subtype classification, 3-zone clinical triage, and shared feature representation (`embedding`).
3. Conduct rigorous architecture, fine-tuning regime, hyperparameter, and ensemble selection via 5-fold cross-validation.
4. Calibrate output probabilities (`Temperature Scaling`) and freeze safety-oriented triage thresholds prior to unblinding test splits.
5. Build an auxiliary lesion auto-localization module for wide-field/distant shots (`TwoStagePatchLocalizer`) and a multi-gate image quality validator (`ImageValidator`).
6. Export the winning ensemble into a single unified `ONNX` artifact for fast CPU inference and deploy the complete service (`FastAPI`, `PostgreSQL`, trilingual `EN / RU / KO` `Telegram Bot`, and PDF report generator).
7. Execute a single-pass blind evaluation on the held-out `Internal Test`, an external stress test on `Stanford DDI`, and a fair comparative benchmark against a local medical VLM (`Google MedGemma 2 E4B`) and frontier cloud LLMs (`OpenAI GPT-5`, `GPT-4.1-mini`).

### Final Project Metrics (Success Criteria)
All final metrics were measured **strictly once** on completely isolated held-out test sets (zero retraining and zero threshold retuning). Complete confidence intervals and diagnostic plots are reported in [TECH_REPORT.md](./TECH_REPORT.md) and notebooks `notebooks/09a`, `09b`, and `10`.

| # | Dimension | Metric | Target | Result (`Internal Test`, n=367) | External Test (`Stanford DDI`, n=656) |
|---:|---|---|---:|---:|---:|
| 1 | Clean Working Dataset | Unique deduplicated images | ≥ 5,000 | **7,291** (`6,924` Dev + `367` Test) | **656** (external test) |
| 2 | 6-Subtype Classification | `Subtype Macro-F1` | ≥ 0.65 | **0.6947** | 0.2647 *(on 341 mapped)* |
| 3 | Clinical Triage (3 Zones) | `Triage Macro-F1` | ≥ 0.70 | **0.8698** | 0.4834 |
| 4 | Triage Discrimination | `Triage ROC-AUC` | ≥ 0.85 | **0.9331** | **0.5672** *(Mapped: 0.6532)* |
| 5 | Malignancy Detection | `Malignant Red Recall` | ≥ 85% | **92.5%** (161/174) | — |
| 6 | Safety (Melanoma) | Share of `mel` outside Green zone | ≥ 85% | **86.7%** *(100% without checklist)* | **100.0%** (21/21) |
| 7 | False Reassurance (`FRR`) | Malignancies routed to Green zone | ≤ 3.0% | **1.15%** (2/174) | **0.58%** (1/171) |
| 8 | Probability Calibration | `ECE` (subtypes / triage) | ≤ 0.05 | **0.0382 / 0.0315** | — |
| 9 | CPU Latency | Mean `model.onnx` runtime | ≤ 250 ms | **109.7 ms** (p95: 125.6 ms) | **109.7 ms** |
| 10 | Code Reliability | Automated `pytest` suite | 100% pass | **106 passed, 0 failed** | — |

---

## 3. System Architecture

The system follows a modular architecture composed of 6 components:

1. **Image Validation Module (`ImageValidator`)**
   - Verifies file magic bytes (`JPEG`/`PNG`/`WebP`), payload size (`≤ 15 MB`), decompression-bomb protection, minimum resolution (`≥ 128×128`), sharpness, and exposure.
   - Rejects `100%` of severely motion-blurred frames and `94%` of severely underexposed frames before running neural inference.
2. **Lesion Localization & Capture Guidance (`TwoStagePatchLocalizer` + `Adaptive Capture Advisor`)**
   - Determines whether a lesion was captured as a macro close-up or from a wide-field distance (using `CIE L*a*b*` color contrast).
   - On distant shots, localizes the lesion region of interest, provides actionable retake tips, and can detect up to 4 distinct lesions in a single wide-field photograph.
3. **Unified Multi-Task Ensemble (`model.onnx`)**
   - Combines 3 heterogeneous backbones: `ConvNeXt-Tiny` (CNN) + `Swin-Tiny` (Hierarchical ViT) + `DINOv2-Small` (Self-Supervised ViT).
   - Outputs calibrated probabilities for 6 subtypes (`Classifier 1`), 3 triage zones (`Classifier 2`), and a shared `1920D` feature embedding.
4. **Decoupled Clinical Triage Engine (`Decoupled Triage Engine`)**
   - Fuses calibrated visual model scores with the weighted Glasgow 7-point checklist (`NICE NG12`).
   - Enforces conservative safety precedence (`Red > Yellow > Green`): `Glasgow ≥ 3` immediately triggers urgent referral even if photo quality is poor; the Green zone is strictly unreachable unless all 7 checklist questions are answered "No".
5. **Similar Verified Case Retrieval (`k-NN Retrieval`)**
   - Retrieves the Top-3 visually similar verified cases from the permissive training reference pool (`2,033` images) via cosine similarity over `1920D` embeddings.
6. **Backend Service, Database & Client Layer (`FastAPI` + `PostgreSQL` + `Telegram Bot`)**
   - The Telegram bot (`aiogram 3`) provides a trilingual UI (`EN / RU / KO` — English, Russian, Korean), an interactive checklist flow, and an in-memory `Zero Anchoring` clinician PDF memo (sharing the photo and patient-reported symptoms without raw AI probabilities that could bias the physician).
   - Photographs are processed strictly in RAM and never written to disk; `PostgreSQL` persists only anonymized telemetry (`HMAC-SHA256`).

### Mapping Between 6 Subtypes and 3 Triage Zones

| Triage Zone | Subtypes | Clinical Group |
|---|---|---|
| **Red (`malignant`)** | `mel`, `bcc`, `scc` | Malignant neoplasms (melanoma, basal cell carcinoma, squamous cell carcinoma) |
| **Yellow (`precancer`)** | `ack` | Precancerous lesion (actinic keratosis) |
| **Green (`benign`)** | `nev`, `sek` | Benign lesions (nevus, seborrheic keratosis) |

---

## 4. End-to-End Workflow

1. The user uploads a skin lesion photograph to the Telegram bot and selects a language (`EN / RU / KO`).
2. The bot walks the user through the 7 brief Glasgow checklist questions (size, shape, and color change; diameter; inflammation; oozing/bleeding; itch/altered sensation).
3. `FastAPI` validates image integrity and visual quality. If `Glasgow ≥ 3`, Red-zone escalation takes precedence immediately.
4. The image is normalized via the canonical preprocessor and evaluated by `model.onnx` on CPU (`~110 ms`).
5. The decoupled triage engine combines calibrated visual probabilities with the Glasgow score to assign the routing zone (`urgent_referral`, `routine_consultation`, or `self_monitoring`).
6. The `1920D` embedding queries `knn_index.npz` to retrieve the 3 nearest verified reference cases.
7. The user receives a clear, non-diagnostic model score with a mandatory clinical disclaimer and an option to download a clinician PDF memo. Raw image bytes are immediately released from memory.

---

## 5. Technology Stack

- **Language & Compute:** Python 3.11, CUDA (training on NVIDIA RTX 3060 12 GB), CPU (production inference).
- **ML & Computer Vision:** PyTorch, `timm`, `torchvision`, Optuna, ONNX / ONNX Runtime, scikit-learn, SciPy, Pillow, NumPy, Pandas.
- **Backend & Database:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2, Alembic, PostgreSQL 16, Docker Compose.
- **Client & Reporting:** Telegram Bot (`aiogram 3`), ReportLab (PDF generation), Telegram Mini App (Vite + TypeScript).
- **Testing & Reproducibility:** `pytest` (106 automated tests), 24 reproducible Jupyter Notebooks (`notebooks/01`–`10`).

---

## 6. Datasets & Data Leakage Prevention

Only published open datasets of clinical (non-dermoscopic) photographs are used, with zero manual relabeling. During EDA, `1,220` unmapped `ISIC` images and `595` `Fitzpatrick17k` images (compromised by the `SFS` watermark creating a malignant shortcut) were excluded from production training.

| Dataset | License | Images | Role in Project |
|---|---|---:|---|
| **PAD-UFES-20** | `CC BY 4.0` | 2,298 | `Dev Pool`, `Internal Test`, `k-NN` index |
| **ISIC Clinical Close-up** | `CC0 / CC BY` | 79 | `Dev Pool`, `Internal Test`, `k-NN` index |
| **MED-NODE** | Research (UMCG) | 170 | `Dev Pool`, `Internal Test` |
| **ISIC MILK** | `CC BY-NC` | 4,744 | Training only (`Dev Pool`) |
| **Stanford DDI** | `CC BY-NC 4.0` | 656 | External blind stress test only |

**Core Data Hygiene Guarantees:**
- `Train / Val / Internal Test` splitting is performed strictly by `patient_id` (`StratifiedGroupKFold`) — zero patient overlap between training and testing.
- Two-tier deduplication audit completed (`SHA-256` exact hashing + `DINOv2` embedding cosine similarity).
- The external `Stanford DDI` benchmark remained completely isolated until the final single-pass blind evaluation.

---

## 7. Implementation Timeline (4 Weeks)

- **Week 1 — Data & Audit (`Phase 1`):** Dataset ingestion and EDA, removal of `Fitzpatrick17k` (`SFS`), duplicate auditing, and zero-leakage split generation (`notebooks/01`–`04`).
- **Week 2 — Baseline & Losses (`Phase 2.1–2.3`):** Multi-Task training pipeline, official `EfficientNet-B0` baseline (`Sub F1 = 0.5905`), loss and augmentation ablations (`notebooks/05a`–`05c`).
- **Week 3 — Models, Ensembles & Calibration (`Phase 2.4–2.6`):** 5-backbone screening (`FE / Partial / Full FT`), `Linear vs MLP` ablation, `Optuna` hyperparameter tuning, 25-combination fusion matrix, `Temperature Scaling`, and statistical/domain auditing (`notebooks/06a`–`07c`).
- **Week 4 — Production, Localizer & Blind Evaluation (`Phase 3–4`):** 100% `Dev Pool` retraining, `model.onnx` and `knn_index.npz` export, `FastAPI + Telegram Bot` integration, `TwoStagePatchLocalizer` research (`Auto-Crop v1→v2`, `Mondrian Conformal`, `DCA`), blind evaluations on `Internal Test (367)` and `Stanford DDI (656)`, and zero-shot VLM/LLM benchmarking including `Google MedGemma 2 E4B` (`notebooks/08a`–`10`).

---

## 8. Methodological & Engineering Rationale

### 8.1. Why the `ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small` Ensemble
- Combines 3 distinct visual inductive biases (modern convolutions + shifted-window hierarchical attention + self-supervised vision features).
- Statistically outperforms the strongest single model (`+2.34 pp` in `Macro-F1`, `p < 0.001`) and the `EfficientNet-B0` baseline (`+9.93 pp`).
- Runs in `~110 ms` on a standard CPU without GPU acceleration.

### 8.2. Why Specialized `ONNX` Over Zero-Shot VLMs / LLMs (`GPT-5`, `MedGemma 2 E4B`, `GPT-4.1-mini`)
- We ran a fair 4-way benchmark across all `1,023` test images (`notebooks/10`) comparing our `ONNX` ensemble against flagship **`OpenAI GPT-5`**, local medical **`MedGemma 2 E4B`**, and cost-efficient **`GPT-4.1-mini`**.
- In-domain (`Internal Test 367`), our `ONNX` ensemble (`109.7 ms` CPU, `$0`, 100% offline) outperformed **even frontier `OpenAI GPT-5`**: `Sub F1 0.6947` vs `0.4948`, `Triage AUC 0.9331` vs `0.8588`, `Mal FRR 1.15%` vs `3.45%`, and **`62×` faster** (`6,755 ms`).
- On external `Stanford DDI (656)`, even flagship `GPT-5` dropped to `AUC = 0.510` on dark skin `FST V–VI` (`Mal FRR = 60.4%`) and routed **`66.7%` (`14/21`) of melanomas into the Green zone** (`GPT-4.1-mini`: `42.9%`, `MedGemma 2`: `76.2%`) — compared to **`0.0%` (`0/21`) and `0.58%`** for `DermaTriage ONNX`. Meanwhile, zero-cost local `MedGemma 2 E4B` outperformed `GPT-5` on dark skin (`0.613` vs `0.510`) and unfamiliar `OOD` conditions (`0.621` vs `0.429`).

### 8.3. Why Linear Classification Heads Instead of `MLP`
- Controlled 5-fold ablation demonstrated that under `Full Fine-Tuning`, an `MLP` head offers no statistically significant gain (`p = 0.746`), while stacking hidden layers on top of the concatenated `1920D` embedding overfits and trails linear Soft Voting (`-3.18 pp`).

### 8.4. Why `Raw` Training + Conditional `Auto-Crop` Only on Distant Shots
- Experiment `08g` proved that aggressive cropping on macro close-ups removes surrounding healthy-skin context, whereas preserving `Raw` framing for macro inputs and applying `TwoStagePatchLocalizer` strictly on distant shots (`3×–4×`) delivers the optimal accuracy-to-latency trade-off.

### 8.5. Why `FastAPI + ONNX + PostgreSQL` with Zero Photo Storage
- `ONNX Runtime` enables deployment on an affordable CPU-only VPS without GPU infrastructure.
- Strict in-RAM photo processing paired with `HMAC-SHA256` salted telemetry enforces privacy-by-design.

---

## 9. Limitations, Ethics & Roadmap (`v2.0`)

### Key Limitations (`v1.0`)
1. **Skin Phototype & Rare Dermatosis Shift:** On the external `Stanford DDI` benchmark, discrimination drops as expected on dark skin phototypes (`FST V–VI AUC = 0.437`) and across 315 diagnoses outside the 6 trained classes (`AUC = 0.366`), though the 3-zone safety layer retained `100%` of melanomas (`21/21`) outside the Green zone.
2. **Training License Scope:** Because `ISIC MILK (CC BY-NC)` is included in `v1.0` training, current weights are strictly for academic/non-commercial research (commercial deployment requires retraining exclusively on a `CC-BY` pool).
3. **Checklist Subjectivity:** Patient self-reporting on the Glasgow scale can induce conservative over-triage; prospective clinical validation with dermatologists is mandatory prior to clinical deployment.

### Roadmap (`v2.0`)
- Expand training data with permissively licensed (`CC-BY`) `FST V–VI` cohorts.
- Integrate the `1920D OOD` detector and class-conditional `Mondrian Conformal` gate directly into the production deployment bundle.
- Add longitudinal lesion monitoring over time (`Temporal Tracking`).
- Connect a local medical VLM (`MedGemma 2 E4B`) as an **auxiliary conversational and OOD layer** on top of the calibrated ONNX triage core.

---

## 10. Dataset References & Repository Documentation

### Detailed Repository Documentation
- **Full Technical Report:** [docs/TECH_REPORT.md](./TECH_REPORT.md)
- **Phase Status & Acceptance Log:** [docs/STATUS.md](./STATUS.md)
- **Reproducible Notebooks (`Phase 1–4` + VLM):** [notebooks/README.md](../notebooks/README.md) (`notebooks/01`–`10`)

### Open Datasets Used
- **PAD-UFES-20:** Pacheco et al., *Data in Brief* 32 (2020) — https://data.mendeley.com/datasets/zr7vgbcyr2/1
- **ISIC Archive (`clinical: close-up` & `MILK`):** — https://www.isic-archive.com
- **MED-NODE:** Giotis et al., *Expert Systems with Applications* 42 (2015) — https://www.cs.rug.nl/~imaging/databases/melanoma_naevi/
- **Stanford DDI:** Daneshjou et al., *Science Advances* 8 (2022) — https://ddi-dataset.github.io/
