# DermaTriage (v1.0)

Research-oriented hybrid skin lesion analysis and clinical routing (triage) platform combining a unified Multi-Task vision model (**Классификатор 1**: 6 lesion subtypes + **Классификатор 2**: 3 clinical triage zones + shared **embedding** for Top-3 `k-NN` similar verified cases), a decoupled **Glasgow 7-Point Checklist (NICE NG12)** rule engine, trilingual localization (RU / EN / KO), a Telegram bot (`aiogram 3`), a `FastAPI` + `ONNX Runtime` backend, and strict data governance.

> **Clinical & Regulatory Disclaimer**: DermaTriage is strictly an experimental research and educational tool. It is **not** a certified medical device and does **not** provide clinical diagnoses. It provides model probability estimates and routing recommendations or abstains when image quality is substandard. Always consult a certified dermatologist or oncologist for professional medical evaluation.

---

## Architecture Overview

1. **Client Tier**:
   - **Telegram Bot (`bot/`)**: `aiogram 3` bot with trilingual dialogs (🇷🇺 Русский / 🇬🇧 English / 🇰🇷 한국어), interactive Glasgow 7-point checklist (NICE NG12), and in-memory **Doctor Clinical Memo PDF** generator (`Zero Anchoring`).
   - **Telegram Mini App (`miniapp/`)**: Planned interactive web UI (Vite + TypeScript).
2. **Service Tier**:
   - **Backend API (`backend/`)**: `FastAPI` service performing magic byte & decompression bomb validation (`ImageValidator`), blur/quality gating, CPU `ONNX Runtime` inference, and temperature-calibrated scoring.
   - **Database**: `PostgreSQL 16` storing salted anonymous audit telemetry (`HMAC-SHA256`). Raw user photos are **never** saved to disk or DB.
3. **ML Core (`ml/`)**:
   - **Unified Multi-Task Model (`model.onnx`)**:
     - **Классификатор 1 (6 подтипов):** `bcc`, `scc`, `ack`, `sek`, `mel`, `nev`.
     - **Классификатор 2 (3 зоны триажа):** `malignant`, `precancer`, `benign`.
     - **Embedding + `k-NN`:** cosine retrieval of 3 visually similar verified cases strictly from `Dev Pool` (`PAD-UFES-20` + `ISIC Clinical`, zero test leakage).
   - **Decoupled Triage Matrix (`Классификатор 2 + Glasgow NICE NG12`)**:
     - 🔴 `urgent_referral` (Красная зона)
     - 🟡 `routine_consultation` / `inconclusive_quality` (Жёлтая зона)
     - 🟢 `self_monitoring` (Зелёная зона)

---

## Final Evaluation Results (`DermaTriage v1.0`, Phase 4 Blind Tests)

Frozen production bundle: `ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small` (`model.onnx`, CPU mean `109.7 ms`, p95 `125.6 ms`, `106 passed` in `pytest`, `0%` test leakage). Full details in [docs/TECH_REPORT.md](docs/TECH_REPORT.md), [09a_phase4_internal_test_blind_evaluation.ipynb](notebooks/09a_phase4_internal_test_blind_evaluation.ipynb), [09b_phase4_external_test_stanford_ddi.ipynb](notebooks/09b_phase4_external_test_stanford_ddi.ipynb), and [10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb).

| Benchmark (Blind Originals) | `n` | `Subtype Macro-F1` | `Triage Macro-F1` | `Triage ROC-AUC (95% CI)` | `Melanoma Non-Green` | `Malignant Green FRR (G=0)` |
|---|---:|---:|---:|---|---|---|
| **`Internal Test` (231 unseen patients)** | **367** | **`0.6947`** | **`0.8698`** | **`0.9331 [0.898, 0.964]`** | **`86.7%` (`100%` no-form)** | **`1.15% (2/174)`** |
| **`Stanford DDI` (External Stress-Test)** | **656** | `0.2647` *(341 mapped)* | `0.4834` | **`0.5672 [0.511, 0.622]`** *(Mapped: `0.6532`)* | **`100.0% (21/21)`** | **`0.58% (1/171)`** |

### Fair Zero-Shot VLM Comparison (`Google MedGemma 2 E4B` vs `DermaTriage ONNX`, `n = 1 023`)
Evaluated read-only with a `describe-first` prompt in [10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb):
- **In-Domain (`Internal Test 367`):** `DermaTriage ONNX` outperforms Zero-Shot `MedGemma 2 E4B` (`Triage AUC 0.9331 vs 0.7520`, `Sub F1 0.6947 vs 0.3433`, `Mal Green FRR 1.15% vs 9.77%`, `19×` faster on CPU `109.7 ms` vs RTX 3060 GPU `2 096 ms`).
- **Out-of-Domain (`Stanford DDI 656`):** `MedGemma 2 E4B` ranks better on rare OOD / `FST V–VI` (`All AUC 0.6464 vs 0.5672`, `FST V–VI AUC 0.6125 vs 0.4368`), but fails clinical safety (`Malignant Green FRR = 55.0%`, `Melanoma Green FRR = 76.2% [16/21]` vs `0.58%` and `0.0%` for `DermaTriage`).

---

## System Requirements
- **Training Workstation**: Windows 11, Python 3.11.9, NVIDIA RTX 3060 12GB (CUDA).
- **Inference Server (VPS)**: Linux (2–4 vCPU, 4–8 GB RAM, CPU `ONNX Runtime`, Docker & Docker Compose).

---

## Quickstart

### 1. Verify Environment
```powershell
python scripts/check_environment.py
```

### 2. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```

### 3. Run Automated Tests
```powershell
pytest -v
```

### 4. Production Docker Deployment
```bash
docker compose --env-file .env -f deploy/docker-compose.prod.yml up -d --build
```

---

## Repository Structure
```text
DermaTriage/
├── artifacts/                 # Saved experiment configs, weights (.pt/.onnx), predictions.csv
├── backend/app/               # FastAPI inference service, ImageValidator & PostgreSQL telemetry
├── bot/                       # aiogram 3 Telegram bot, locales (ru/en/ko) & PDF generator
├── configs/                   # Profile YAML configurations
├── data/                      # Immutable raw data, metadata & zero-leakage splits (data/splits/v2/)
├── deploy/                    # Dockerfile.api, Dockerfile.bot, docker-compose.prod.yml, Nginx
├── docs/                      # Project documentation
│   ├── TECH_REPORT.md         # Final Technical Report (Phase 1–4 summary & limitations)
│   ├── PROJECT_PROPOSAL.md    # Project proposal (v1.0) + PROJECT_PROPOSAL.pdf
│   ├── PLAN.md                # Development & evidence protocol (v1.0)
│   ├── STATUS.md              # Phase tracking & acceptance gates
│   ├── DATA_GOVERNANCE.md     # Dataset provenance, licensing & split registry
│   ├── ARCHITECTURE.md        # System & ML architecture specification
│   ├── SECURITY.md            # STRIDE threat model, privacy & medical safety
│   ├── DECISIONS.md           # Architectural Decision Records (ADRs)
│   └── DEPLOYMENT.md          # Staging & production runbook
├── miniapp/                   # Telegram Mini App (Vite + TypeScript)
├── ml/                        # Canonical preprocessing, PyTorch models, training, ONNX export
├── notebooks/                 # Reproducible Jupyter notebooks (01–04 EDA & splits, Phase 2–4 experiments)
├── scripts/                   # Dataset download & environment audit scripts
└── tests/                     # Unit, API, bot, integration & security test suites
```
