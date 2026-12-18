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

### Fair 4-Way Zero-Shot VLM / LLM Comparison (`DermaTriage ONNX` vs `OpenAI GPT-5` vs `MedGemma 2 E4B` vs `GPT-4.1-mini`, `n = 1 023`)
Evaluated read-only with an identical `describe-first` prompt in [10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb):
- **In-Domain (`Internal Test 367`):** `DermaTriage ONNX` (`109.7 ms` CPU, \$0, offline) beats even flagship **`OpenAI GPT-5`** (`Sub F1 0.6947 vs 0.4948`, `Triage F1 0.8698 vs 0.7359`, `Triage AUC 0.9331 vs 0.8588`, `Mal Green FRR 1.15% vs 3.45%`, `62×` faster than `6 755 ms`), as well as `MedGemma 2 E4B` (`AUC 0.7520`) and `GPT-4.1-mini` (`AUC 0.6916`).
- **Out-of-Domain (`Stanford DDI 656`):** Flagship `GPT-5` improves on light/medium skin (`Mapped 341 AUC 0.7504`), yet drops to `AUC 0.5100` on dark skin `FST V–VI` (`Mal Green FRR 60.4%`) and sends `66.7% (14/21)` of melanomas to `GREEN` (`GPT-4.1-mini`: `42.9%`, `MedGemma 2`: `76.2%`), whereas `DermaTriage ONNX` keeps **`100% (21/21)` of melanomas** and **`99.4%` of cancers (`FRR 0.58%`)** out of `GREEN`. Local `MedGemma 2 E4B` beats `GPT-5` on both `OOD 315` (`0.6211 vs 0.4292`) and `FST V–VI` (`0.6125 vs 0.5100`).

---

## System Requirements
- **Training Workstation**: Windows 11, Python 3.11.9, NVIDIA RTX 3060 12GB (CUDA).
- **Inference Server (VPS)**: Linux (2–4 vCPU, 4–8 GB RAM, CPU `ONNX Runtime`, Docker & Docker Compose).

---

## Quickstart (New Machine — One-Command Bootstrap)

All 25 notebooks in `notebooks/` ship **pre-executed with outputs and figures**, so they can be inspected immediately after extracting the archive or cloning the repository.

To restore model weights (`model.onnx`, `knn_index.npz`, `fold_0_best.pt`, OOF embeddings), download the 4 open datasets (`PAD-UFES-20`, `ISIC Clinical`, `ISIC MILK`, `MED-NODE` — 7,291 images), rebuild `data/cache_320/`, and verify all tests on a fresh machine:

```bash
# Optional: install dependencies directly via requirements.txt, or let setup_project.py install via pyproject.toml
pip install -r requirements.txt
python scripts/setup_project.py
```

Useful options:
- `python scripts/setup_project.py --check-only` — inspect current status without downloading.
- `python scripts/setup_project.py --weights-url "<URL>"` — pull `dermatriage-v1.0-weights.zip` from a custom HTTPS or Google Drive link.
- `python scripts/setup_project.py --weights-zip path/to/dermatriage-v1.0-weights.zip` — install weights offline from a local archive.
- `python scripts/setup_project.py --ddi-sas "sv=..."` — optionally download Stanford DDI (requires a personal Stanford AIMI SAS token).

### Manual Launch & Tests
```powershell
# 1. Check environment & run test suite (106 tests)
python scripts/check_environment.py
pytest -v

# 2. Launch FastAPI Backend + Telegram Bot locally (after setting TELEGRAM_BOT_TOKEN in .env)
.\start_dermatriage.bat
```

### Production Docker Deployment
```bash
docker compose --env-file .env -f deploy/docker-compose.prod.yml up -d --build
```

---

## Repository Structure
All production code is structured into modular Python packages (`ml/`, `backend/`, `bot/`, `scripts/`), while `notebooks/` preserves the 25 reproducible research and audit notebooks with pre-executed outputs and charts. Key deliverables:
- **Final Technical Report:** [docs/TECH_REPORT.md](docs/TECH_REPORT.md)
- **Defense Presentation:** [docs/DermaTriage_v1_Defense_Presentation_DS13.pptx](docs/DermaTriage_v1_Defense_Presentation_DS13.pptx)
- **Dependencies:** [requirements.txt](requirements.txt) and [pyproject.toml](pyproject.toml)

```text
DermaTriage/
├── artifacts/                 # Saved experiment configs, manifest.yaml, predictions.csv & figures
├── backend/app/               # FastAPI inference service, ImageValidator & SQLAlchemy telemetry
├── bot/                       # aiogram 3 Telegram bot, locales (ru/en/ko), visual cards & PDF memo
├── configs/                   # Profile YAML configurations & release_manifest.json
├── data/                      # Immutable raw data, metadata & zero-leakage splits (data/splits/v2/)
├── deploy/                    # Dockerfile.api, Dockerfile.bot, docker-compose.prod.yml, Nginx
├── docs/                      # Final Technical Report, Proposal, Governance, Architecture & Slides
│   ├── TECH_REPORT.md         # Final Technical Report (Phase 1–4 summary & limitations)
│   ├── DermaTriage_v1_Defense_Presentation_DS13.pptx  # Final Defense Presentation (13 slides)
│   ├── PROJECT_PROPOSAL.md    # Project proposal (v1.0) + PROJECT_PROPOSAL.pdf
│   ├── PLAN.md                # Development & evidence protocol (v1.0)
│   ├── STATUS.md              # Phase tracking & acceptance gates
│   ├── DATA_GOVERNANCE.md     # Dataset provenance, licensing & split registry
│   ├── ARCHITECTURE.md        # System & ML architecture specification
│   ├── SECURITY.md            # STRIDE threat model, privacy & medical safety
│   ├── DECISIONS.md           # Architectural Decision Records (ADRs)
│   └── DEPLOYMENT.md          # Staging & production runbook
├── miniapp/                   # Telegram Mini App (Vite + TypeScript)
├── ml/                        # Canonical preprocessing, PyTorch models, localizer, training, ONNX export
├── notebooks/                 # 25 pre-executed Jupyter notebooks (01–10 EDA, splits, Phase 2–4 & VLM)
├── pyproject.toml             # PEP 621 package metadata & extras
├── requirements.txt           # Flat dependency list for pip install -r requirements.txt
├── scripts/                   # setup_project.py bootstrap, dataset downloaders & evaluation scripts
└── tests/                     # 106 unit, API, bot, integration & security tests
```
