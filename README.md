# DermaTriage (v1.0)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch & ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20CPU%20(109.7ms)-005CED)](ml/inference/predictor.py)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20PostgreSQL-009688?logo=fastapi&logoColor=white)](backend/app/main.py)
[![Telegram Bot](https://img.shields.io/badge/Bot-aiogram%203%20(EN%2FRU%2FKO)-26A5E4?logo=telegram&logoColor=white)](bot/main.py)
[![Tests](https://img.shields.io/badge/Tests-106%20passing-2EA44F)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](pyproject.toml)

**DermaTriage** is an end-to-end, reproducible research platform for **smartphone skin lesion analysis and risk-controlled 3-zone clinical routing (triage)**. It combines a calibrated 3-backbone heterogeneous Multi-Task vision ensemble (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`), a decoupled **Glasgow 7-Point Checklist (NICE NG12)** rule engine, training-free anomaly patch localization (`12D CIE L*a*b* + Sobel` with `k-Center Coreset`), Top-3 verified `k-NN` case retrieval, a `FastAPI` + `ONNX Runtime` inference backend, and a trilingual (`EN / RU / KO`) `aiogram 3` Telegram bot with **Zero-Anchoring** Doctor Clinical Memo PDF generation.

> [!IMPORTANT]
> **Clinical & Regulatory Disclaimer:** DermaTriage is strictly an experimental research and educational prototype. It is **not** a certified medical device, does **not** provide clinical diagnoses, and does **not** replace an in-person consultation with a certified dermatologist or oncologist.

---

## Key Engineering & ML Highlights

- **Calibrated Heterogeneous Multi-Task Ensemble (`model.onnx`, CPU `109.7 ms` mean / `125.6 ms` p95):**
  - Fuses three complementary vision backbones (`ConvNeXt-Tiny` + `Swin-Tiny` + `DINOv2-Small`) into a single ONNX artifact (`PyTorch ↔ ONNX max abs diff = 1.07e-6`, zero GPU required in production).
  - **Classifier 1 (6 Subtypes):** `bcc`, `scc`, `ack`, `sek`, `mel`, `nev` (temperature-scaled $T_{\text{sub}} = 0.8262$).
  - **Classifier 2 (3 Clinical Triage Zones):** `malignant`, `precancer`, `benign` (temperature-scaled $T_{\text{tri}} = 0.8583$).
  - **Shared `1920D` L2-Normalized Embedding:** powers cosine Top-3 `k-NN` retrieval strictly from verified `Dev Pool` cases (`PAD-UFES-20` + `ISIC Clinical`, zero test leakage) and OOD monitoring.
- **Strict Zero-Leakage Data Governance:**
  - `StratifiedGroupKFold` strictly grouped by `patient_id` (`6,924` Dev Pool / `367` blind Internal Test from `231` unseen patients / `656` blind External Stress-Test on Stanford DDI).
  - `0` overlaps across `patient_id`, `lesion_id`, `image_id`, `SHA-256`, and `knn_index.npz`; documented watermark shortcut rejection of `Fitzpatrick17k` (`SFS` artifact).
- **Decoupled Unilateral Escalation Matrix (`Vision + Glasgow NICE NG12`):**
  - Clinical questionnaire answers are never leaked into neural network weights; they operate as a deterministic safety layer that can only **escalate** vigilance (never downgrade a high-risk image):
    - **Red Zone (`urgent_referral`):** `P(malignant) >= 0.35` OR `P(mel) >= 0.20` OR `Glasgow >= 3`.
    - **Yellow Zone (`routine_consultation` / `inconclusive_quality`):** `P(precancer) >= 0.25`, high entropy/uncertainty, `Glasgow 1–2` or skipped form, or failed quality gate.
    - **Green Zone (`self_monitoring`):** Confident `Benign` (`P(benign) >= 0.75`, low entropy) AND `Glasgow == 0` (all 7 questions answered).
- **Production-Grade Privacy & Security:**
  - `ImageValidator` enforces magic-byte verification, `15 MB` payload cap, `25 MP` Pillow decompression-bomb guard, and blur/exposure gating (`100%` motion-blur rejection).
  - **Zero raw user photo storage:** images are processed ephemerally in memory; PostgreSQL logs only `HMAC-SHA256`-salted client hashes and telemetry.
  - **Zero-Anchoring PDF Memo:** generates an in-memory clinical summary PDF for the patient's dermatologist without displaying raw AI probabilities that could bias clinical judgment.

---

## Final Blind Evaluation Results (`Phase 4`)

Full methodology, confidence intervals, and honest failure analysis are documented in [docs/TECH_REPORT.md](docs/TECH_REPORT.md), [09a_phase4_internal_test_blind_evaluation.ipynb](notebooks/09a_phase4_internal_test_blind_evaluation.ipynb), [09b_phase4_external_test_stanford_ddi.ipynb](notebooks/09b_phase4_external_test_stanford_ddi.ipynb), and [10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb).

| Blind Benchmark (Full Originals) | `n` | `Subtype Macro-F1` | `Triage Macro-F1` | `Triage ROC-AUC (95% CI)` | `Melanoma Non-Green` | `Malignant Green FRR (G=0)` |
|---|---:|---:|---:|---|---|---|
| **`Internal Test` (231 unseen patients)** | **367** | **`0.6947`** | **`0.8698`** | **`0.9331 [0.898, 0.964]`** | **`86.7%`** *(100% w/o form)* | **`1.15% (2/174)`** |
| **`Stanford DDI` (External Stress-Test)** | **656** | `0.2647` *(341 mapped)* | `0.4834` | **`0.5672 [0.511, 0.622]`** *(Mapped: `0.6532`)* | **`100.0% (21/21)`** | **`0.58% (1/171)`** |

- **Calibration without test-set tuning (`Internal Test`):** `ECE_sub = 0.0382`, `ECE_tri = 0.0315`, `Brier (Malignant) = 0.0962`.
- **Honest External Domain-Shift Audit (`Stanford DDI`):** Stratification by Fitzpatrick Skin Type confirms documented dark-skin disparity (`FST I–II AUC = 0.582`, `FST III–IV = 0.627`, `FST V–VI = 0.437`), aligned with *Daneshjou et al. (Science Advances, 2022)*, while the 3-zone safety envelope keeps **`21/21 (100%)` of melanomas** and **`170/171 (99.4%)` of malignancies** (including `47/48` unmapped rare OOD cancers) out of the Green zone.

### 4-Way Zero-Shot VLM / LLM Benchmark (`n = 1,023` Blind Images)

Evaluated read-only with an identical `describe-first` prompt in [notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb):

| Dataset | Model | `Sub Macro-F1` | `Triage ROC-AUC` | `Mal Green FRR` | `Mel Green FRR` | Latency / Cost (1k) |
|---|---|---:|---:|---:|---:|---:|
| **`Internal Test` (`n=367`)** | **`DermaTriage ONNX` (CPU)** | **`0.6947`** | **`0.9331`** | **`1.15%` (2/174)** | **`13.3%`** *(0% w/o form)* | **`109.7 ms` / \$0** |
| **`Internal Test` (`n=367`)** | `OpenAI GPT-5` (`low`, Cloud) | `0.4948` | `0.8588` | `3.45%` (6/174) | `26.7%` (4/15) | `6,755 ms` (`62×`) / \$4.55 |
| **`Internal Test` (`n=367`)** | `MedGemma 2 E4B` (Local GPU) | `0.3433` | `0.7520` | `9.77%` (17/174) | `0.0%` (0/15) | `2,096 ms` (`19×`) / \$0 |
| **`Internal Test` (`n=367`)** | `OpenAI GPT-4.1-mini` (Cloud) | `0.3056` | `0.6916` | `1.72%` (3/174) | `0.0%` (0/15) | `2,477 ms` (`23×`) / \$0.34 |
| **`Stanford DDI` (`n=656`)** | **`DermaTriage ONNX` (CPU)** | — | `0.5672` *(Map `0.653`)* | **`0.58%` (1/171)** | **`0.0%` (0/21)** | **`109.7 ms` / \$0** |
| **`Stanford DDI` (`n=656`)** | `OpenAI GPT-5` (`low`, Cloud) | — | **`0.6468`** *(Map `0.750`)* | `31.0%` (53/171) | `66.7%` (14/21) | `6,901 ms` / \$4.55 |
| **`Stanford DDI` (`n=656`)** | `MedGemma 2 E4B` (Local GPU) | — | `0.6464` *(FST V–VI `0.613`)* | `55.0%` (94/171) | `76.2%` (16/21) | `2,100 ms` / \$0 |
| **`Stanford DDI` (`n=656`)** | `OpenAI GPT-4.1-mini` (Cloud) | — | `0.6059` *(Map `0.639`)* | `28.1%` (48/171) | `42.9%` (9/21) | `2,596 ms` / \$0.34 |

---

## System Architecture

![DermaTriage v1.0 End-to-End Pipeline](artifacts/visualizations/dermatriage_pipeline_full.png)

1. **Client Tier (`bot/`, `miniapp/`):**
   - **Telegram Bot (`aiogram 3`):** Trilingual UI (**English / Russian / Korean**), interactive 7-point Glasgow checklist (NICE NG12), visual assessment cards, and in-memory **Doctor Clinical Memo PDF** generator (`Zero Anchoring`).
   - **Telegram Mini App (`miniapp/`):** Planned rich web frontend (`Vite + TypeScript`).
2. **Service Tier (`backend/`):**
   - **FastAPI Service:** Untrusted upload validation (`ImageValidator`), quality gating, ONNX Runtime CPU inference, decoupled triage matrix, and `SQLAlchemy 2` / `PostgreSQL 16` (`SQLite` for local dev) anonymized audit logging.
3. **ML Core (`ml/`):**
   - Single canonical preprocessing pipeline shared across training, evaluation, and serving (`224×224`, ImageNet normalization, no destructive hair-removal heuristics).
   - Training-free two-stage patch localizer (`ml/anomaly/patch_localizer.py`) for distant wide-shot smartphone frames, multi-lesion personal skin mapping ("ugly duckling"), and adaptive capture feedback.

---

## Quickstart (One-Command Reproducible Bootstrap)

All **25 Jupyter notebooks** in `notebooks/` ship **pre-executed with outputs and charts**, so they can be inspected directly on GitHub without running any code.

To restore frozen weights (`model.onnx`, `knn_index.npz`, `fold_0_best.pt`, OOF embeddings) from GitHub Release `v1.0.0`, download the 4 open datasets (`PAD-UFES-20`, `ISIC Clinical`, `ISIC MILK`, `MED-NODE` — `7,291` images), rebuild `data/cache_320/`, and verify FastAPI + ONNX + all `106` tests on a fresh machine:

```bash
# Option A: full automated bootstrap (creates .env, installs deps, pulls weights & datasets, runs 106 tests)
python scripts/setup_project.py

# Option B: install dependencies manually first
pip install -r requirements.txt
python scripts/setup_project.py --skip-install
```

Useful flags:
- `python scripts/setup_project.py --check-only` — inspect local readiness without downloading.
- `python scripts/setup_project.py --weights-url "<URL>"` — pull `dermatriage-v1.0-weights.zip` from a custom HTTPS or Google Drive URL.
- `python scripts/setup_project.py --weights-zip path/to/dermatriage-v1.0-weights.zip` — install weights offline.
- `python scripts/setup_project.py --ddi-sas "sv=..."` — optionally download Stanford DDI (requires a personal Stanford AIMI SAS token).

### Local Launch & Test Suite
```bash
# Check Python / CUDA / disk environment & run full test suite (106 tests)
python scripts/check_environment.py
pytest -v

# Start FastAPI backend locally
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Start Telegram bot locally (after setting TELEGRAM_BOT_TOKEN in .env)
python -m bot.main
```

*(On Windows, `start_dermatriage.bat` starts both FastAPI and the Telegram bot in one step.)*

### Production Docker Deployment
```bash
docker compose --env-file .env -f deploy/docker-compose.prod.yml up -d --build
```

---

## Reproducible Notebooks (`notebooks/`)

| Phase | Notebooks | Highlights |
|---|---|---|
| **Phase 1: Data & Governance** | [`01`](notebooks/01_eda_datasets.ipynb) · [`02`](notebooks/02_eda_candidate_datasets.ipynb) · [`03`](notebooks/03_eda_full_v2_pool.ipynb) · [`04`](notebooks/04_data_cleaning_and_splits.ipynb) | Multi-source EDA, `Fitzpatrick17k` `SFS` watermark detection, zero-leakage `patient_id` splits |
| **Phase 2: Modeling & Ablations** | [`05a`](notebooks/05a_baseline_effnet_b0.ipynb) · [`05b`](notebooks/05b_cache320_vs_raw_verification.ipynb) · [`05c`](notebooks/05c_loss_and_augmentation_ablation.ipynb) · [`06a`](notebooks/06a_backbone_regimes_linear_head.ipynb) · [`06b`](notebooks/06b_mlp_head_experiments.ipynb) · [`06c`](notebooks/06c_linear_vs_mlp_head_comparison.ipynb) · [`06d`](notebooks/06d_optuna_and_5fold_single_models.ipynb) · [`06e`](notebooks/06e_ensemble_fusion_and_cpu_latency.ipynb) | Baseline (`0.5905`) → Optuna TPE → 5-Fold heterogeneous ensemble (`+9.93 pp`, `p < 0.001`) |
| **Phase 2.6: Calibration & Audits** | [`07a`](notebooks/07a_temperature_scaling_and_thresholds.ipynb) · [`07b`](notebooks/07b_statistical_and_domain_audit.ipynb) · [`07c`](notebooks/07c_embedding_space_and_clustering_audit.ipynb) | Temperature Scaling, operating thresholds, bootstrap CIs, UMAP/t-SNE embedding audit |
| **Phase 3 & 3.5: Deployment & Hardening** | [`08a`](notebooks/08a_onnx_export_knn_and_triage_demo.ipynb) · [`08b`](notebooks/08b_visual_gallery_and_error_cases.ipynb) · [`08c`](notebooks/08c_patch_localization_and_anomaly_autocrop.ipynb) · [`08d`](notebooks/08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb) · [`08e`](notebooks/08e_risk_control_dca_and_crop_baselines.ipynb) · [`08f`](notebooks/08f_multi_lesion_personal_skin_map_and_capture.ipynb) · [`08g`](notebooks/08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb) | ONNX parity, Grad-CAM error gallery, PatchLocalizer (`L*a*b* + Sobel`), Mondrian Conformal & DCA, Auto-Crop v1→v2 ablation |
| **Phase 4: Blind Tests & VLM Benchmark** | [`09a`](notebooks/09a_phase4_internal_test_blind_evaluation.ipynb) · [`09b`](notebooks/09b_phase4_external_test_stanford_ddi.ipynb) · [`10`](notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb) | Blind Internal Test (`n=367`), External Stanford DDI (`n=656`), 4-way VLM benchmark (`n=1,023`) |

---

## Repository Structure & Documentation

```text
DermaTriage/
├── artifacts/                 # Saved experiment configs, manifest.yaml, predictions & figures
├── backend/app/               # FastAPI inference service, ImageValidator & SQLAlchemy telemetry
├── bot/                       # aiogram 3 Telegram bot, locales (en/ru/ko), visual cards & PDF memo
├── configs/                   # Profile YAML configurations & release_manifest.json
├── data/                      # Zero-leakage splits (data/splits/v2/) & metadata manifests
├── deploy/                    # Dockerfile.api, Dockerfile.bot, docker-compose.prod.yml, Nginx
├── docs/                      # Complete technical documentation
│   ├── TECH_REPORT.md         # Final Technical Report (Phase 1–4 summary & limitations)
│   ├── ARCHITECTURE.md        # System, ML & serving architecture specification
│   ├── EXPERIMENTS_LOG.md     # Full experimental log (Phase 1–4 ablations & metrics)
│   ├── DATA_GOVERNANCE.md     # Dataset provenance, licensing tiers & split registry
│   ├── SECURITY.md            # STRIDE threat model, privacy & medical safety controls
│   ├── DECISIONS.md           # Architectural Decision Records (ADRs)
│   ├── PROJECT_PROPOSAL.md    # Original Project Proposal (+ PROJECT_PROPOSAL.pdf)
│   ├── PLAN.md                # Phased development & evidence protocol
│   ├── STATUS.md              # Phase tracking & acceptance gates
│   └── DEPLOYMENT.md          # Staging & production runbook
├── miniapp/                   # Telegram Mini App (Vite + TypeScript)
├── ml/                        # Canonical preprocessing, PyTorch models, localizer, training, ONNX export
├── notebooks/                 # 25 pre-executed Jupyter notebooks (01–10)
├── pyproject.toml             # PEP 621 package metadata & extras
├── requirements.txt           # Flat dependency list for pip install -r requirements.txt
├── scripts/                   # setup_project.py bootstrap, dataset downloaders & evaluation scripts
└── tests/                     # 106 unit, API, bot, integration & security tests
```

> **Note on Branches:** `master` hosts the full English portfolio edition. The archived Russian capstone defense snapshot is preserved on branch [`ru-defense`](../../tree/ru-defense).
