# Architecture Specification: DermaTriage (v1.0)

## 1. System Overview
**DermaTriage (v1.0)** is an open-source, reproducible research prototype for macroscopic (smartphone/clinical) skin lesion image analysis and clinical routing (triage). It decouples the client layer (Telegram Bot & PDF generator), the backend API (FastAPI + PostgreSQL), and a single unified CPU-optimized ONNX Multi-Task model paired with a deterministic Glasgow 7-point checklist engine (NICE NG12).

```mermaid
flowchart TD
    subgraph Client ["Client Layer"]
        TG["Telegram Bot (aiogram 3 - EN / RU / KO)"]
        MA["Telegram Mini App (Vite / TS - planned)"]
        PDF["Doctor Clinical Memo PDF (Zero Anchoring)"]
    end

    subgraph Service ["Backend Service (FastAPI)"]
        API["FastAPI App (/v1/predictions)"]
        VAL["ImageValidator (Magic Bytes, <=15MB, MAX_IMAGE_PIXELS, Blur)"]
        REG["Model Registry"]
        DB[("PostgreSQL 16 (Salted Audit Telemetry)")]
    end

    subgraph ML ["Core ML & Decoupled Triage Engine (DermaTriage v1.0)"]
        PRE["Canonical Preprocessor (Resize + Normalize)"]
        ONNX["Unified Multi-Task ONNX Model (CPU)"]
        C1["Classifier 1: 6 subtypes (bcc, scc, ack, sek, mel, nev)"]
        C2["Classifier 2: 3 triage zones (malignant, precancer, benign)"]
        EMB["L2-Normalized Embedding"]
        KNN["k-NN Retrieval (Top-3 verified Dev Pool cases)"]
        GLAS["Glasgow 7-Point Checklist (NICE NG12)"]
        TRIAGE["Decoupled Triage Matrix (Red / Yellow / Green)"]
    end

    TG -->|Async HTTP Multipart| API
    TG --> PDF
    API --> VAL
    VAL --> PRE
    PRE --> REG
    REG --> ONNX
    ONNX --> C1 & C2 & EMB
    EMB --> KNN
    C2 & GLAS --> TRIAGE
    C1 & KNN & TRIAGE --> API
    API --> DB
    API --> TG
```

---

## 2. Component Specifications

### 2.1 Telegram Bot (`bot/`)
- **Technology**: Python 3.11+, `aiogram 3.x`.
- **Localization**: Trilingual UI (`EN / RU / KO` — English, Russian, Korean) across dialogs, keyboards, and nosology labels.
- **Interactive Anamnesis & PDF**:
  - Collects the **Glasgow 7-Point Checklist (NICE NG12)** via aiogram FSM.
  - Generates an in-memory **Doctor Clinical Memo PDF** (`bot/services/pdf_report.py`) following the **Zero Anchoring** principle (lesion photo, checklist answers, suggested questions for the doctor, regulatory disclaimer — no raw AI probabilities).
- **Privacy**: Zero raw image retention on disk; optional private allowlist (`TELEGRAM_ALLOWED_USERS`).

### 2.2 Backend Service (`backend/`)
- **Technology**: Python 3.11+, `FastAPI`, `Pydantic v2`, `SQLAlchemy 2`, `Alembic`.
- **Endpoints**:
  - `GET /health`: Readiness and liveness probes.
  - `GET /v1/profiles`: Active model profiles, class lists, and metadata.
  - `POST /v1/predictions`: Multipart endpoint accepting image bytes, profile, and optional Glasgow anamnesis.
- **Security & Quality Gating (`ImageValidator`)**:
  - Magic byte header verification (`JPEG`, `PNG`, `WebP`) against extension spoofing.
  - Payload size cap (`<= 15 MB`) and Pillow decompression bomb limit (`Image.MAX_IMAGE_PIXELS = 25_000_000`).
  - Minimum resolution check (`>= 128×128`) and Laplacian blur variance gate (`inconclusive_quality` on failure).
- **Audit Storage**: PostgreSQL 16 stores only salted client hashes (`HMAC-SHA256`), request UUID, timestamp, model version, triage zone, and latency. **No user photos are saved to disk or DB.**

### 2.3 ML Core & Decoupled Triage Engine (`ml/`)
- **Unified 3-Model Multi-Task Ensemble (`ONNX Runtime`, CPU, `~106.9 ms/img` FP32)**:
  - **Heterogeneous Ensemble (`Soft Voting`)**: `ConvNeXt-Tiny` (Modern CNN, `768D`) + `Swin-Tiny` (Hierarchical ViT, `768D`) + `DINOv2-Small` (Self-Supervised ViT, `384D`) — unified ImageNet normalization (`224×224`), `0%` pretraining data contamination.
  - **Classifier 1 (6 subtypes):** `bcc`, `scc`, `ack`, `sek`, `mel`, `nev` (Linear head over backbone features, calibrated with $T_{\text{sub}} = 0.8262$, blind `Internal Test ECE = 0.0382`).
  - **Classifier 2 (3 triage zones):** `malignant` (`mel`, `bcc`, `scc`), `precancer` (`ack`), `benign` (`nev`, `sek`) (calibrated with $T_{\text{tri}} = 0.8583$, blind `Internal Test ECE = 0.0315`).
  - **Embedding output (`embedding`):** L2-normalized concatenated vector (`1920D`) shared with `k-NN` retrieval (no destructive morphological hair removal).
- **Clinical Operating Thresholds (fitted strictly on `5-Fold OOF`):**
  - `tau_malignant = 0.35`, `tau_mel = 0.20` (Red zone `urgent_referral`), `tau_precancer = 0.25`, `tau_benign = 0.75`, `triage_entropy_limit = 0.75` (Green zone `self_monitoring`).
- **k-NN Retrieval (3 Similar Verified Cases)**:
  - Cosine similarity search over a reference index built **strictly from verified `Dev Pool` images** (`PAD-UFES-20` + `ISIC Clinical`, `CC-0`/`CC BY 4.0`; zero images from `Internal Test` or `External Test DDI`).
  - Always displays confirmed category, verification method, and explicit disclaimer that visual similarity is not a diagnosis; never lowers clinical alertness.
- **Decoupled Clinical Triage (`Classifier 2 + Glasgow NICE NG12`)**:
  - Glasgow answers are **never** mixed into neural network weights (preventing synthetic-data leakage).
  - Combined via a deterministic unilateral escalation matrix (detailed in [PROJECT_PROPOSAL.md](../docs/PROJECT_PROPOSAL.md)):
    - **Red zone (`urgent_referral`)**: `Malignant` above threshold OR `Glasgow >= 3`.
    - **Yellow zone (`routine_consultation` / `inconclusive_quality`)**: `Precancer`, high uncertainty, `Glasgow 1–2` / skipped questionnaire, or failed quality gate.
    - **Green zone (`self_monitoring`)**: Confident `Benign` AND `Glasgow == 0` (all 7 questions answered) AND low uncertainty.

---

## 3. Model Artifact Bundle
Each exported production model is stored as a self-contained versioned package:
```text
artifacts/models/{profile}/
├── model.onnx               # Unified Multi-Task ONNX model (probs_subtype, probs_triage, embedding)
├── knn_index.npz            # Verified Dev Pool embedding index for Top-3 k-NN retrieval
└── manifest.yaml            # Class order, preprocessing params, temperature, thresholds & SHA-256
```
