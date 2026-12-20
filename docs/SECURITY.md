# DermaTriage (v1.0) — Security, Privacy & Safety Architecture

## 1. Executive Summary
**DermaTriage (v1.0)** is an open-source, reproducible research prototype for skin lesion image analysis and clinical routing. Because it processes untrusted user image uploads and health-adjacent telemetry, it implements **Defense-in-Depth** input validation, **Zero Raw Photo Retention**, and a **Fail-Closed Decoupled Triage Engine**.

---

## 2. Threat Model (STRIDE Matrix)

| Threat Category | Potential Risk | Defense Mechanism | Verification |
|---|---|---|---|
| **Spoofing** | Executables (PE, ELF) or polyglot scripts disguised as `.jpg`/`.png` | Magic byte verification (`detect_image_format_from_bytes`) + Pillow `verify()` | `tests/security/test_adversarial_inputs.py` |
| **Tampering** | Modified model weights or manifests in deployment | SHA-256 integrity hash verified against `manifest.yaml` at startup | `tests/unit/test_predictor.py` |
| **Repudiation** | Unverifiable inference requests | Ephemeral UUID `request_id` logged with UTC timestamp and salted client hash | `tests/api/test_predict.py` |
| **Information Disclosure** | Leakage of user photos, bot tokens, or DB secrets | **Zero raw photo retention** (in-memory `io.BytesIO` only); salted `HMAC-SHA256` client hashing; sanitized API errors | `tests/security/test_adversarial_inputs.py` |
| **Denial of Service** | Decompression bombs (e.g., 50k×50k PNG) causing OOM | `Image.MAX_IMAGE_PIXELS = 25_000_000`, `MAX_IMAGE_DIMENSION = 6000`, `MAX_UPLOAD_SIZE_BYTES = 15 MB` | `test_decompression_bomb_rejection`, `test_oversized_payload_rejection` |
| **Elevation of Privilege** | Container escape or root execution | Non-root container user (UID 1000) and ephemeral `/tmp` (`tmpfs`) | `deploy/Dockerfile.api`, `deploy/Dockerfile.bot` |

---

## 3. Privacy & Data Protection

### 3.1 Zero Raw Photo Retention
- **Policy**: DermaTriage **never** saves raw user photos to persistent disk or databases.
- **In-Memory Lifecycle**: Telegram Bot downloads image bytes into RAM (`io.BytesIO`) → streams via HTTP multipart to FastAPI `/v1/predictions` → `ImageValidator` & `OnnxPredictor` process in RAM → buffer is freed upon response.
- PostgreSQL records only non-PII metadata: `request_id`, `created_at`, `client_hash`, `profile`, `status`, `predicted_class`, `confidence`, `melanoma_risk_score`, `referral_recommended`, and `latency_ms`.

### 3.2 Client Identity Anonymization
- User IDs and IP addresses are never logged in plaintext; they are hashed with a private secret salt (`TELEMETRY_SALT`) via `HMAC-SHA256`:
  $$\text{client\_hash} = \text{HMAC-SHA256}(\text{key}=\text{salt}, \text{msg}=\text{identifier})[:32]$$

### 3.3 Zero Cognitive Anchoring in PDF Memos
- Generated PDF memos (`bot/services/pdf_report.py`) intentionally omit raw AI softmax probabilities so they do not bias an in-person dermatologist's clinical judgment.

---

## 4. Medical Safety & Abstention Engine

### 4.1 Non-Diagnostic Framing
- All outputs are labelled **"Model score"** (and localized equivalents across the trilingual EN / RU / KO UI), never **"Diagnosis"**.
- Every response includes a mandatory static disclaimer stating that DermaTriage is an experimental research tool and does not replace an in-person consultation with a dermatologist or oncologist (e.g., *"We strongly recommend an in-person dermatology consultation"* when elevated risk is flagged).

### 4.2 Multi-Gate Abstention & Escalation Pipeline
```mermaid
graph TD
    Upload["Untrusted Upload"] --> Gate1{"1. Security & Format Gate"}
    Gate1 -- "Bad magic bytes, >15MB, or >25MP" --> Reject1["Rejected (400 / quality error)"]
    Gate1 -- Pass --> Gate2{"2. Quality Gate (Dim < 128px, Blur, Exposure)"}
    Gate2 -- "Failed quality" --> Reject2["Yellow: inconclusive_quality (Retake photo)"]
    Gate2 -- Pass --> Inference["3. Unified ONNX Pass + Temperature Scaling"]
    Inference --> Triage{"4. Decoupled Triage Matrix (Classifier 2 + Glasgow NICE NG12)"}
    Triage -- "Malignant >= threshold OR Glasgow >= 3" --> Urgent["Red: urgent_referral"]
    Triage -- "Precancer OR High Uncertainty OR Glasgow 1-2 / Skipped" --> Routine["Yellow: routine_consultation"]
    Triage -- "Confident Benign AND Glasgow == 0 (all 7 answered)" --> Monitor["Green: self_monitoring"]
```

---

## 5. Secrets & Container Hygiene
- All secrets (`TELEGRAM_BOT_TOKEN`, `API_SECRET_KEY`, `TELEMETRY_SALT`, `POSTGRES_PASSWORD`) live exclusively in `.env` (git-ignored).
- `deploy/docker-compose.prod.yml` mounts `/tmp` as RAM-only `tmpfs` (`/tmp:size=2G,mode=1777`).
- Fail-closed `TELEGRAM_ALLOWED_USERS` allowlist restricts access during closed testing.
