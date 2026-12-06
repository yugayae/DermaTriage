# DermaTriage (v1.0) — Production Deployment & Staging Runbook

## 1. Architecture & Environment Overview

**DermaTriage (v1.0)** operates under a decoupled, privacy-first microservice architecture:
- **`api` (`FastAPI` + `ONNX Runtime`)**: Ephemeral, CPU-optimized inference service running the unified 3-model ensemble (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`, ~`130 ms/img` CPU) with strictly zero raw photo retention.
- **`bot` (`aiogram 3`)**: Telegram bot handling trilingual dialogs (`RU / EN / KO`), Glasgow 7-point checklist (NICE NG12) in FSM, Top-3 `k-NN` display, and in-memory `Zero Anchoring` PDF generation.
- **`postgres` (`PostgreSQL 16`)**: Internal isolated database storing salted anonymous audit telemetry (`PredictionAuditLog`).
- **`nginx` (`Nginx 1.25` Reverse Proxy)**: TLS/SSL termination, rate limiting (`10 req/s`, burst `20`), strict `15 MB` upload cap, and security headers.

### Recommended VPS Specifications (No GPU Required)
| Component | Minimum Spec | Recommended Staging/Prod |
|---|---|---|
| **OS** | Ubuntu 22.04 LTS | Ubuntu 24.04 LTS |
| **vCPU** | 2 vCPU | 4 vCPU |
| **RAM** | 4 GB | 8 GB |
| **Storage** | 25 GB SSD | 50 GB NVMe |

---

## 2. Server Provisioning & Firewall (`UFW`)
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y curl git ufw fail2ban jq
# Install Docker Engine & Compose Plugin (official Docker apt repository)
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow ssh
sudo ufw allow http
sudo ufw allow https
# Never expose port 8000 (API) or 5432 (Postgres) publicly
sudo ufw enable
```

---

## 3. Directory Layout on VPS (`/opt/dermatriage`)
```text
/opt/dermatriage/
├── artifacts/
│   └── models/
│       └── smartphone_clinical/
│           ├── model.onnx          # Unified 3-model Multi-Task ONNX bundle
│           ├── knn_index.npz       # Verified Dev Pool k-NN embedding index
│           └── manifest.yaml       # Classes, temperatures, thresholds, SHA-256
├── backend/
├── bot/
├── deploy/
│   ├── Dockerfile.api
│   ├── Dockerfile.bot
│   ├── docker-compose.prod.yml
│   └── nginx.conf
├── .env                            # Secrets (excluded from git)
└── pyproject.toml
```

---

## 4. Environment Configuration & Launch
1. Copy `.env.example` to `.env` and populate `TELEGRAM_BOT_TOKEN`, `POSTGRES_PASSWORD`, `API_SECRET_KEY`, `TELEMETRY_SALT`, and optional `TELEGRAM_ALLOWED_USERS`.
2. Validate compose configuration and start services:
```bash
docker compose --env-file .env -f deploy/docker-compose.prod.yml config
docker compose --env-file .env -f deploy/docker-compose.prod.yml up -d --build
```
3. Verify health & model loading:
```bash
curl -s http://127.0.0.1:8000/health | jq
```

---

## 5. Privacy & Security Verification Checklist
- `/tmp` mounted as RAM-only `tmpfs` (`/tmp:size=2G,mode=1777`).
- Containers run as non-root user (UID `1000`).
- Zero user photos written to disk or PostgreSQL.
- `model.onnx` SHA-256 verified against `manifest.yaml` on startup.
