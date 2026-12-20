# DermaTriage (v1.0) — Technical Report

**Project:** `DermaTriage v1.0` — Hybrid smartphone clinical skin lesion analysis and risk-controlled 3-zone clinical triage (`Red / Yellow / Green`)  
**Status:** `Phase 1–4` fully completed (`0%` test-set leakage, `106 passed` in `pytest`)  
**Clinical Disclaimer:** Experimental research prototype. It is NOT a medical device, does NOT provide a clinical diagnosis, and does NOT replace an in-person consultation with a board-certified dermatologist or oncologist.

---

## 1. Executive Summary

`DermaTriage v1.0` addresses primary clinical routing (triage) of skin lesions from standard non-dermoscopic smartphone photographs while explicitly accounting for asymmetric clinical error costs (routing a malignant tumor into the Green zone — *False Reassurance* — is far more hazardous than a false alarm).

- **Unified Production Model (`artifacts/models/smartphone_clinical/model.onnx`, `296.7 MB`, `SHA-256` verified):** A heterogeneous 3-model Multi-Task ensemble — **`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`** — trained on **100% of `Dev Pool` (`6,924` images)**, producing two calibrated probability heads (`6 subtypes` + `3 triage zones`) with built-in `Temperature Scaling` (`T_sub = 0.8262`, `T_tri = 0.8583`) and a shared `1920D` embedding for `Top-3 k-NN` retrieval and `OOD` monitoring.
- **CPU Inference Latency (No GPU):** **`106.1–109.7 ms`** mean / **`125.6 ms`** p95 on full-resolution originals (`PyTorch ↔ ONNX parity = 1.07e-6`, well within the `≤ 250 ms` budget).
- **Blind `Internal Test` (`n = 367` originals, `231` unseen patients, `0` leakage):**
  - `Subtype Macro-F1 = 0.6947 [0.6217, 0.7607]`, `Balanced Acc = 0.7053`
  - **`Triage Macro-F1 = 0.8698 [0.8265, 0.9070]`**, **`Triage ROC-AUC = 0.9331 [0.8976, 0.9638]`**, `PR-AUC = 0.9197`
  - **`Malignant → Red Recall = 92.5% (161/174)`**, **`Melanoma → Red Recall = 80.0% (12/15)`**, **`Malignant Green FRR (G=0) = 1.15% (2/174)`** (`0.00%` without a completed checklist), **`Benign Non-Red Specificity = 74.7% (71/95)`**
  - Out-of-the-box calibration (zero retuning): `ECE_sub = 0.0382`, `ECE_tri = 0.0315`, `Brier (Mal) = 0.0962`.
- **External Stress Test `Stanford DDI` (`n = 656` originals, `0` leakage):**
  - Transparently documents external `Domain Shift`: `All 656 Triage ROC-AUC = 0.5672 [0.5113, 0.6223]` (`Mapped 6-class 341 = 0.6532`, `Unmapped OOD 315 = 0.3659`) and performance degradation on darker skin phototypes (`FST I–II = 0.582`, `FST III–IV = 0.627`, **`FST V–VI = 0.437`**) — consistent with *Daneshjou et al. (Science Advances 2022)*.
  - Crucially, the 3-zone safety architecture retained **`21/21 (100.0%)` melanomas** and **`170/171 (99.4%)` malignant tumors** (including `47/48` rare unfamiliar `OOD` malignancies) outside the Green zone (`Malignant Green FRR = 0.58%`).

---

## 2. Data, Cleaning & Anti-Leakage Governance (`Phase 1`, `notebooks/01`–`04`)

| Dataset | License | Images | Role in `v1.0` |
|---|---|---:|---|
| `PAD-UFES-20` | `CC BY 4.0` | 2,298 | `Dev Pool` + `Internal Test` + `k-NN` (`2,033`) |
| `ISIC Clinical Close-up` | `CC0 / CC BY` | 79 | `Dev Pool` + `Internal Test` + `k-NN` |
| `MED-NODE` | Research (UMCG) | 170 | `Dev Pool` + `Internal Test` |
| `ISIC MILK` | `CC BY-NC` | 4,744 | **`Dev Pool` only** (no `patient_id`) |
| `Stanford DDI` | `CC BY-NC 4.0` | 656 | **`External Test` only** (single blind pass) |

- **Splitting Strategy:** `StratifiedGroupKFold` strictly grouped by `patient_id` (`Dev Pool = 6,924`, `Internal Test = 367`, `External Test DDI = 656`).
- **Leakage Verification:** `0` overlaps across `patient_id`, `lesion_id`, `image_id`, `SHA-256`, and `knn_index.npz`; additional audits verified visual near-duplicates (`DINOv2`, `cos > 0.98`) and circular macro-lens vignetting (`0.29%` of the pool; zero dermoscopy contamination).

---

## 3. Model Evolution & Validated Experiments (`Phase 2–3.5e`)

| Stage | Experiment / Model (`5-Fold OOF`, `n = 6,924`) | `Sub Macro-F1` | `Triage Macro-F1` | `Triage AUC` | Key Finding |
|---|---|---:|---:|---:|---|
| `2.2` | `Baseline`: `EfficientNet-B0 (CE + basic)` | `0.5905` | `0.7528` | `0.8823` | Low `mel_Recall = 0.4021` due to `1:6.04` class imbalance |
| `2.3` | `Weighted CE + strong aug` (`exp04`) | `0.6000` | `0.7615` | `0.8878` | `+8.3 pp` on `mel_Recall`; `Focal` underperformed |
| `2.4` | `Optuna TPE` (15 trials × 5 backbones, `Full FT`) | `0.656–0.668` | `0.788–0.794` | `0.905–0.910` | `Full FT` beat `FE` 5/5; `Linear` ≈ `MLP` (`p=0.746`) |
| **`2.5`** | **Ensemble `ConvNeXt + Swin + DINOv2` (`Raw`, `s24c`)** | **`0.6898`** *(pid `0.7353`)* | **`0.8058`** *(pid `0.8387`)* | **`0.9216`** *(pid `0.9307`)* | **`+9.93 pp` over `Baseline`**, `+2.34 pp` vs best single model (`p<0.001`) |
| `3.5c` | `Mondrian 95% Conformal` & `CRC` (`08e`) | — | — | — | `Mel` coverage `91.2% → 95.3%`; `Mal FRR` reduced to **`0.47%–0.84%`** |
| `3.5e` | `Adaptive Auto-Crop v2` (`08g`, `v1 → v2` fix) | `0.6835` | `0.7972` | `0.9193` | Macro-detector fix recovered `+7.08 pp`, while `Raw` retained the lead |
| `3.5e` | `Mixed v2 → 2-View TTA` (`08g`) | `0.6894` (`p=0.958`) | `0.8035` | `0.9215` (`p=0.972`) | Statistical parity with `Raw`, `+1.9 pp` `Mel Red Rec`; candidate for `v1.1` |

---

## 4. Evaluated & Deliberately Rejected Approaches (With Evidence)

1. **`Fitzpatrick17k` (`595` images):** Excluded from production training due to the `SFS` (`atlasdermatologico.com.br`) watermark and `92.8%` malignant skew (`03`, `08d`: `+4.99 pp` max shortcut shift on clean nevi).
2. **`ISIC Clinical unmapped` (`1,220` images), `Google SCIN`, `DermNet`:** Excluded due to noisy labels, missing histology verification, or restrictive licensing.
3. **`PanDerm / MedSigLIP` and `VLM (MedGemma 2 E4B)` as the primary classifier core:** Rejected due to pretraining contamination risks on public benchmarks, lack of calibrated probabilities (`ECE`), and prohibitive CPU latency (`10–30+ s` on CPU vs `106 ms` for `model.onnx`).
4. **Nonlinear `MLP` heads under `Full FT` and over `1920D` embeddings (`06b`–`06c`):** Provide zero gain under `Full FT` (`p=0.746`) and overfit on `1920D` features (`-3.18 pp, p<0.001`).
5. **Unconditional `Auto-Crop v1` across all images (`08g`):** Cropped `99.88%` of frames (including macro close-ups), discarding healthy-skin context (`-7.68 pp, p<0.001`). After replacing the area threshold with `CIE L*a*b* ΔE` (`v2`, preserving `71%` of macro shots as `Raw`), the gap narrowed to `-0.59 pp (p=0.242)`. Consequently, `v1.0` retains the clean `Raw` ensemble with conditional `Auto-Crop` triggered only on distant wide-field frames.

---

## 5. Final Blind Evaluations (`Phase 4`: `notebooks/09a` & `09b`)

| Slice | `n` | `Sub Macro-F1` | `Triage Macro-F1` | `Triage ROC-AUC (95% CI)` | `Mel Red / Non-Green` | `Mal Green FRR (G=0)` | `Benign Non-Red Spec` |
|---|---:|---:|---:|---|---|---|---|
| **`Internal Test (BLIND)`** | **367** | **`0.6947`** | **`0.8698`** | **`0.9331 [0.898, 0.964]`** | **`80.0% / 86.7%`** *(100% without checklist)* | **`1.15% (2/174)`** | **`74.7% (71/95)`** |
| `Stanford DDI — Mapped 6-Class` | 341 | `0.2647` | — | `0.6532 [0.587, 0.715]` | — | — | — |
| **`Stanford DDI — All (BLIND)`** | **656** | — | `0.4834` | **`0.5672 [0.511, 0.622]`** | **`66.7% / 100.0% (21/21)`** | **`0.58% (1/171)`** | **`46.4% (223/481)`** |
| `↳ DDI FST I–II (Light)` | 208 | `0.2757` | — | `0.5816 [0.487, 0.681]` | — | `0.0%` | `47.5%` |
| `↳ DDI FST III–IV (Medium)` | 241 | `0.2939` | — | `0.6268 [0.548, 0.707]` | — | `0.0%` | `40.2%` |
| `↳ DDI FST V–VI (Dark)` | 207 | `0.1566` | — | `0.4368 [0.327, 0.554]` | — | `2.1% (1/48)` | `51.6%` |

- **Image Degradation Stress Test (`Internal Test`, `n = 100 × 4`):** `ImageValidator` filters out **`100%`** of `Motion Blur`, **`94%`** of severe underexposure, and **`88%`** of low-contrast images before classifier degradation occurs.

### 5.1. Fair 4-Way Zero-Shot Benchmark vs VLM / LLM (`OpenAI GPT-5`, `MedGemma 2 E4B`, `GPT-4.1-mini` — `notebooks/10`)
To empirically test the hypothesis *"why train a specialized ONNX ensemble when open medical VLMs and frontier cloud LLMs exist?"*, we ran a fair read-only benchmark comparing 3 general-purpose models with an identical `describe-first` prompt against the frozen `DermaTriage ONNX` artifact across all **1,023 test images**:

| Dataset | Model | `Sub Macro-F1` | `Triage ROC-AUC` | `Mal Green FRR` | `Mel Green FRR` | Latency / Cost (1k) |
|---|---|---:|---:|---:|---:|---:|
| **`Internal Test` (`n=367`)** | **`DermaTriage ONNX` (CPU)** | **`0.6947`** | **`0.9331`** | **`1.15%` (2/174)** | **`13.3%`** *(0% no checklist)* | **`109.7 ms` / \$0** |
| **`Internal Test` (`n=367`)** | **`OpenAI GPT-5` (`low`, Cloud)** | `0.4948` | `0.8588` | `3.45%` (6/174) | `26.7%` (4/15) | `6,755 ms` (`62×`) / \$4.55 |
| **`Internal Test` (`n=367`)** | `MedGemma 2 E4B` (Local GPU) | `0.3433` | `0.7520` | `9.77%` (17/174) | `0.0%` (0/15) | `2,096 ms` (`19×`) / \$0 |
| **`Internal Test` (`n=367`)** | `OpenAI GPT-4.1-mini` (Cloud) | `0.3056` | `0.6916` | `1.72%` (3/174) | `0.0%` (0/15) | `2,477 ms` (`23×`) / \$0.34 |
| **`Stanford DDI` (`n=656`)** | **`DermaTriage ONNX` (CPU)** | — | `0.5672` *(Map `0.653`, FST V–VI `0.437`)* | **`0.58%` (1/171)** | **`0.0%` (0/21)** | **`109.7 ms` / \$0** |
| **`Stanford DDI` (`n=656`)** | **`OpenAI GPT-5` (`low`, Cloud)** | — | **`0.6468`** *(Map `0.750`, FST V–VI `0.510`)* | `31.0%` (53/171) | `66.7%` (14/21) | `6,901 ms` / \$4.55 |
| **`Stanford DDI` (`n=656`)** | **`MedGemma 2 E4B` (Local GPU)** | — | `0.6464` *(OOD `0.621`, **FST V–VI `0.613`**)* | `55.0%` (94/171) | `76.2%` (16/21) | `2,100 ms` / \$0 |
| **`Stanford DDI` (`n=656`)** | `OpenAI GPT-4.1-mini` (Cloud) | — | `0.6059` *(Map `0.639`, FST V–VI `0.578`)* | `28.1%` (48/171) | `42.9%` (9/21) | `2,596 ms` / \$0.34 |

- **Spatial Localization (`ConvNeXt Grad-CAM` + `TwoStagePatchLocalizer` vs `MedGemma 2 BBox`):** The VLM localized the lesion on `4/7` clinical cases (`IoU = 0.519` on `ISIC_6346322`) and defaulted to a full-frame bounding box `[0,0,100,100]` on `3/7`.
- **Key Takeaway:** In-domain, `DermaTriage ONNX` outperforms **even frontier `OpenAI GPT-5`** (`+20.0 pp` `Sub F1`, `+7.4 pp` `AUC`, `3×` lower `FRR`, `62×` faster on CPU, zero API cost, fully offline/private). On external `Stanford DDI`, even `GPT-5` degrades on dark skin `FST V–VI` to `AUC = 0.510` (`Mal FRR = 60.4%`) and routes **`66.7%` (`14/21`) of melanomas into `Green`**, whereas local zero-cost `MedGemma 2 E4B` surpasses `GPT-5` on `OOD` and `FST V–VI`. These findings validate the hybrid `v2.0` design: a calibrated ONNX triage core augmented by local `MedGemma 2 E4B` as a privacy-preserving OOD/dialogue layer.

---

## 6. Production Packaging, Limitations & Roadmap (`v2.0`)

- **Production Architecture:** `Telegram Bot (aiogram 3, trilingual EN / RU / KO UI)` → `FastAPI` (`ImageValidator`, `CB-2` `Glasgow ≥ 3` priority escalation, `CB-3` Green-zone block unless all 7 checklist items are answered) → `ONNX Runtime CPU (109.7 ms)` → `PostgreSQL` (`HMAC-SHA256` anonymized telemetry, zero photo retention) → `Zero Anchoring` clinician PDF memo.
- **Key `v1.0` Limitations:**
  1. Reduced discrimination on dark skin phototypes `FST V–VI` (`DDI AUC = 0.437`) and rare `OOD` dermatoses (`315/656` of `DDI`).
  2. Non-commercial `ISIC MILK (CC BY-NC)` license in `v1.0` training (requires retraining on a strictly `CC-BY` pool prior to commercial deployment).
  3. Subjectivity of patient self-reported Glasgow checklist answers; prospective clinical validation with dermatologists is required before clinical use.
- **Roadmap (`v2.0`):** Expand training data with permissively licensed `FST V–VI` cohorts; embed the `1920D OOD + Mondrian Conformal` gate directly into the production ONNX bundle; add longitudinal lesion tracking (`Temporal Tracking`); and integrate an optional local medical VLM (`MedGemma 2 E4B`) conversational layer for Glasgow checklist collection on top of the calibrated ONNX triage core.
