# Data Governance, Provenance & Licensing Register — DermaTriage (v1.0)

## 1. Governance Principles
- **Immutable Raw Data**: Raw datasets in `data/raw/` and source metadata in `data/metadata/` are never modified and are excluded from version control.
- **Zero-Leakage Splitting**: Splits are strictly grouped by `patient_id` via `StratifiedGroupKFold` (0% patient overlap between `Dev Pool` and `Internal Test`, and 0% overlap across CV folds).
- **External Test Lock**: `Stanford DDI` (`external_test_ddi.csv`) is locked as a read-only external benchmark evaluated strictly once at final evaluation (Phase 4).
- **Provenance & Licensing**: Every dataset carries explicit license scope (`commercial_ok`, `public_ok`, `research_ok`, `research_only`). Any commercial production release requires models trained strictly on permissive (`CC-0` / `CC BY 4.0`) data; `v1.0` is an experimental academic/research prototype.

---

## 2. Active Dataset Registry (`DermaTriage v1.0`)

### Registry Entry D-01: `PAD-UFES-20`
- **Source**: Mendeley Data / Federal University of Espírito Santo (UFES), Brazil.
- **Publication**: Pacheco, A. G., et al. *"PAD-UFES-20: A skin lesion dataset composed of patient data and images collected with smartphones."* Data in Brief 32 (2020): 106221.
- **License**: `CC BY 4.0` (`commercial_ok` / `public_ok` with attribution).
- **Modality**: Consumer smartphone clinical photographs.
- **Volume**: **2,298** images, **1,891** lesions, **1,373** unique patients.
- **Class Distribution (6 subtypes)**: `bcc`: 845, `ack`: 730, `nev`: 244, `sek`: 235, `scc`: 192, `mel`: 52.
- **Role**: `Dev Pool` + `Internal Test` (grouped by `patient_id`) + verified `k-NN` reference index (`Dev Pool` subset only).

### Registry Entry D-02: `ISIC Clinical Close-up`
- **Source**: International Skin Imaging Collaboration (ISIC) Archive API (`clinical: close-up`).
- **License**: `CC-0` and `CC BY 4.0` (`commercial_ok` / `public_ok`).
- **Volume**: **79** mapped target images across 6 classes (after excluding **1,220** `unmapped` images during Phase 1 cleaning to eliminate domain skew and loss masking).
- **Class Distribution**: `bcc`: 29, `mel`: 20, `nev`: 15, `scc`: 15.
- **Role**: `Dev Pool` + `Internal Test` (grouped by `patient_id`) + verified `k-NN` reference index (`Dev Pool` subset only).

### Registry Entry D-03: `MED-NODE`
- **Source**: Department of Dermatology, University Medical Center Groningen (UMCG), Netherlands.
- **Publication**: Giotis, I., et al. *"MED-NODE: A computer-assisted melanoma diagnosis system using non-dermoscopic images."* Expert Systems with Applications 42 (2015).
- **License**: Academic Research Use with mandatory citation (`research_ok`).
- **Modality**: Macroscopic clinical digital camera photography.
- **Volume**: **170** images (**170** unique patients): `mel`: 70 (100% histopathologically confirmed), `nev`: 100.
- **Role**: `Dev Pool` + `Internal Test` (grouped by `patient_id`), strengthening minority class `mel`.

### Registry Entry D-04: `ISIC MILK`
- **Source**: ISIC Archive (`MILK study team`).
- **License**: `CC BY-NC` (`research_only`).
- **Volume**: **4,744** images across 6 target classes: `bcc`: 2,522, `nev`: 755, `scc`: 491, `mel`: 450, `sek`: 403, `ack`: 123.
- **Grouping & Role**: Lacks `patient_id` (grouped by `lesion_id` only). Therefore **strictly restricted to `Dev Pool` (Train/CV)** and **excluded from `Internal Test`** and from the `k-NN` index.

### Registry Entry D-05: `Stanford DDI` (Diverse Dermatology Images)
- **Source**: Stanford University School of Medicine.
- **Publication**: Daneshjou, R., et al. *"Disparities in dermatology AI performance on a diverse, curated clinical image set."* Science Advances 8 (2022).
- **License**: `CC BY-NC 4.0` (`research_only`).
- **Volume**: **656** clinical images across Fitzpatrick skin phototypes `FST I–VI`: **171** malignant (including **21** melanomas), **481** benign, **4** precancer (`ack`).
- **Role**: Locked read-only **`External Test`** (`data/splits/v2/external_test_ddi.csv`), evaluated strictly once at Phase 4 with 95% confidence intervals and `skin_tone` stratification.

---

## 3. Unified Split Manifest (`data/splits/v2/`) & Explicit Label Mapping
Generated reproducibly in [04_data_cleaning_and_splits.ipynb](../notebooks/04_data_cleaning_and_splits.ipynb) and recorded in [split_manifest.json](../data/splits/v2/split_manifest.json):
- **Clean Working Pool**: **7,291** images (4 sources) + **656** external test images (`Stanford DDI`).
- **`Dev Pool (5-Fold CV)`** (`dev_pool_5fold.csv`): **6,924** images (`bcc`: 3,261, `nev`: 1,049, `ack`: 755, `scc`: 674, `sek`: 608, `mel`: 577).
- **`Internal Test (~15% patients)`** (`internal_test.csv`): **367** images (`bcc`: 135, `ack`: 98, `nev`: 65, `sek`: 30, `scc`: 24, `mel`: 15).
- **`External Test`** (`external_test_ddi.csv`): **656** images (`Stanford DDI`, locked).
- **Explicit 6-Class & 3-Zone Taxonomy Mapping Across Sources**:
  - `bcc` (*Basal cell carcinoma* → `malignant`): `PAD-UFES-20: BCC`, `ISIC Clinical: Basal cell carcinoma`, `ISIC MILK: BCC`.
  - `scc` (*Squamous cell carcinoma / Bowen's* → `malignant`): `PAD-UFES-20: SCC`, `ISIC Clinical: Squamous cell carcinoma, NOS / SCC in situ`, `ISIC MILK: SCC / AKIEC (squamous)`.
  - `mel` (*Melanoma* → `malignant`): `PAD-UFES-20: MEL`, `ISIC Clinical: Melanoma / Melanoma in situ`, `MED-NODE: melanoma`, `ISIC MILK: MEL`.
  - `ack` (*Actinic keratosis* → `precancer`): `PAD-UFES-20: ACK`, `ISIC Clinical: Actinic keratosis`, `ISIC MILK: ACK`.
  - `nev` (*Melanocytic nevus* → `benign`): `PAD-UFES-20: NEV`, `ISIC Clinical: Nevus`, `MED-NODE: naevus`, `ISIC MILK: NV`.
  - `sek` (*Seborrheic keratosis* → `benign`): `PAD-UFES-20: SEK`, `ISIC Clinical: Seborrheic keratosis`, `ISIC MILK: BKL / SEK`.
- **Integrity & Historical Disclosure Audit (`CB-4`)**:
  - `patient_id` leakage (`Dev Pool` vs `Internal Test`): **0**
  - `patient_id` / `lesion_id` leakage across 5 CV folds: **0**
  - Exact `SHA-256` duplicates within pool or overlapping with `DDI`: **0**
  - *Historical Note*: An earlier prototype repository explored `PAD-UFES-20` and `Stanford DDI` under a different architecture and split before being discarded. `DermaTriage v1.0` was designed from scratch around `data/splits/v2/`; throughout `DermaTriage v1.0` development (Phases 1–3.5), `internal_test.csv` (`367`) and `external_test_ddi.csv` (`656`) have remained strictly unaccessed.

---

## 4. Excluded / Disallowed Datasets
| Dataset | Reason for Exclusion in `DermaTriage v1.0` |
|---|---|
| **`Fitzpatrick17k`** (595 candidate images) | Excluded after Phase 1 EDA due to visible `SFS` watermarks (`atlasdermatologico.com.br`) and 92.8% malignant class skew (high shortcut learning risk). |
| **`ISIC Clinical (unmapped)`** (1,220 images) | Excluded to prevent domain skew and masked-loss artifacts in the 6-class classifier. |
| **`Google SCIN`** | Crowd-sourced self-reports lacking histopathological verification; unsuitable for clinical triage training. |
| **`DermNet`** | Terms of service prohibit AI/ML model training without commercial licensing. |
