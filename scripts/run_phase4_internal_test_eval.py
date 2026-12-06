"""Phase 4 (Part 1): Single Blind Evaluation of Frozen DermaTriage v1.0 ONNX Bundle on Internal Test (n=367).

Strictly obeys Phase 4 methodological lock:
- Evaluates frozen `artifacts/models/smartphone_clinical/model.onnx` + `manifest.yaml` (SHA-256 verified)
  EXACTLY ONCE on full-resolution originals in `data/raw/` listed in `data/splits/v2/internal_test.csv`.
- NEVER accesses `external_test_ddi.csv` (Stanford DDI remains locked).
- Uses frozen temperatures (baked in ONNX) and frozen triage thresholds (0.35 / 0.20 / 0.25 / 0.75).
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anamnesis.questionnaire import AnamnesisEngine
from ml.anomaly.patch_localizer import compute_skin_ita_angle
from ml.datasets.validator import ImageValidator
from ml.explainability.deterministic_xai import ABCDEMorphometryEngine
from ml.inference.predictor import OnnxPredictor
from ml.models.dermatriage_multitask import SUBTYPE_CLASSES, SUBTYPE_TO_IDX, TRIAGE_CLASSES, TRIAGE_TO_IDX

BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "models" / "smartphone_clinical"
DEV_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
INTERNAL_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "internal_test.csv"
OUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test"


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Return 95% Wilson score interval (low, high) for proportion k / n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4))


def compute_ece_and_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            avg_c = float(np.mean(conf[m]))
            avg_a = float(np.mean(acc[m]))
            ece += (cnt / len(y_true)) * abs(avg_a - avg_c)
            bin_rows.append({"bin_low": round(float(bins[i]), 2), "bin_high": round(float(bins[i + 1]), 2),
                             "count": cnt, "avg_conf": round(avg_c, 4), "avg_acc": round(avg_a, 4)})
    return {"ece": round(float(ece), 4), "bins": bin_rows}


def cluster_bootstrap_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Compute 95% Cluster Bootstrap CI grouped by patient_id."""
    rng = np.random.default_rng(seed)
    clusters = df["patient_id"].astype(str).values
    uniq, inv = np.unique(clusters, return_inverse=True)
    c_idx = [np.where(inv == i)[0] for i in range(len(uniq))]
    n_c = len(uniq)

    y_sub = df["true_subtype"].map(SUBTYPE_TO_IDX).values
    p_sub = df["pred_subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df["true_triage"].map(TRIAGE_TO_IDX).values
    p_tri = df["pred_triage"].map(TRIAGE_TO_IDX).values
    y_mal = (y_tri == TRIAGE_TO_IDX["malignant"]).astype(int)
    prob_mal = df["prob_malignant"].values
    mel_idx = SUBTYPE_TO_IDX["mel"]

    m_sub_f1, m_bal, m_tri_f1, m_auc, m_ap, m_mel_rec = [], [], [], [], [], []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_idx[i] for i in drawn])
        ys, ps, yt, pt, ym = y_sub[idx], p_sub[idx], y_tri[idx], p_tri[idx], y_mal[idx]
        m_sub_f1.append(f1_score(ys, ps, labels=list(range(6)), average="macro", zero_division=0))
        m_bal.append(balanced_accuracy_score(ys, ps))
        m_tri_f1.append(f1_score(yt, pt, labels=list(range(3)), average="macro", zero_division=0))
        if len(np.unique(ym)) == 2:
            m_auc.append(roc_auc_score(ym, prob_mal[idx]))
            m_ap.append(average_precision_score(ym, prob_mal[idx]))
        if np.any(ys == mel_idx):
            m_mel_rec.append(recall_score(ys == mel_idx, ps == mel_idx, zero_division=0))

    def _ci(arr: List[float]) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 4),
            "ci95_low": round(float(np.percentile(a, 2.5)), 4),
            "ci95_high": round(float(np.percentile(a, 97.5)), 4),
        }

    return {
        "n_clusters_patients": int(n_c),
        "n_boot": int(n_boot),
        "subtype_macro_f1": _ci(m_sub_f1),
        "subtype_balanced_acc": _ci(m_bal),
        "triage_macro_f1": _ci(m_tri_f1),
        "triage_roc_auc": _ci(m_auc),
        "triage_pr_auc": _ci(m_ap),
        "mel_recall_argmax": _ci(m_mel_rec),
    }


def compute_dca(y_mal: np.ndarray, p_mal: np.ndarray) -> List[Dict[str, float]]:
    """Decision-Curve Analysis across threshold probabilities 1%..50%."""
    prev = float(np.mean(y_mal))
    n = len(y_mal)
    rows = []
    for pt in np.linspace(0.01, 0.50, 50):
        pred_pos = p_mal >= pt
        tp = int(np.sum(pred_pos & (y_mal == 1)))
        fp = int(np.sum(pred_pos & (y_mal == 0)))
        w = pt / (1.0 - pt)
        nb_model = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        avoided = (nb_model - nb_all) / w * 100.0 if w > 0 else 0.0
        rows.append({
            "threshold": round(float(pt), 3),
            "nb_model": round(float(nb_model), 4),
            "nb_refer_all": round(float(nb_all), 4),
            "nb_refer_none": 0.0,
            "avoided_referrals_per_100": round(float(avoided), 2),
        })
    return rows


def compute_risk_coverage(errors: np.ndarray, scores_desc: np.ndarray) -> Dict[str, Any]:
    """Compute Risk-Coverage curve and AURC (higher score = more confident / keep first)."""
    order = np.argsort(-scores_desc)
    err_sorted = errors[order].astype(np.float64)
    n = len(err_sorted)
    covs = np.arange(1, n + 1) / float(n)
    risks = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, covs)) * 100.0
    # Sample 25 points for plotting
    idxs = np.unique(np.linspace(max(0, int(0.1 * n) - 1), n - 1, 25).astype(int))
    return {
        "aurc_pct": round(aurc, 3),
        "coverages": [round(float(covs[i]), 4) for i in idxs],
        "risks": [round(float(risks[i]), 4) for i in idxs],
    }


def run_degradation_stress_test(
    df_int: pd.DataFrame,
    predictor: OnnxPredictor,
    n_samples: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate ImageValidator rejection & ONNX triage accuracy under Blur / Darkness / Low Contrast."""
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(df_int), size=min(n_samples, len(df_int)), replace=False)
    sub = df_int.iloc[sample_idx].reset_index(drop=True)

    modes = ["clean", "motion_blur", "severe_darkness", "low_contrast"]
    results: Dict[str, Any] = {}

    for mode in modes:
        n_rejected = 0
        y_tri_all, p_tri_all, p_mal_all = [], [], []
        y_tri_pass, p_tri_pass = [], []

        for r in sub.itertuples(index=False):
            with Image.open(PROJECT_ROOT / r.file_path) as im:
                rgb = im.convert("RGB")
                if mode == "motion_blur":
                    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=6.0))
                elif mode == "severe_darkness":
                    rgb = ImageEnhance.Brightness(rgb).enhance(0.16)
                elif mode == "low_contrast":
                    rgb = ImageEnhance.Contrast(rgb).enhance(0.18)

                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=92)
                raw_bytes = buf.getvalue()

                val_res, _ = predictor.validator.validate_bytes(raw_bytes)
                is_rej = not val_res.is_valid
                if is_rej:
                    n_rejected += 1

                inp = predictor.preprocess_image(rgb)
                ort_out = predictor.session.run(None, {predictor.input_name: inp})
                tri_p = np.asarray(ort_out[1][0], dtype=np.float64)
                yt = TRIAGE_TO_IDX[str(r.triage_3class)]
                pt = int(np.argmax(tri_p))

                y_tri_all.append(yt)
                p_tri_all.append(pt)
                p_mal_all.append(float(tri_p[TRIAGE_TO_IDX["malignant"]]))
                if not is_rej:
                    y_tri_pass.append(yt)
                    p_tri_pass.append(pt)

        y_mal_bin = (np.array(y_tri_all) == TRIAGE_TO_IDX["malignant"]).astype(int)
        results[mode] = {
            "n_tested": len(sub),
            "validator_rejected_count": int(n_rejected),
            "validator_rejection_rate_pct": round(100.0 * n_rejected / len(sub), 2),
            "unfiltered_triage_macro_f1": round(float(f1_score(y_tri_all, p_tri_all, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
            "unfiltered_triage_auc": round(float(roc_auc_score(y_mal_bin, p_mal_all)), 4),
            "passed_count": int(len(y_tri_pass)),
            "passed_triage_macro_f1": (
                round(float(f1_score(y_tri_pass, p_tri_pass, labels=[0, 1, 2], average="macro", zero_division=0)), 4)
                if len(y_tri_pass) >= 5 else None
            ),
        }
    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.time()

    df_dev = pd.read_csv(DEV_CSV)
    df_int = pd.read_csv(INTERNAL_CSV)

    # 1. Zero-Leakage Integrity Audit
    dev_pids = set(df_dev["patient_id"].dropna().astype(str))
    int_pids = set(df_int["patient_id"].dropna().astype(str))
    dev_lids = set(df_dev["lesion_id"].dropna().astype(str))
    int_lids = set(df_int["lesion_id"].dropna().astype(str))
    dev_shas = set(df_dev["sha256"].dropna().astype(str))
    int_shas = set(df_int["sha256"].dropna().astype(str))
    dev_ids = set(df_dev["image_id"].astype(str))
    int_ids = set(df_int["image_id"].astype(str))

    knn_npz = np.load(BUNDLE_DIR / "knn_index.npz", allow_pickle=False)
    knn_ids = set(str(x) for x in knn_npz["image_ids"])
    knn_embs = knn_npz["embeddings"].astype(np.float32)

    leakage_audit = {
        "n_dev_pool": int(len(df_dev)),
        "n_internal_test": int(len(df_int)),
        "n_internal_unique_patients": int(len(int_pids)),
        "patient_id_overlap": int(len(dev_pids & int_pids)),
        "lesion_id_overlap": int(len(dev_lids & int_lids)),
        "image_id_overlap": int(len(dev_ids & int_ids)),
        "sha256_overlap": int(len(dev_shas & int_shas)),
        "knn_index_overlap": int(len(knn_ids & int_ids)),
    }
    print("[Phase 4] Leakage audit:", leakage_audit, flush=True)
    assert leakage_audit["patient_id_overlap"] == 0
    assert leakage_audit["sha256_overlap"] == 0
    assert leakage_audit["knn_index_overlap"] == 0

    # 2. Load Frozen Production Bundle (auto-verifies onnx_sha256!)
    predictor = OnnxPredictor(BUNDLE_DIR)
    thresholds = predictor.manifest_thresholds
    print(f"[Phase 4] Loaded frozen ONNX bundle (SHA-256 verified). Thresholds={thresholds}", flush=True)

    # 3. Single Blind Inference Pass over all 367 full-resolution originals
    pred_rows: List[Dict[str, Any]] = []
    embs_list: List[np.ndarray] = []

    for idx, r in enumerate(df_int.itertuples(index=False), start=1):
        img_path = PROJECT_ROOT / str(r.file_path)
        raw_bytes = img_path.read_bytes()

        # Full production quality check
        q_res, _ = predictor.validator.validate_bytes(raw_bytes)

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            # Pure ONNX latency & inference
            t_onnx0 = time.perf_counter()
            inp = predictor.preprocess_image(rgb)
            ort_out = predictor.session.run(None, {predictor.input_name: inp})
            onnx_ms = (time.perf_counter() - t_onnx0) * 1000.0

            sub_p = np.asarray(ort_out[0][0], dtype=np.float64)
            tri_p = np.asarray(ort_out[1][0], dtype=np.float64)
            emb = np.asarray(ort_out[2][0], dtype=np.float32)

            # Skin OOD & ITA° physiological skin tone
            ood_dict = predictor._evaluate_skin_ood(rgb)
            rgb_224 = np.array(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
            lab_224 = ABCDEMorphometryEngine.rgb_to_cielab(rgb_224)
            ita_info = compute_skin_ita_angle(lab_224)

            # Top-3 k-NN from Dev Pool permissive index + 1920D max cosine similarity (OOD score)
            emb_norm = emb / max(float(np.linalg.norm(emb)), 1e-8)
            knn_sims = knn_embs @ emb_norm
            max_knn_sim = float(np.max(knn_sims))
            top3_knn = predictor.retrieve_similar_biopsy_cases(sub_p, k=3, embedding=emb)

            # Deterministic triage engine (vision-only, G=0) with exact frozen manifest thresholds
            prob_dict = {c: float(sub_p[i]) for i, c in enumerate(SUBTYPE_CLASSES)}
            tri_dict = {z: float(tri_p[i]) for i, z in enumerate(TRIAGE_CLASSES)}
            t_clipped = np.clip(tri_p, 1e-12, 1.0)
            tri_entropy = float(-np.sum(t_clipped * np.log(t_clipped)))

            triage_dec = AnamnesisEngine.determine_triage(
                image_probabilities=prob_dict,
                anamnesis=None,
                is_blurry=False,
                entropy=tri_entropy,
                thresholds=thresholds,
                triage_probabilities=tri_dict,
            )

            # Also compute ABCDE on error/spotlight candidates later or lightweight here
            row = {
                "image_id": str(r.image_id),
                "dataset": str(r.dataset),
                "patient_id": str(r.patient_id),
                "lesion_id": str(r.lesion_id),
                "file_path": str(r.file_path),
                "age": float(r.age) if pd.notna(r.age) else np.nan,
                "sex": str(r.sex) if pd.notna(r.sex) else "",
                "anatom_site": str(r.anatom_site) if pd.notna(r.anatom_site) else "",
                "width": int(r.width),
                "height": int(r.height),
                "true_subtype": str(r.subtype),
                "pred_subtype": SUBTYPE_CLASSES[int(np.argmax(sub_p))],
                "true_triage": str(r.triage_3class),
                "pred_triage": TRIAGE_CLASSES[int(np.argmax(tri_p))],
                "triage_zone": str(triage_dec.triage_zone),
                "referral_recommended": bool(triage_dec.referral_recommended),
                "sub_max_prob": round(float(np.max(sub_p)), 6),
                "tri_max_prob": round(float(np.max(tri_p)), 6),
                "tri_entropy": round(tri_entropy, 6),
                "knn_max_cos_sim": round(max_knn_sim, 4),
                "knn_top1_id": top3_knn[0]["image_id"] if top3_knn else "",
                "knn_top1_subtype": top3_knn[0]["subtype_id"] if top3_knn else "",
                "knn_top1_sim": top3_knn[0]["cosine_similarity"] if top3_knn else 0.0,
                "validator_is_valid": bool(q_res.is_valid),
                "validator_reason": str(q_res.rejection_reason or ""),
                "validator_blur": round(float(q_res.blur_score), 2),
                "ood_non_skin": bool(ood_dict["is_ood_non_skin"]),
                "skin_pixel_ratio": float(ood_dict["skin_pixel_ratio"]),
                "ita_degrees": float(ita_info["ita_degrees"]),
                "ita_group": str(ita_info["ita_group"]),
                "onnx_latency_ms": round(onnx_ms, 2),
            }
            for i, c in enumerate(SUBTYPE_CLASSES):
                row[f"prob_{c}"] = round(float(sub_p[i]), 6)
            for i, z in enumerate(TRIAGE_CLASSES):
                row[f"prob_{z}"] = round(float(tri_p[i]), 6)

            pred_rows.append(row)
            embs_list.append(emb.astype(np.float32))

        if idx % 100 == 0 or idx == len(df_int):
            print(f"[Phase 4] Evaluated {idx}/{len(df_int)} originals...", flush=True)

    df_pred = pd.DataFrame(pred_rows)
    df_pred.to_csv(OUT_DIR / "internal_test_predictions.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "internal_test_embeddings.npz",
        image_ids=df_pred["image_id"].values,
        embeddings=np.stack(embs_list, axis=0),
    )

    # 4. Compute All Metrics
    y_sub = df_pred["true_subtype"].map(SUBTYPE_TO_IDX).values
    p_sub = df_pred["pred_subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_pred["true_triage"].map(TRIAGE_TO_IDX).values
    p_tri = df_pred["pred_triage"].map(TRIAGE_TO_IDX).values
    y_mal = (y_tri == TRIAGE_TO_IDX["malignant"]).astype(int)
    sub_probs = df_pred[[f"prob_{c}" for c in SUBTYPE_CLASSES]].values
    tri_probs = df_pred[[f"prob_{z}" for z in TRIAGE_CLASSES]].values
    prob_mal = df_pred["prob_malignant"].values

    mel_mask = y_sub == SUBTYPE_TO_IDX["mel"]
    mal_mask = y_tri == TRIAGE_TO_IDX["malignant"]
    pre_mask = y_tri == TRIAGE_TO_IDX["precancer"]
    ben_mask = y_tri == TRIAGE_TO_IDX["benign"]
    zones = df_pred["triage_zone"].values

    # Per-class precision / recall / f1 / support / OvR AUC
    prec, rec, f1c, sup = precision_recall_fscore_support(y_sub, p_sub, labels=list(range(6)), zero_division=0)
    per_class = {}
    for i, c in enumerate(SUBTYPE_CLASSES):
        yb = (y_sub == i).astype(int)
        auc_c = round(float(roc_auc_score(yb, sub_probs[:, i])), 4) if len(np.unique(yb)) == 2 else None
        per_class[c] = {
            "support": int(sup[i]),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1c[i]), 4),
            "ovr_roc_auc": auc_c,
        }

    # Clinical 3-zone operating metrics with exact counts & Wilson 95% CI
    def _rate(mask: np.ndarray, cond: np.ndarray) -> Dict[str, Any]:
        n = int(np.sum(mask))
        k = int(np.sum(mask & cond))
        lo, hi = wilson_ci(k, n)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n > 0 else 0.0, "wilson_ci95": [lo, hi]}

    clinical_triage = {
        "melanoma_red_recall": _rate(mel_mask, zones == "red"),
        "melanoma_non_green_recall": _rate(mel_mask, zones != "green"),
        "melanoma_green_frr": _rate(mel_mask, zones == "green"),
        "malignant_red_recall": _rate(mal_mask, zones == "red"),
        "malignant_non_green_recall": _rate(mal_mask, zones != "green"),
        "malignant_green_frr": _rate(mal_mask, zones == "green"),
        "precancer_red_or_yellow_recall": _rate(pre_mask, zones != "green"),
        "benign_non_red_specificity": _rate(ben_mask, zones != "red"),
        "benign_green_rate": _rate(ben_mask, zones == "green"),
        "zone_distribution_all": {z: int(np.sum(zones == z)) for z in ["red", "yellow", "green"]},
        "zone_by_true_triage": {
            t: {z: int(np.sum((df_pred["true_triage"] == t) & (zones == z))) for z in ["red", "yellow", "green"]}
            for t in TRIAGE_CLASSES
        },
        "zone_by_true_subtype": {
            s: {z: int(np.sum((df_pred["true_subtype"] == s) & (zones == z))) for z in ["red", "yellow", "green"]}
            for s in SUBTYPE_CLASSES
        },
    }

    # Calibration
    cal_sub = compute_ece_and_bins(sub_probs, y_sub, n_bins=10)
    cal_tri = compute_ece_and_bins(tri_probs, y_tri, n_bins=10)
    brier_mal = round(float(brier_score_loss(y_mal, prob_mal)), 4)

    # Stratifications: dataset, ITA° phototype, anatomical site, age group
    def _strat_metrics(col_series: pd.Series) -> Dict[str, Any]:
        out = {}
        for grp_name, gdf in df_pred.groupby(col_series):
            if len(gdf) == 0:
                continue
            ys = gdf["true_subtype"].map(SUBTYPE_TO_IDX).values
            ps = gdf["pred_subtype"].map(SUBTYPE_TO_IDX).values
            yt = gdf["true_triage"].map(TRIAGE_TO_IDX).values
            pt = gdf["pred_triage"].map(TRIAGE_TO_IDX).values
            ym = (yt == TRIAGE_TO_IDX["malignant"]).astype(int)
            present = sorted(set(ys.tolist()))
            z_g = gdf["triage_zone"].values
            mal_g = yt == TRIAGE_TO_IDX["malignant"]
            ben_g = yt == TRIAGE_TO_IDX["benign"]
            out[str(grp_name)] = {
                "n": int(len(gdf)),
                "subtype_macro_f1": round(float(f1_score(ys, ps, labels=present, average="macro", zero_division=0)), 4),
                "triage_macro_f1": round(float(f1_score(yt, pt, labels=sorted(set(yt.tolist())), average="macro", zero_division=0)), 4),
                "triage_roc_auc": round(float(roc_auc_score(ym, gdf["prob_malignant"].values)), 4) if len(np.unique(ym)) == 2 else None,
                "mal_red_recall": round(float(np.mean(z_g[mal_g] == "red")), 4) if np.any(mal_g) else None,
                "ben_non_red_spec": round(float(np.mean(z_g[ben_g] != "red")), 4) if np.any(ben_g) else None,
            }
        return out

    # Group ITA into 3 clinical phototype buckets
    def _ita_bucket(deg: float) -> str:
        if deg > 41.0:
            return "FST I-II (Light, ITA>41°)"
        if deg > 10.0:
            return "FST III-IV (Intermediate/Tan, 10°..41°)"
        return "FST V-VI (Brown/Dark, ITA<=10°)"

    df_pred["ita_bucket"] = df_pred["ita_degrees"].map(_ita_bucket)
    df_pred["age_group"] = pd.cut(
        df_pred["age"], bins=[0, 49.9, 69.9, 120], labels=["<50", "50-69", "70+"]
    ).astype(str).replace("nan", "Unknown")
    df_pred["anatom_clean"] = df_pred["anatom_site"].replace("", "Unknown")
    df_pred.to_csv(OUT_DIR / "internal_test_predictions.csv", index=False)

    # Risk-Coverage (AURC)
    sub_err = (y_sub != p_sub).astype(int)
    tri_err = (y_tri != p_tri).astype(int)
    risk_cov = {
        "subtype_msp": compute_risk_coverage(sub_err, df_pred["sub_max_prob"].values),
        "subtype_knn_cos": compute_risk_coverage(sub_err, df_pred["knn_max_cos_sim"].values),
        "triage_msp": compute_risk_coverage(tri_err, df_pred["tri_max_prob"].values),
        "triage_neg_entropy": compute_risk_coverage(tri_err, -df_pred["tri_entropy"].values),
        "triage_msp_plus_knn": compute_risk_coverage(
            tri_err, 0.7 * df_pred["tri_max_prob"].values + 0.3 * df_pred["knn_max_cos_sim"].values
        ),
    }

    # Cluster Bootstrap 95% CI
    print("[Phase 4] Running 2,000-iteration patient-clustered Bootstrap...", flush=True)
    boot_ci = cluster_bootstrap_ci(df_pred, n_boot=2000, seed=42)

    # Image Quality Degradation Stress Test
    print("[Phase 4] Running Image Quality Degradation Stress Test (n=100 x 4)...", flush=True)
    degrad = run_degradation_stress_test(df_int, predictor, n_samples=100, seed=42)

    # Error Case Registry
    missed_mel = df_pred[(df_pred["true_subtype"] == "mel") & (df_pred["triage_zone"] != "red")].copy()
    mal_green_frr = df_pred[(df_pred["true_triage"] == "malignant") & (df_pred["triage_zone"] == "green")].copy()
    ben_red_fp = df_pred[(df_pred["true_triage"] == "benign") & (df_pred["triage_zone"] == "red")].sort_values("prob_malignant", ascending=False)

    summary = {
        "phase": "Phase 4 (Part 1) — Internal Test Single Blind Evaluation",
        "external_test_ddi_touched": False,
        "bundle_version": predictor.manifest.get("version"),
        "onnx_sha256": predictor.manifest.get("onnx_sha256"),
        "leakage_audit": leakage_audit,
        "overall": {
            "n_samples": int(len(df_pred)),
            "subtype_macro_f1": round(float(f1_score(y_sub, p_sub, labels=list(range(6)), average="macro", zero_division=0)), 4),
            "subtype_balanced_acc": round(float(balanced_accuracy_score(y_sub, p_sub)), 4),
            "mel_recall_argmax": round(float(recall_score(y_sub == SUBTYPE_TO_IDX["mel"], p_sub == SUBTYPE_TO_IDX["mel"], zero_division=0)), 4),
            "triage_macro_f1": round(float(f1_score(y_tri, p_tri, labels=list(range(3)), average="macro", zero_division=0)), 4),
            "triage_roc_auc": round(float(roc_auc_score(y_mal, prob_mal)), 4),
            "triage_pr_auc": round(float(average_precision_score(y_mal, prob_mal)), 4),
            "brier_malignant": brier_mal,
        },
        "cluster_bootstrap_95ci": boot_ci,
        "per_class": per_class,
        "confusion_matrix_subtype": confusion_matrix(y_sub, p_sub, labels=list(range(6))).tolist(),
        "confusion_matrix_triage": confusion_matrix(y_tri, p_tri, labels=list(range(3))).tolist(),
        "clinical_triage": clinical_triage,
        "calibration": {"subtype": cal_sub, "triage": cal_tri, "brier_malignant": brier_mal},
        "quality_and_ood_gates": {
            "validator_pass_count": int(df_pred["validator_is_valid"].sum()),
            "validator_reject_count": int((~df_pred["validator_is_valid"]).sum()),
            "validator_reject_ids": df_pred.loc[~df_pred["validator_is_valid"], "image_id"].tolist(),
            "ood_non_skin_count": int(df_pred["ood_non_skin"].sum()),
            "ood_non_skin_ids": df_pred.loc[df_pred["ood_non_skin"], "image_id"].tolist(),
            "onnx_cpu_latency_mean_ms": round(float(df_pred["onnx_latency_ms"].mean()), 2),
            "onnx_cpu_latency_p95_ms": round(float(np.percentile(df_pred["onnx_latency_ms"], 95)), 2),
        },
        "stratification": {
            "by_dataset": _strat_metrics(df_pred["dataset"]),
            "by_ita_phototype": _strat_metrics(df_pred["ita_bucket"]),
            "by_anatom_site": _strat_metrics(df_pred["anatom_clean"]),
            "by_age_group": _strat_metrics(df_pred["age_group"]),
        },
        "dca": compute_dca(y_mal, prob_mal),
        "risk_coverage": risk_cov,
        "degradation_stress_test": degrad,
        "error_cases": {
            "non_red_melanomas_count": int(len(missed_mel)),
            "non_red_melanomas": missed_mel[["image_id", "dataset", "triage_zone", "pred_subtype", "prob_mel", "prob_malignant", "knn_top1_subtype"]].to_dict(orient="records"),
            "malignant_green_frr_count": int(len(mal_green_frr)),
            "malignant_green_frr": mal_green_frr[["image_id", "dataset", "true_subtype", "pred_subtype", "prob_malignant", "prob_benign", "knn_top1_subtype"]].to_dict(orient="records"),
            "benign_red_fp_count": int(len(ben_red_fp)),
            "top8_benign_red_fp": ben_red_fp.head(8)[["image_id", "dataset", "true_subtype", "pred_subtype", "prob_malignant", "prob_mel", "knn_top1_subtype"]].to_dict(orient="records"),
        },
        "elapsed_sec": round(time.time() - t0_all, 2),
    }

    with open(OUT_DIR / "phase4_internal_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== PHASE 4: INTERNAL TEST (n=367) BLIND RESULTS ===", flush=True)
    ov = summary["overall"]
    ct = summary["clinical_triage"]
    print(f"  Subtype Macro-F1 : {ov['subtype_macro_f1']:.4f} (95% CI: {boot_ci['subtype_macro_f1']['ci95_low']:.4f}..{boot_ci['subtype_macro_f1']['ci95_high']:.4f})", flush=True)
    print(f"  Balanced Accuracy: {ov['subtype_balanced_acc']:.4f} (95% CI: {boot_ci['subtype_balanced_acc']['ci95_low']:.4f}..{boot_ci['subtype_balanced_acc']['ci95_high']:.4f})", flush=True)
    print(f"  Triage Macro-F1  : {ov['triage_macro_f1']:.4f} (95% CI: {boot_ci['triage_macro_f1']['ci95_low']:.4f}..{boot_ci['triage_macro_f1']['ci95_high']:.4f})", flush=True)
    print(f"  Triage ROC-AUC   : {ov['triage_roc_auc']:.4f} (95% CI: {boot_ci['triage_roc_auc']['ci95_low']:.4f}..{boot_ci['triage_roc_auc']['ci95_high']:.4f})", flush=True)
    print(f"  Triage PR-AUC    : {ov['triage_pr_auc']:.4f}", flush=True)
    print(f"  Melanoma Red Rec : {ct['melanoma_red_recall']['k']}/{ct['melanoma_red_recall']['n']} ({ct['melanoma_red_recall']['rate']*100:.1f}%, Wilson {ct['melanoma_red_recall']['wilson_ci95']})", flush=True)
    print(f"  Melanoma Non-Grn : {ct['melanoma_non_green_recall']['k']}/{ct['melanoma_non_green_recall']['n']} ({ct['melanoma_non_green_recall']['rate']*100:.1f}%)", flush=True)
    print(f"  Malignant Red Rec: {ct['malignant_red_recall']['k']}/{ct['malignant_red_recall']['n']} ({ct['malignant_red_recall']['rate']*100:.1f}%)", flush=True)
    print(f"  Malignant FRR    : {ct['malignant_green_frr']['k']}/{ct['malignant_green_frr']['n']} ({ct['malignant_green_frr']['rate']*100:.2f}%)", flush=True)
    print(f"  Benign Non-Red Sp: {ct['benign_non_red_specificity']['k']}/{ct['benign_non_red_specificity']['n']} ({ct['benign_non_red_specificity']['rate']*100:.1f}%)", flush=True)
    print(f"  Calibration ECE  : Sub={cal_sub['ece']:.4f}, Tri={cal_tri['ece']:.4f}, Brier(Mal)={brier_mal:.4f}", flush=True)
    print(f"  CPU ONNX Latency : mean={summary['quality_and_ood_gates']['onnx_cpu_latency_mean_ms']:.1f}ms, p95={summary['quality_and_ood_gates']['onnx_cpu_latency_p95_ms']:.1f}ms", flush=True)
    print(f"  Elapsed          : {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
