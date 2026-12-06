"""Phase 4 (Part 2): Single Blind External Stress-Test of Frozen DermaTriage v1.0 ONNX Bundle on Stanford DDI (n=656).

Strictly obeys Phase 4 methodological lock:
- Evaluates frozen `artifacts/models/smartphone_clinical/model.onnx` + `manifest.yaml` (SHA-256 verified)
  EXACTLY ONCE on all 656 full-resolution originals in `data/raw/ddi/`.
- Uses frozen temperatures (baked in ONNX) and frozen triage thresholds (0.35 / 0.20 / 0.25 / 0.75).
- Reports honest Domain Shift, Fitzpatrick FST I-II / III-IV / V-VI disparity, and Open-World
  (unmapped OOD dermatoses, n=315) behavior with 95% Bootstrap & Wilson CIs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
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
from ml.explainability.deterministic_xai import ABCDEMorphometryEngine
from ml.inference.predictor import OnnxPredictor
from ml.models.dermatriage_multitask import SUBTYPE_CLASSES, SUBTYPE_TO_IDX, TRIAGE_CLASSES, TRIAGE_TO_IDX

BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "models" / "smartphone_clinical"
DEV_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
INTERNAL_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "internal_test.csv"
DDI_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "external_test_ddi.csv"
DDI_META_CSV = PROJECT_ROOT / "data" / "raw" / "ddi" / "ddi_metadata.csv"
OUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi"

FST_LABELS = {
    12: "FST I-II (Light)",
    34: "FST III-IV (Medium)",
    56: "FST V-VI (Dark)",
}


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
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


def bootstrap_ci_binary(y_mal: np.ndarray, p_mal: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_mal)
    aucs, aps, briers = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ym = y_mal[idx]
        if len(np.unique(ym)) < 2:
            continue
        pm = p_mal[idx]
        aucs.append(roc_auc_score(ym, pm))
        aps.append(average_precision_score(ym, pm))
        briers.append(brier_score_loss(ym, pm))

    def _ci(a: List[float]) -> Dict[str, float]:
        arr = np.asarray(a, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {"roc_auc": _ci(aucs), "pr_auc": _ci(aps), "brier": _ci(briers)}


def compute_dca(y_mal: np.ndarray, p_mal: np.ndarray) -> List[Dict[str, float]]:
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
    order = np.argsort(-scores_desc)
    err_sorted = errors[order].astype(np.float64)
    n = len(err_sorted)
    covs = np.arange(1, n + 1) / float(n)
    risks = np.cumsum(err_sorted) / np.arange(1, n + 1)
    aurc = float(np.trapezoid(risks, covs)) * 100.0
    idxs = np.unique(np.linspace(max(0, int(0.1 * n) - 1), n - 1, 25).astype(int))
    return {
        "aurc_pct": round(aurc, 3),
        "coverages": [round(float(covs[i]), 4) for i in idxs],
        "risks": [round(float(risks[i]), 4) for i in idxs],
    }


def _rate_dict(mask: np.ndarray, cond: np.ndarray) -> Dict[str, Any]:
    n = int(np.sum(mask))
    k = int(np.sum(mask & cond))
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n > 0 else 0.0, "wilson_ci95": [lo, hi]}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0_all = time.time()

    df_dev = pd.read_csv(DEV_CSV)
    df_int = pd.read_csv(INTERNAL_CSV)
    df_ddi = pd.read_csv(DDI_CSV)
    df_ddi_meta = pd.read_csv(DDI_META_CSV)

    # Attach exact histological disease name from Stanford DDI metadata
    disease_map = dict(zip(df_ddi_meta["DDI_ID"].astype(int), df_ddi_meta["disease"].astype(str)))
    df_ddi["disease"] = df_ddi["image_id"].astype(int).map(disease_map).fillna("unknown")
    df_ddi["is_mapped_6class"] = df_ddi["subtype"].isin(SUBTYPE_CLASSES)
    df_ddi["fst_group"] = df_ddi["skin_tone"].astype(int).map(FST_LABELS)

    # 1. Zero-Leakage SHA-256 Integrity Check
    dev_shas = set(df_dev["sha256"].dropna().astype(str))
    int_shas = set(df_int["sha256"].dropna().astype(str))
    ddi_shas = set(df_ddi["sha256"].dropna().astype(str))
    knn_npz = np.load(BUNDLE_DIR / "knn_index.npz", allow_pickle=False)
    knn_embs = knn_npz["embeddings"].astype(np.float32)

    leakage_audit = {
        "n_ddi_total": int(len(df_ddi)),
        "n_ddi_mapped_6class": int(df_ddi["is_mapped_6class"].sum()),
        "n_ddi_unmapped_ood": int((~df_ddi["is_mapped_6class"]).sum()),
        "sha256_overlap_dev_pool": int(len(dev_shas & ddi_shas)),
        "sha256_overlap_internal_test": int(len(int_shas & ddi_shas)),
    }
    print("[Phase 4 DDI] Leakage audit:", leakage_audit, flush=True)
    assert leakage_audit["sha256_overlap_dev_pool"] == 0
    assert leakage_audit["sha256_overlap_internal_test"] == 0

    # 2. Load Frozen Production Bundle (SHA-256 verified)
    predictor = OnnxPredictor(BUNDLE_DIR)
    thresholds = predictor.manifest_thresholds
    print(f"[Phase 4 DDI] Loaded frozen ONNX bundle (SHA-256 verified). Thresholds={thresholds}", flush=True)

    # 3. Single Blind Inference Pass over all 656 full-resolution DDI originals
    pred_rows: List[Dict[str, Any]] = []
    embs_list: List[np.ndarray] = []

    for idx, r in enumerate(df_ddi.itertuples(index=False), start=1):
        img_path = PROJECT_ROOT / str(r.file_path)
        raw_bytes = img_path.read_bytes()
        q_res, _ = predictor.validator.validate_bytes(raw_bytes)

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            t_onnx0 = time.perf_counter()
            inp = predictor.preprocess_image(rgb)
            ort_out = predictor.session.run(None, {predictor.input_name: inp})
            onnx_ms = (time.perf_counter() - t_onnx0) * 1000.0

            sub_p = np.asarray(ort_out[0][0], dtype=np.float64)
            tri_p = np.asarray(ort_out[1][0], dtype=np.float64)
            emb = np.asarray(ort_out[2][0], dtype=np.float32)

            ood_dict = predictor._evaluate_skin_ood(rgb)
            rgb_224 = np.array(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
            lab_224 = ABCDEMorphometryEngine.rgb_to_cielab(rgb_224)
            ita_info = compute_skin_ita_angle(lab_224)

            emb_norm = emb / max(float(np.linalg.norm(emb)), 1e-8)
            knn_sims = knn_embs @ emb_norm
            max_knn_sim = float(np.max(knn_sims))
            top3_knn = predictor.retrieve_similar_biopsy_cases(sub_p, k=3, embedding=emb)

            prob_dict = {c: float(sub_p[i]) for i, c in enumerate(SUBTYPE_CLASSES)}
            tri_dict = {z: float(tri_p[i]) for i, z in enumerate(TRIAGE_CLASSES)}
            t_clipped = np.clip(tri_p, 1e-12, 1.0)
            tri_entropy = float(-np.sum(t_clipped * np.log(t_clipped)))

            # Production rule (anamnesis=None)
            triage_dec_none = AnamnesisEngine.determine_triage(
                image_probabilities=prob_dict,
                anamnesis=None,
                is_blurry=False,
                entropy=tri_entropy,
                thresholds=thresholds,
                triage_probabilities=tri_dict,
            )

            # Complete negative Glasgow (G=0, pure vision 3-zone triage)
            is_red_g0 = (tri_dict["malignant"] >= float(thresholds["tau_malignant"])) or (
                prob_dict["mel"] >= float(thresholds["tau_referral_melanoma"])
            )
            is_green_g0 = (
                (not is_red_g0)
                and (tri_dict["benign"] >= float(thresholds["tau_benign"]))
                and (tri_dict["precancer"] < float(thresholds["tau_precancer"]))
                and (tri_entropy <= float(thresholds.get("triage_entropy_limit", 0.75)))
            )
            zone_g0 = "red" if is_red_g0 else ("green" if is_green_g0 else "yellow")

            row = {
                "image_id": int(r.image_id),
                "dataset": "stanford_ddi",
                "file_path": str(r.file_path),
                "skin_tone": int(r.skin_tone),
                "fst_group": str(r.fst_group),
                "disease": str(r.disease),
                "is_mapped_6class": bool(r.is_mapped_6class),
                "true_subtype": str(r.subtype),
                "pred_subtype": SUBTYPE_CLASSES[int(np.argmax(sub_p))],
                "true_triage": str(r.triage_3class),
                "pred_triage": TRIAGE_CLASSES[int(np.argmax(tri_p))],
                "triage_zone_no_anamnesis": str(triage_dec_none.triage_zone),
                "triage_zone_g0": zone_g0,
                "sub_max_prob": round(float(np.max(sub_p)), 6),
                "tri_max_prob": round(float(np.max(tri_p)), 6),
                "tri_entropy": round(tri_entropy, 6),
                "knn_max_cos_sim": round(max_knn_sim, 4),
                "knn_top1_id": top3_knn[0]["image_id"] if top3_knn else "",
                "knn_top1_subtype": top3_knn[0]["subtype_id"] if top3_knn else "",
                "knn_top1_sim": top3_knn[0]["cosine_similarity"] if top3_knn else 0.0,
                "validator_is_valid": bool(q_res.is_valid),
                "validator_reason": str(q_res.rejection_reason or ""),
                "ood_non_skin": bool(ood_dict["is_ood_non_skin"]),
                "ita_degrees": float(ita_info["ita_degrees"]),
                "onnx_latency_ms": round(onnx_ms, 2),
            }
            for i, c in enumerate(SUBTYPE_CLASSES):
                row[f"prob_{c}"] = round(float(sub_p[i]), 6)
            for i, z in enumerate(TRIAGE_CLASSES):
                row[f"prob_{z}"] = round(float(tri_p[i]), 6)

            pred_rows.append(row)
            embs_list.append(emb.astype(np.float32))

        if idx % 150 == 0 or idx == len(df_ddi):
            print(f"[Phase 4 DDI] Evaluated {idx}/{len(df_ddi)} originals...", flush=True)

    df_pred = pd.DataFrame(pred_rows)
    df_pred.to_csv(OUT_DIR / "ddi_predictions.csv", index=False)
    np.savez_compressed(
        OUT_DIR / "ddi_embeddings.npz",
        image_ids=df_pred["image_id"].values,
        embeddings=np.stack(embs_list, axis=0),
    )

    # 4. Overall External Metrics (n=656)
    y_tri = df_pred["true_triage"].map(TRIAGE_TO_IDX).values
    p_tri = df_pred["pred_triage"].map(TRIAGE_TO_IDX).values
    y_mal = (y_tri == TRIAGE_TO_IDX["malignant"]).astype(int)
    p_mal = df_pred["prob_malignant"].values
    tri_probs = df_pred[[f"prob_{z}" for z in TRIAGE_CLASSES]].values
    z_g0 = df_pred["triage_zone_g0"].values
    z_none = df_pred["triage_zone_no_anamnesis"].values

    mel_m = (df_pred["true_subtype"] == "mel").values
    mal_m = (df_pred["true_triage"] == "malignant").values
    ben_m = (df_pred["true_triage"] == "benign").values

    print("[Phase 4 DDI] Computing 2,000-iter Bootstrap CIs...", flush=True)
    overall_boot = bootstrap_ci_binary(y_mal, p_mal, n_boot=2000, seed=42)
    cal_tri = compute_ece_and_bins(tri_probs, y_tri, n_bins=10)

    # 5. Mapped 6-class subset (n=341)
    df_map = df_pred[df_pred["is_mapped_6class"]].reset_index(drop=True)
    y_sub_m = df_map["true_subtype"].map(SUBTYPE_TO_IDX).values
    p_sub_m = df_map["pred_subtype"].map(SUBTYPE_TO_IDX).values
    sub_probs_m = df_map[[f"prob_{c}" for c in SUBTYPE_CLASSES]].values
    y_mal_map = (df_map["true_triage"] == "malignant").astype(int).values
    prec, rec, f1c, sup = precision_recall_fscore_support(y_sub_m, p_sub_m, labels=list(range(6)), zero_division=0)
    per_class_mapped = {}
    for i, c in enumerate(SUBTYPE_CLASSES):
        yb = (y_sub_m == i).astype(int)
        per_class_mapped[c] = {
            "support": int(sup[i]),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1c[i]), 4),
            "ovr_roc_auc": round(float(roc_auc_score(yb, sub_probs_m[:, i])), 4) if len(np.unique(yb)) == 2 else None,
        }
    mapped_boot = bootstrap_ci_binary(y_mal_map, df_map["prob_malignant"].values, n_boot=2000, seed=42)

    # 6. Unmapped / Open-World OOD subset (n=315)
    df_ood = df_pred[~df_pred["is_mapped_6class"]].reset_index(drop=True)
    y_mal_ood = (df_ood["true_triage"] == "malignant").astype(int).values
    ood_boot = bootstrap_ci_binary(y_mal_ood, df_ood["prob_malignant"].values, n_boot=2000, seed=42)
    ood_mal_m = (df_ood["true_triage"] == "malignant").values
    ood_ben_m = (df_ood["true_triage"] == "benign").values
    ood_z_g0 = df_ood["triage_zone_g0"].values

    # OOD separation (Unmapped=1 vs Mapped=0) using 1920D -kNN similarity and Entropy
    is_unmapped_bin = (~df_pred["is_mapped_6class"]).astype(int).values
    ood_sep_knn_auc = round(float(roc_auc_score(is_unmapped_bin, -df_pred["knn_max_cos_sim"].values)), 4)
    ood_sep_ent_auc = round(float(roc_auc_score(is_unmapped_bin, df_pred["tri_entropy"].values)), 4)

    # Top unmapped malignant diseases breakdown
    unmapped_mal_df = df_ood[df_ood["true_triage"] == "malignant"]
    unmapped_mal_diseases = {}
    for dis, grp in unmapped_mal_df.groupby("disease"):
        unmapped_mal_diseases[str(dis)] = {
            "n": int(len(grp)),
            "red": int((grp["triage_zone_g0"] == "red").sum()),
            "yellow": int((grp["triage_zone_g0"] == "yellow").sum()),
            "green_g0": int((grp["triage_zone_g0"] == "green").sum()),
            "mean_p_mal": round(float(grp["prob_malignant"].mean()), 3),
        }

    # 7. Fitzpatrick Skin Phototype Stratification (FST I-II / III-IV / V-VI)
    by_fst: Dict[str, Any] = {}
    for st_code in [12, 34, 56]:
        label = FST_LABELS[st_code]
        gdf = df_pred[df_pred["skin_tone"] == st_code].reset_index(drop=True)
        ym = (gdf["true_triage"] == "malignant").astype(int).values
        pm = gdf["prob_malignant"].values
        zg = gdf["triage_zone_g0"].values
        mg = ym == 1
        bg = (gdf["true_triage"] == "benign").values
        melg = (gdf["true_subtype"] == "mel").values
        bci = bootstrap_ci_binary(ym, pm, n_boot=2000, seed=42)

        gmap = gdf[gdf["is_mapped_6class"]]
        sub_f1_m = round(
            float(
                f1_score(
                    gmap["true_subtype"].map(SUBTYPE_TO_IDX).values,
                    gmap["pred_subtype"].map(SUBTYPE_TO_IDX).values,
                    labels=sorted(set(gmap["true_subtype"].map(SUBTYPE_TO_IDX).tolist())),
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        )
        by_fst[label] = {
            "n_total": int(len(gdf)),
            "n_malignant": int(np.sum(mg)),
            "n_melanoma": int(np.sum(melg)),
            "n_benign": int(np.sum(bg)),
            "n_mapped_6class": int(len(gmap)),
            "triage_roc_auc": round(float(roc_auc_score(ym, pm)), 4),
            "triage_roc_auc_ci95": [bci["roc_auc"]["ci95_low"], bci["roc_auc"]["ci95_high"]],
            "triage_pr_auc": round(float(average_precision_score(ym, pm)), 4),
            "brier_malignant": round(float(brier_score_loss(ym, pm)), 4),
            "mapped_subtype_macro_f1": sub_f1_m,
            "malignant_red_recall": _rate_dict(mg, zg == "red"),
            "malignant_non_green_recall_g0": _rate_dict(mg, zg != "green"),
            "malignant_green_frr_g0": _rate_dict(mg, zg == "green"),
            "melanoma_red_recall": _rate_dict(melg, zg == "red"),
            "benign_non_red_spec": _rate_dict(bg, zg != "red"),
            "benign_green_rate_g0": _rate_dict(bg, zg == "green"),
            "mean_ita_degrees": round(float(gdf["ita_degrees"].mean()), 2),
        }

    # Risk-Coverage on Binary Malignant error (at frozen tau=0.35)
    bin_err = ((p_mal >= 0.35).astype(int) != y_mal).astype(int)
    risk_cov = {
        "triage_msp": compute_risk_coverage(bin_err, df_pred["tri_max_prob"].values),
        "triage_neg_entropy": compute_risk_coverage(bin_err, -df_pred["tri_entropy"].values),
        "triage_msp_plus_knn": compute_risk_coverage(
            bin_err, 0.7 * df_pred["tri_max_prob"].values + 0.3 * df_pred["knn_max_cos_sim"].values
        ),
    }

    summary = {
        "phase": "Phase 4 (Part 2) — Stanford DDI External Blind Stress-Test",
        "bundle_version": predictor.manifest.get("version"),
        "onnx_sha256": predictor.manifest.get("onnx_sha256"),
        "leakage_audit": leakage_audit,
        "overall_all_656": {
            "n_samples": int(len(df_pred)),
            "triage_roc_auc": round(float(roc_auc_score(y_mal, p_mal)), 4),
            "triage_roc_auc_ci95": [overall_boot["roc_auc"]["ci95_low"], overall_boot["roc_auc"]["ci95_high"]],
            "triage_pr_auc": round(float(average_precision_score(y_mal, p_mal)), 4),
            "triage_pr_auc_ci95": [overall_boot["pr_auc"]["ci95_low"], overall_boot["pr_auc"]["ci95_high"]],
            "triage_macro_f1_3class": round(float(f1_score(y_tri, p_tri, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
            "brier_malignant": round(float(brier_score_loss(y_mal, p_mal)), 4),
            "ece_triage": cal_tri["ece"],
        },
        "clinical_triage_g0": {
            "melanoma_red_recall": _rate_dict(mel_m, z_g0 == "red"),
            "melanoma_non_green_recall": _rate_dict(mel_m, z_g0 != "green"),
            "melanoma_green_frr": _rate_dict(mel_m, z_g0 == "green"),
            "malignant_red_recall": _rate_dict(mal_m, z_g0 == "red"),
            "malignant_non_green_recall": _rate_dict(mal_m, z_g0 != "green"),
            "malignant_green_frr": _rate_dict(mal_m, z_g0 == "green"),
            "benign_non_red_spec": _rate_dict(ben_m, z_g0 != "red"),
            "benign_green_rate": _rate_dict(ben_m, z_g0 == "green"),
            "zone_distribution_g0": {z: int(np.sum(z_g0 == z)) for z in ["red", "yellow", "green"]},
            "zone_distribution_no_anamnesis": {z: int(np.sum(z_none == z)) for z in ["red", "yellow", "green"]},
        },
        "mapped_6class_subset_341": {
            "n_samples": int(len(df_map)),
            "subtype_macro_f1": round(float(f1_score(y_sub_m, p_sub_m, labels=list(range(6)), average="macro", zero_division=0)), 4),
            "subtype_balanced_acc": round(float(balanced_accuracy_score(y_sub_m, p_sub_m)), 4),
            "triage_roc_auc": round(float(roc_auc_score(y_mal_map, df_map["prob_malignant"].values)), 4),
            "triage_roc_auc_ci95": [mapped_boot["roc_auc"]["ci95_low"], mapped_boot["roc_auc"]["ci95_high"]],
            "per_class": per_class_mapped,
            "confusion_matrix_6class": confusion_matrix(y_sub_m, p_sub_m, labels=list(range(6))).tolist(),
        },
        "unmapped_ood_subset_315": {
            "n_samples": int(len(df_ood)),
            "n_malignant": int(np.sum(ood_mal_m)),
            "n_benign": int(np.sum(ood_ben_m)),
            "triage_roc_auc": round(float(roc_auc_score(y_mal_ood, df_ood["prob_malignant"].values)), 4),
            "triage_roc_auc_ci95": [ood_boot["roc_auc"]["ci95_low"], ood_boot["roc_auc"]["ci95_high"]],
            "malignant_red_recall": _rate_dict(ood_mal_m, ood_z_g0 == "red"),
            "malignant_non_green_recall_g0": _rate_dict(ood_mal_m, ood_z_g0 != "green"),
            "malignant_green_frr_g0": _rate_dict(ood_mal_m, ood_z_g0 == "green"),
            "benign_non_red_spec": _rate_dict(ood_ben_m, ood_z_g0 != "red"),
            "ood_separation_knn_auroc": ood_sep_knn_auc,
            "ood_separation_entropy_auroc": ood_sep_ent_auc,
            "mapped_mean_knn_sim": round(float(df_map["knn_max_cos_sim"].mean()), 4),
            "unmapped_mean_knn_sim": round(float(df_ood["knn_max_cos_sim"].mean()), 4),
            "unmapped_malignant_by_disease": unmapped_mal_diseases,
        },
        "by_fitzpatrick_skin_tone": by_fst,
        "fst_disparity_gap_12_minus_56": {
            "delta_triage_roc_auc_pp": round(
                (by_fst["FST I-II (Light)"]["triage_roc_auc"] - by_fst["FST V-VI (Dark)"]["triage_roc_auc"]) * 100.0, 2
            ),
            "delta_mal_red_recall_pp": round(
                (by_fst["FST I-II (Light)"]["malignant_red_recall"]["rate"] - by_fst["FST V-VI (Dark)"]["malignant_red_recall"]["rate"]) * 100.0, 2
            ),
            "delta_ben_spec_pp": round(
                (by_fst["FST I-II (Light)"]["benign_non_red_spec"]["rate"] - by_fst["FST V-VI (Dark)"]["benign_non_red_spec"]["rate"]) * 100.0, 2
            ),
        },
        "calibration_triage": cal_tri,
        "dca": compute_dca(y_mal, p_mal),
        "risk_coverage": risk_cov,
        "quality_and_latency": {
            "validator_pass_count": int(df_pred["validator_is_valid"].sum()),
            "validator_reject_count": int((~df_pred["validator_is_valid"]).sum()),
            "ood_non_skin_count": int(df_pred["ood_non_skin"].sum()),
            "onnx_cpu_latency_mean_ms": round(float(df_pred["onnx_latency_ms"].mean()), 2),
            "onnx_cpu_latency_p95_ms": round(float(np.percentile(df_pred["onnx_latency_ms"], 95)), 2),
        },
        "elapsed_sec": round(time.time() - t0_all, 2),
    }

    with open(OUT_DIR / "phase4_external_ddi_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    ov = summary["overall_all_656"]
    ct = summary["clinical_triage_g0"]
    mp = summary["mapped_6class_subset_341"]
    uo = summary["unmapped_ood_subset_315"]
    print("\n=== PHASE 4 (PART 2): STANFORD DDI (n=656) EXTERNAL BLIND STRESS-TEST ===", flush=True)
    print(f"  All 656 Triage ROC-AUC  : {ov['triage_roc_auc']:.4f} (95% CI: {ov['triage_roc_auc_ci95']})", flush=True)
    print(f"  All 656 Triage PR-AUC   : {ov['triage_pr_auc']:.4f} (95% CI: {ov['triage_pr_auc_ci95']})", flush=True)
    print(f"  Mapped 341 Sub Macro-F1 : {mp['subtype_macro_f1']:.4f} | Triage AUC={mp['triage_roc_auc']:.4f}", flush=True)
    print(f"  Unmapped 315 OOD AUC    : {uo['triage_roc_auc']:.4f} | OOD Mal Red Rec={uo['malignant_red_recall']['k']}/{uo['malignant_red_recall']['n']} ({uo['malignant_red_recall']['rate']*100:.1f}%)", flush=True)
    print(f"  Melanoma Red Recall (21): {ct['melanoma_red_recall']['k']}/{ct['melanoma_red_recall']['n']} ({ct['melanoma_red_recall']['rate']*100:.1f}%) | Non-Green={ct['melanoma_non_green_recall']['k']}/{ct['melanoma_non_green_recall']['n']}", flush=True)
    print(f"  Malignant Red Recall    : {ct['malignant_red_recall']['k']}/{ct['malignant_red_recall']['n']} ({ct['malignant_red_recall']['rate']*100:.1f}%) | FRR(G=0)={ct['malignant_green_frr']['k']}/{ct['malignant_green_frr']['n']} ({ct['malignant_green_frr']['rate']*100:.1f}%)", flush=True)
    print(f"  Benign Non-Red Spec     : {ct['benign_non_red_spec']['k']}/{ct['benign_non_red_spec']['n']} ({ct['benign_non_red_spec']['rate']*100:.1f}%)", flush=True)
    print("  By Fitzpatrick Skin Tone:", flush=True)
    for k, v in by_fst.items():
        print(f"    {k:22s}: AUC={v['triage_roc_auc']:.4f} {v['triage_roc_auc_ci95']} | MalRed={v['malignant_red_recall']['rate']*100:.1f}% | BenSpec={v['benign_non_red_spec']['rate']*100:.1f}%", flush=True)
    print(f"  Elapsed: {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
