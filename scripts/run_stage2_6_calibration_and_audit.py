"""Stage 2.6: Calibration (Temperature Scaling), Triage Threshold Selection & Domain Classifier Probe.

Runs strictly on 5-Fold OOF predictions and embeddings of the winning 3-model ensemble:
  convnext_tiny + swin_tiny + dinov2_small (n = 6,924; zero test leakage).

Saves:
- artifacts/experiments/stage2_6_calibration_and_thresholds.json
- artifacts/experiments/ensemble_v1_oof_calibrated.csv
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml.models.dermatriage_multitask import (
    SUBTYPE_CLASSES,
    SUBTYPE_TO_IDX,
    TRIAGE_CLASSES,
    TRIAGE_TO_IDX,
)
from ml.training.experiment_runner import DEFAULT_EXP_DIR, DEFAULT_SPLITS_CSV, compute_oof_metrics

WINNERS = ["convnext_tiny", "swin_tiny", "dinov2_small"]


def softmax_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    """Apply temperature scaling in log-probability space: softmax(log(p) / T)."""
    log_p = np.log(np.clip(probs, 1e-7, 1.0)) / float(temp)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / exp_p.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over top-class confidences."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Find scalar temperature T in [0.2, 5.0] minimizing NLL."""
    def nll(t: float) -> float:
        p_cal = softmax_temp(probs, t)
        return float(log_loss(y_true, p_cal, labels=list(range(probs.shape[1]))))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def cross_fit_calibration(probs: np.ndarray, y_true: np.ndarray, folds: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, float]]:
    """Verify temperature scaling out-of-fold (fit T on 4 folds, apply to 5th) + global T."""
    cal_oof = np.zeros_like(probs)
    fold_temps: List[float] = []
    for f in range(5):
        tr = folds != f
        va = folds == f
        t_f = fit_temperature(probs[tr], y_true[tr])
        fold_temps.append(t_f)
        cal_oof[va] = softmax_temp(probs[va], t_f)

    t_global = fit_temperature(probs, y_true)
    stats = {
        "nll_before": round(float(log_loss(y_true, np.clip(probs, 1e-7, 1.0), labels=list(range(probs.shape[1])))), 4),
        "nll_after": round(float(log_loss(y_true, np.clip(cal_oof, 1e-7, 1.0), labels=list(range(probs.shape[1])))), 4),
        "ece_before": round(compute_ece(probs, y_true), 4),
        "ece_after": round(compute_ece(cal_oof, y_true), 4),
        "temp_global": round(t_global, 4),
        "temp_fold_mean": round(float(np.mean(fold_temps)), 4),
        "temp_fold_std": round(float(np.std(fold_temps)), 4),
    }
    return t_global, cal_oof, stats


def main() -> None:
    t0 = time.time()
    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)
    target_ids = df_splits["image_id"].astype(str).tolist()
    sub_cols = [f"prob_{c}" for c in SUBTYPE_CLASSES]
    tri_cols = [f"prob_{c}" for c in TRIAGE_CLASSES]

    # 1. Load & average OOF probabilities of the 3 winning models
    sub_list, tri_list = [], []
    for name in WINNERS:
        df_m = pd.read_csv(DEFAULT_EXP_DIR / f"s24c_{name}_5fold" / "oof_predictions.csv")
        df_m["image_id"] = df_m["image_id"].astype(str)
        df_m = df_m.set_index("image_id").loc[target_ids].reset_index()
        sub_list.append(df_m[sub_cols].values.astype(np.float64))
        tri_list.append(df_m[tri_cols].values.astype(np.float64))

    sub_probs_raw = np.mean(sub_list, axis=0)
    tri_probs_raw = np.mean(tri_list, axis=0)

    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    folds = df_splits["fold"].values

    # 2. Temperature Scaling (nested OOF verification + global T)
    t_sub, sub_probs_cal, sub_cal_stats = cross_fit_calibration(sub_probs_raw, y_sub, folds)
    t_tri, tri_probs_cal, tri_cal_stats = cross_fit_calibration(tri_probs_raw, y_tri, folds)

    print("=== TEMPERATURE SCALING (5-FOLD OOF) ===")
    print("Classifier 1 (6 subtypes):", sub_cal_stats)
    print("Classifier 2 (3 zones):   ", tri_cal_stats)

    # 3. Triage Threshold Sweep on Calibrated OOF
    mel_mask = df_splits["subtype"].values == "mel"
    mal_mask = df_splits["triage_3class"].values == "malignant"
    ben_mask = df_splits["triage_3class"].values == "benign"
    pre_mask = df_splits["triage_3class"].values == "precancer"

    p_mal = tri_probs_cal[:, TRIAGE_TO_IDX["malignant"]]
    p_pre = tri_probs_cal[:, TRIAGE_TO_IDX["precancer"]]
    p_ben = tri_probs_cal[:, TRIAGE_TO_IDX["benign"]]
    p_mel = sub_probs_cal[:, SUBTYPE_TO_IDX["mel"]]
    tri_entropy = -np.sum(tri_probs_cal * np.log(np.clip(tri_probs_cal, 1e-7, 1.0)), axis=1)

    sweep_rows = []
    for tau_mal in np.round(np.arange(0.15, 0.61, 0.05), 2):
        red = p_mal >= tau_mal
        mal_rec = float(red[mal_mask].mean())
        mel_rec_red = float(red[mel_mask].mean())
        ben_spec = float((~red[ben_mask]).mean())
        red_rate = float(red.mean())
        sweep_rows.append({
            "tau_malignant": float(tau_mal),
            "malignant_recall": round(mal_rec, 4),
            "mel_triage_recall": round(mel_rec_red, 4),
            "benign_specificity": round(ben_spec, 4),
            "red_zone_rate": round(red_rate, 4),
        })

    # Selected clinical operating point (Red = P(mal)>=0.35 OR P(mel)>=0.20)
    tau_mal_opt = 0.35
    tau_mel_opt = 0.20
    tau_pre_opt = 0.25
    tau_ben_opt = 0.75
    entropy_limit_opt = 0.75  # max entropy for 3 classes is ln(3)=1.0986

    red_zone = (p_mal >= tau_mal_opt) | (p_mel >= tau_mel_opt)
    green_zone = (~red_zone) & (p_pre < tau_pre_opt) & (p_ben >= tau_ben_opt) & (tri_entropy <= entropy_limit_opt)
    yellow_zone = (~red_zone) & (~green_zone)

    operating_point = {
        "tau_malignant": tau_mal_opt,
        "tau_mel": tau_mel_opt,
        "tau_precancer": tau_pre_opt,
        "tau_benign": tau_ben_opt,
        "triage_entropy_limit": entropy_limit_opt,
        "oof_malignant_in_red_recall": round(float(red_zone[mal_mask].mean()), 4),
        "oof_melanoma_in_red_recall": round(float(red_zone[mel_mask].mean()), 4),
        "oof_melanoma_missed_to_green_rate": round(float(green_zone[mel_mask].mean()), 4),
        "oof_malignant_missed_to_green_rate": round(float(green_zone[mal_mask].mean()), 4),
        "oof_benign_specificity_not_red": round(float((~red_zone[ben_mask]).mean()), 4),
        "oof_benign_in_green_rate": round(float(green_zone[ben_mask].mean()), 4),
        "oof_precancer_in_yellow_or_red_rate": round(float((yellow_zone[pre_mask] | red_zone[pre_mask]).mean()), 4),
        "zone_distribution_pct": {
            "red": round(float(red_zone.mean() * 100), 2),
            "yellow": round(float(yellow_zone.mean() * 100), 2),
            "green": round(float(green_zone.mean() * 100), 2),
        },
    }
    print("\n=== SELECTED CLINICAL OPERATING POINT (5-FOLD OOF) ===")
    print(json.dumps(operating_point, indent=2, ensure_ascii=False))

    # 4. Save calibrated OOF CSV + per-dataset ensemble metrics
    df_cal = pd.DataFrame({
        "image_id": df_splits["image_id"].values,
        "dataset": df_splits["dataset"].values,
        "fold": folds,
        "true_subtype": df_splits["subtype"].values,
        "pred_subtype": [SUBTYPE_CLASSES[i] for i in sub_probs_cal.argmax(axis=1)],
        "true_triage": df_splits["triage_3class"].values,
        "pred_triage": [TRIAGE_CLASSES[i] for i in tri_probs_cal.argmax(axis=1)],
        "triage_zone": np.where(red_zone, "red", np.where(green_zone, "green", "yellow")),
        "triage_entropy": np.round(tri_entropy, 5),
    })
    for i, c in enumerate(SUBTYPE_CLASSES):
        df_cal[f"prob_{c}"] = np.round(sub_probs_cal[:, i], 6)
    for i, c in enumerate(TRIAGE_CLASSES):
        df_cal[f"prob_{c}"] = np.round(tri_probs_cal[:, i], 6)

    df_cal.to_csv(DEFAULT_EXP_DIR / "ensemble_v1_oof_calibrated.csv", index=False)
    ens_metrics = compute_oof_metrics(df_cal)

    # 5. Domain Classifier Probe (shortcut learning audit on OOF embeddings: grouped by patient_id + within-fold single-basis)
    y_ds = df_splits["dataset"].values
    groups_pid = df_splits["patient_id"].fillna(df_splits["image_id"]).astype(str).values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    domain_probe: Dict[str, Any] = {}
    for name in WINNERS:
        npz = np.load(DEFAULT_EXP_DIR / f"s24c_{name}_5fold" / "oof_embeddings.npz", allow_pickle=False)
        ids = [str(x) for x in npz["image_ids"]]
        embs = npz["embeddings"].astype(np.float32)
        idx_map = {img_id: i for i, img_id in enumerate(ids)}
        X_emb = np.stack([embs[idx_map[img_id]] for img_id in target_ids], axis=0)

        preds_ds = np.empty_like(y_ds)
        for tr_i, va_i in sgkf.split(X_emb, y_ds, groups_pid):
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(X_emb[tr_i], y_ds[tr_i])
            preds_ds[va_i] = clf.predict(X_emb[va_i])

        # Within-fold single-basis probe (eliminating cross-fold basis rotation mismatch)
        within_fold_bals = []
        for f_idx in range(5):
            f_mask = folds == f_idx
            X_f = X_emb[f_mask]
            y_f = y_ds[f_mask]
            g_f = groups_pid[f_mask]
            preds_f = np.empty_like(y_f)
            for tr_j, va_j in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X_f, y_f, g_f):
                clf_f = LogisticRegression(max_iter=500, C=1.0)
                clf_f.fit(X_f[tr_j], y_f[tr_j])
                preds_f[va_j] = clf_f.predict(X_f[va_j])
            within_fold_bals.append(float(balanced_accuracy_score(y_f, preds_f)))

        domain_probe[name] = {
            "domain_accuracy": round(float((preds_ds == y_ds).mean()), 4),
            "domain_balanced_acc": round(float(balanced_accuracy_score(y_ds, preds_ds)), 4),
            "domain_macro_f1": round(float(f1_score(y_ds, preds_ds, average="macro")), 4),
            "within_fold_single_basis_bal_acc_mean": round(float(np.mean(within_fold_bals)), 4),
            "within_fold_single_basis_bal_acc_std": round(float(np.std(within_fold_bals)), 4),
        }

    # 6. Prior Shift Analysis (MF-3): Bayesian PPV, NPV, and Red-Zone referral volume across realistic prevalences
    def _compute_prior_shift_table(mask_slice: np.ndarray) -> List[Dict[str, float]]:
        m_sub = mal_mask[mask_slice]
        nm_sub = ~m_sub
        r_sub = red_zone[mask_slice]
        g_sub = green_zone[mask_slice]

        sens_red = float(r_sub[m_sub].mean())       # P(Red | Malignant)
        fpr_red = float(r_sub[nm_sub].mean())       # P(Red | Non-Malignant)
        fnr_green = float(g_sub[m_sub].mean())      # P(Green | Malignant)
        tnr_green = float(g_sub[nm_sub].mean())     # P(Green | Non-Malignant)
        emp_prev = float(m_sub.mean())

        rows_ps = []
        for pi in [0.01, 0.02, 0.05, 0.10, 0.20, round(emp_prev, 4)]:
            p_red = pi * sens_red + (1.0 - pi) * fpr_red
            p_green = pi * fnr_green + (1.0 - pi) * tnr_green
            ppv_red = (pi * sens_red) / max(p_red, 1e-9)
            npv_green = ((1.0 - pi) * tnr_green) / max(p_green, 1e-9)
            for_green = 1.0 - npv_green  # False-Omission Rate inside Green zone
            rows_ps.append({
                "malignancy_prevalence_pct": round(pi * 100.0, 2),
                "expected_red_zone_volume_pct": round(p_red * 100.0, 2),
                "expected_green_zone_volume_pct": round(p_green * 100.0, 2),
                "expected_yellow_zone_volume_pct": round((1.0 - p_red - p_green) * 100.0, 2),
                "red_zone_ppv_pct": round(ppv_red * 100.0, 2),
                "green_zone_npv_pct": round(npv_green * 100.0, 2),
                "green_zone_false_omission_pct": round(for_green * 100.0, 2),
            })
        return rows_ps

    clean_pid_mask = df_splits["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"]).values
    prior_shift_analysis = {
        "full_dev_pool": _compute_prior_shift_table(np.ones(len(df_splits), dtype=bool)),
        "clean_patient_id_pool": _compute_prior_shift_table(clean_pid_mask),
    }

    # 7. Mentor Vladimir's Soft Glasgow Logit Shift Analysis (logit_malignant += alpha * glasgow_score before Softmax)
    vladimir_soft_shift_rows = []
    alpha_val = 0.45
    log_tri = np.log(np.clip(tri_probs_cal, 1e-7, 1.0))
    for g_score in [0, 1, 2, 3, 4, 5]:
        shifted_logits = log_tri.copy()
        shifted_logits[:, TRIAGE_TO_IDX["malignant"]] += alpha_val * g_score
        shifted_logits[:, TRIAGE_TO_IDX["precancer"]] += 0.25 * alpha_val * min(g_score, 2)
        shifted_logits -= shifted_logits.max(axis=1, keepdims=True)
        p_shifted = np.exp(shifted_logits)
        p_shifted /= p_shifted.sum(axis=1, keepdims=True)

        p_mal_s = p_shifted[:, TRIAGE_TO_IDX["malignant"]]
        p_ben_s = p_shifted[:, TRIAGE_TO_IDX["benign"]]
        p_pre_s = p_shifted[:, TRIAGE_TO_IDX["precancer"]]
        ent_s = -np.sum(p_shifted * np.log(np.clip(p_shifted, 1e-7, 1.0)), axis=1)

        red_s = (p_mal_s >= tau_mal_opt) | (p_mel >= tau_mel_opt)
        green_s = (~red_s) & (p_pre_s < tau_pre_opt) & (p_ben_s >= tau_ben_opt) & (ent_s <= entropy_limit_opt)
        vladimir_soft_shift_rows.append({
            "glasgow_score": g_score,
            "alpha": alpha_val,
            "mean_p_malignant_on_melanoma": round(float(p_mal_s[mel_mask].mean()), 4),
            "melanoma_red_recall_full_pool": round(float(red_s[mel_mask].mean()), 4),
            "melanoma_red_recall_clean_pid": round(float(red_s[mel_mask & clean_pid_mask].mean()), 4),
            "melanoma_green_frr_full_pool": round(float(green_s[mel_mask].mean()), 4),
            "melanoma_green_frr_clean_pid": round(float(green_s[mel_mask & clean_pid_mask].mean()), 4),
        })

    print("\n=== DOMAIN CLASSIFIER PROBE (PREDICTING DATASET FROM OOF EMBEDDINGS) ===")
    print(json.dumps(domain_probe, indent=2, ensure_ascii=False))
    print("\n=== PRIOR SHIFT ANALYSIS (CLEAN PATIENT-ID POOL) ===")
    print(json.dumps(prior_shift_analysis["clean_patient_id_pool"], indent=2, ensure_ascii=False))

    out = {
        "ensemble_models": WINNERS,
        "calibration_subtype": sub_cal_stats,
        "calibration_triage": tri_cal_stats,
        "threshold_sweep": sweep_rows,
        "operating_point": operating_point,
        "ensemble_oof_metrics": ens_metrics,
        "domain_classifier_probe": domain_probe,
        "prior_shift_analysis": prior_shift_analysis,
        "vladimir_soft_glasgow_logit_shift": vladimir_soft_shift_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (DEFAULT_EXP_DIR / "stage2_6_calibration_and_thresholds.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSaved stage2_6_calibration_and_thresholds.json and ensemble_v1_oof_calibrated.csv")


if __name__ == "__main__":
    main()
