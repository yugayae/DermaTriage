"""Stage 3.5c: Methodology Hardening — Nested ECE, Mondrian Conformal & CRC,
Decision-Curve Analysis, ReliabilityController Risk-Coverage, Honest Auto-Crop
Baselines, and Symptom-Guided Logit Sensitivity Analysis.

Strictly uses Dev Pool 5-fold OOF artifacts and the n=240 Dev Pool distant-shot
cohort (zero test leakage; Internal Test 367, Stanford DDI 656, and model.onnx
remain untouched).

Outputs saved to artifacts/experiments/methodology_hardening_08e/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.anomaly.patch_localizer import PatchCoreCoresetMemoryBank, TwoStagePatchLocalizer
from ml.models.dermatriage_multitask import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUBTYPE_CLASSES,
    SUBTYPE_TO_IDX,
    TRIAGE_CLASSES,
    TRIAGE_TO_IDX,
    DermaTriageMultiTaskNet,
)
from ml.training.experiment_runner import DEFAULT_EXP_DIR, DEFAULT_SPLITS_CSV, PROJECT_ROOT
from scripts.export_phase3_onnx_and_knn import ENSEMBLE_SPECS, FULL_DEV_CKPT_DIR, DermaTriageEnsembleONNX, compute_median_best_epoch
from scripts.run_stage3_5_patch_localization_and_anomaly import (
    build_normal_skin_patch_bank_from_dev,
    simulate_distant_wide_shot,
)

OUT_DIR = DEFAULT_EXP_DIR / "methodology_hardening_08e"
FIG_DIR = OUT_DIR / "figures"
WINNERS = ["convnext_tiny", "swin_tiny", "dinov2_small"]

MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})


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
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T minimizing negative log-likelihood."""
    labels = list(range(probs.shape[1]))

    def nll(t: float) -> float:
        return float(log_loss(y_true, softmax_temp(probs, t), labels=labels))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def compute_image_ita_groups(df_splits: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Compute image-level proxy ITA° from mean sRGB stats and assign dermatological tone bins."""
    rgb = df_splits[["mean_r", "mean_g", "mean_b"]].values.astype(np.float32).reshape(-1, 1, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    l_star = lab[:, 0]
    b_star = lab[:, 2]
    b_safe = np.where(np.abs(b_star) >= 1.0, b_star, np.where(b_star >= 0.0, 1.0, -1.0))
    ita_deg = np.arctan2(l_star - 50.0, b_safe) * (180.0 / np.pi)
    groups = np.where(
        ita_deg > 41.0,
        "Light (>41°)",
        np.where(
            ita_deg > 28.0,
            "Intermediate (28°..41°)",
            np.where(ita_deg > 10.0, "Tan (10°..28°)", "Brown/Dark (≤10°)"),
        ),
    )
    return ita_deg, groups


# ---------------------------------------------------------------------------
# 1. Nested 5-Fold ECE Verification
# ---------------------------------------------------------------------------
def run_nested_ece_verification(df_splits: pd.DataFrame) -> Dict[str, Any]:
    """Strictly verify Temperature Scaling out-of-fold (per-fold + pooled)."""
    target_ids = df_splits["image_id"].astype(str).tolist()
    sub_cols = [f"prob_{c}" for c in SUBTYPE_CLASSES]
    tri_cols = [f"prob_{c}" for c in TRIAGE_CLASSES]

    sub_list, tri_list = [], []
    for name in WINNERS:
        df_m = pd.read_csv(DEFAULT_EXP_DIR / f"s24c_{name}_5fold" / "oof_predictions.csv")
        df_m["image_id"] = df_m["image_id"].astype(str)
        df_m = df_m.set_index("image_id").loc[target_ids].reset_index()
        sub_list.append(df_m[sub_cols].values.astype(np.float64))
        tri_list.append(df_m[tri_cols].values.astype(np.float64))

    sub_raw = np.mean(sub_list, axis=0)
    tri_raw = np.mean(tri_list, axis=0)
    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    folds = df_splits["fold"].values

    def _audit_head(probs_raw: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        cal_oof = np.zeros_like(probs_raw)
        fold_rows = []
        for f in range(5):
            tr = folds != f
            va = folds == f
            t_f = fit_temperature(probs_raw[tr], y[tr])
            p_va_cal = softmax_temp(probs_raw[va], t_f)
            cal_oof[va] = p_va_cal
            fold_rows.append({
                "fold": int(f),
                "n_val": int(va.sum()),
                "fitted_temp": round(t_f, 4),
                "ece_before": round(compute_ece(probs_raw[va], y[va]), 4),
                "ece_after": round(compute_ece(p_va_cal, y[va]), 4),
                "nll_before": round(float(log_loss(y[va], np.clip(probs_raw[va], 1e-7, 1.0), labels=list(range(probs_raw.shape[1])))), 4),
                "nll_after": round(float(log_loss(y[va], np.clip(p_va_cal, 1e-7, 1.0), labels=list(range(probs_raw.shape[1])))), 4),
            })
        t_global = fit_temperature(probs_raw, y)
        return cal_oof, {
            "pooled_ece_before": round(compute_ece(probs_raw, y), 4),
            "pooled_ece_after_nested": round(compute_ece(cal_oof, y), 4),
            "per_fold_ece_before_mean": round(float(np.mean([r["ece_before"] for r in fold_rows])), 4),
            "per_fold_ece_before_std": round(float(np.std([r["ece_before"] for r in fold_rows])), 4),
            "per_fold_ece_after_mean": round(float(np.mean([r["ece_after"] for r in fold_rows])), 4),
            "per_fold_ece_after_std": round(float(np.std([r["ece_after"] for r in fold_rows])), 4),
            "temp_global": round(t_global, 4),
            "temp_fold_mean": round(float(np.mean([r["fitted_temp"] for r in fold_rows])), 4),
            "temp_fold_std": round(float(np.std([r["fitted_temp"] for r in fold_rows])), 4),
            "per_fold": fold_rows,
        }

    sub_cal_oof, sub_stats = _audit_head(sub_raw, y_sub)
    tri_cal_oof, tri_stats = _audit_head(tri_raw, y_tri)
    return {
        "subtype_nested_ece": sub_stats,
        "triage_nested_ece": tri_stats,
        "_sub_cal_oof": sub_cal_oof,
        "_tri_cal_oof": tri_cal_oof,
    }


# ---------------------------------------------------------------------------
# 2. Marginal vs Mondrian Conformal & Conformal Risk Control (CRC)
# ---------------------------------------------------------------------------
def _conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    n = len(scores)
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / max(n, 1))
    return float(np.quantile(scores, q_level, method="higher"))


def run_conformal_mondrian_and_crc(
    df_splits: pd.DataFrame,
    sub_probs: np.ndarray,
    tri_probs: np.ndarray,
    ita_groups: np.ndarray,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compare Marginal vs Class-Conditional Mondrian 95% Conformal and run 5-Fold CRC."""
    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    folds = df_splits["fold"].values
    n = len(df_splits)

    mal_indices = [SUBTYPE_TO_IDX[c] for c in ("bcc", "scc", "mel")]
    mel_idx = SUBTYPE_TO_IDX["mel"]
    mal_triage_mask = y_tri == TRIAGE_TO_IDX["malignant"]
    ben_triage_mask = y_tri == TRIAGE_TO_IDX["benign"]
    mel_mask = y_sub == mel_idx

    p_mal = tri_probs[:, TRIAGE_TO_IDX["malignant"]]
    p_pre = tri_probs[:, TRIAGE_TO_IDX["precancer"]]
    p_ben = tri_probs[:, TRIAGE_TO_IDX["benign"]]
    p_mel = sub_probs[:, mel_idx]
    tri_entropy = -np.sum(tri_probs * np.log(np.clip(tri_probs, 1e-7, 1.0)), axis=1)

    base_red = (p_mal >= 0.35) | (p_mel >= 0.20)
    base_green_cand = (~base_red) & (p_pre < 0.25) & (p_ben >= 0.75) & (tri_entropy <= 0.75)

    # Nonconformity scores s_i = 1 - p_{y_i}
    scores_all = 1.0 - sub_probs[np.arange(n), y_sub]
    marginal_sets = np.zeros((n, len(SUBTYPE_CLASSES)), dtype=bool)
    mondrian_sets = np.zeros((n, len(SUBTYPE_CLASSES)), dtype=bool)
    q_marginal_folds: List[float] = []
    q_mondrian_folds: List[Dict[str, float]] = []

    for f in range(5):
        tr = folds != f
        va = folds == f
        q_marg = _conformal_quantile(scores_all[tr], alpha=0.05)
        q_marginal_folds.append(q_marg)
        marginal_sets[va] = (1.0 - sub_probs[va]) <= q_marg

        # Ensure non-empty fallback by argmax if all below threshold
        empty_m = ~marginal_sets[va].any(axis=1)
        if empty_m.any():
            va_idx = np.where(va)[0][empty_m]
            marginal_sets[va_idx, sub_probs[va_idx].argmax(axis=1)] = True

        q_cls = {}
        for c_idx, c_name in enumerate(SUBTYPE_CLASSES):
            tr_c = tr & (y_sub == c_idx)
            q_c = _conformal_quantile(scores_all[tr_c], alpha=0.05)
            q_cls[c_name] = round(q_c, 4)
            mondrian_sets[va, c_idx] = (1.0 - sub_probs[va, c_idx]) <= q_c
        empty_mo = ~mondrian_sets[va].any(axis=1)
        if empty_mo.any():
            va_idx = np.where(va)[0][empty_mo]
            mondrian_sets[va_idx, sub_probs[va_idx].argmax(axis=1)] = True
        q_mondrian_folds.append(q_cls)

    def _summarize_conformal(pred_sets: np.ndarray, label: str) -> Dict[str, Any]:
        covered = pred_sets[np.arange(n), y_sub]
        mal_in_set = pred_sets[:, mal_indices].any(axis=1)
        green_gated = base_green_cand & (~mal_in_set)

        per_class = {}
        for c_idx, c_name in enumerate(SUBTYPE_CLASSES):
            m_c = y_sub == c_idx
            per_class[c_name] = {
                "n": int(m_c.sum()),
                "coverage_pct": round(float(covered[m_c].mean() * 100.0), 2),
                "mean_set_size": round(float(pred_sets[m_c].sum(axis=1).mean()), 3),
            }

        per_ita = {}
        for grp in ["Light (>41°)", "Intermediate (28°..41°)", "Tan (10°..28°)", "Brown/Dark (≤10°)"]:
            m_g = ita_groups == grp
            per_ita[grp] = {
                "n": int(m_g.sum()),
                "coverage_pct": round(float(covered[m_g].mean() * 100.0), 2),
                "mel_coverage_pct": round(float(covered[m_g & mel_mask].mean() * 100.0), 2) if (m_g & mel_mask).any() else None,
                "mean_set_size": round(float(pred_sets[m_g].sum(axis=1).mean()), 3),
            }

        return {
            "method": label,
            "marginal_coverage_pct": round(float(covered.mean() * 100.0), 2),
            "mean_set_size": round(float(pred_sets.sum(axis=1).mean()), 3),
            "malignant_green_frr_pct": round(float(green_gated[mal_triage_mask].mean() * 100.0), 2),
            "melanoma_green_frr_pct": round(float(green_gated[mel_mask].mean() * 100.0), 2),
            "green_zone_pct": round(float(green_gated.mean() * 100.0), 2),
            "benign_specificity_not_red_pct": round(float((~base_red[ben_triage_mask]).mean() * 100.0), 2),
            "per_class": per_class,
            "per_ita_group": per_ita,
        }

    marg_summary = _summarize_conformal(marginal_sets, "Marginal 95% Split-Conformal")
    mond_summary = _summarize_conformal(mondrian_sets, "Class-Conditional (Mondrian) 95% Split-Conformal")

    # Conformal Risk Control (Angelopoulos et al.) on 5 folds:
    # Control conditional Green-zone False-Reassurance Rate among Malignant lesions:
    # P(pred_green(lambda) | true_malignant) <= alpha
    # Parameter lambda in [0.50, 0.99] acts as minimum P(benign) required for Green Zone
    # (on top of Marginal conformal malignant gate & standard red/precancer/entropy guards).
    mal_in_marg = marginal_sets[:, mal_indices].any(axis=1)
    lambdas_grid = np.round(np.linspace(0.50, 0.99, 99), 4)
    crc_rows = []
    for alpha_target in [0.05, 0.03, 0.02, 0.01]:
        oof_green_crc = np.zeros(n, dtype=bool)
        selected_lambdas = []
        for f in range(5):
            tr_mal = (folds != f) & mal_triage_mask
            va = folds == f
            n_cal = int(tr_mal.sum())
            chosen_lam = 0.995
            for lam in lambdas_grid:
                tr_green_mal = (
                    (~base_red[tr_mal])
                    & (~mal_in_marg[tr_mal])
                    & (p_pre[tr_mal] < 0.25)
                    & (tri_entropy[tr_mal] <= 0.75)
                    & (p_ben[tr_mal] >= lam)
                )
                r_hat = float(tr_green_mal.mean())
                crc_bound = (n_cal * r_hat + 1.0) / (n_cal + 1.0)
                if crc_bound <= alpha_target:
                    chosen_lam = float(lam)
                    break
            selected_lambdas.append(chosen_lam)
            oof_green_crc[va] = (
                (~base_red[va])
                & (~mal_in_marg[va])
                & (p_pre[va] < 0.25)
                & (tri_entropy[va] <= 0.75)
                & (p_ben[va] >= chosen_lam)
            )
        crc_rows.append({
            "target_alpha_malignant_frr_pct": round(alpha_target * 100.0, 1),
            "selected_lambda_mean": round(float(np.mean(selected_lambdas)), 4),
            "oof_malignant_green_frr_pct": round(float(oof_green_crc[mal_triage_mask].mean() * 100.0), 2),
            "oof_melanoma_green_frr_pct": round(float(oof_green_crc[mel_mask].mean() * 100.0), 2),
            "oof_cohort_false_reassurance_pct": round(float((oof_green_crc & mal_triage_mask).mean() * 100.0), 2),
            "oof_green_zone_pct": round(float(oof_green_crc.mean() * 100.0), 2),
            "oof_benign_in_green_pct": round(float(oof_green_crc[ben_triage_mask].mean() * 100.0), 2),
        })

    # Per-image uncertainty table exported for ReliabilityController
    df_conf = pd.DataFrame({
        "marg_set_size": marginal_sets.sum(axis=1),
        "mond_set_size": mondrian_sets.sum(axis=1),
        "marg_mal_in_set": mal_in_marg.astype(int),
        "mond_mal_in_set": mondrian_sets[:, mal_indices].any(axis=1).astype(int),
    })
    return {
        "q_marginal_mean": round(float(np.mean(q_marginal_folds)), 4),
        "q_mondrian_fold0_sample": q_mondrian_folds[0],
        "baseline_no_conformal_frr_pct": {
            "malignant_green_frr_pct": round(float(base_green_cand[mal_triage_mask].mean() * 100.0), 2),
            "melanoma_green_frr_pct": round(float(base_green_cand[mel_mask].mean() * 100.0), 2),
            "green_zone_pct": round(float(base_green_cand.mean() * 100.0), 2),
        },
        "marginal_95": marg_summary,
        "mondrian_95": mond_summary,
        "conformal_risk_control_5fold": crc_rows,
    }, df_conf


# ---------------------------------------------------------------------------
# 3. Decision-Curve Analysis (DCA) & Prevalence-Aware Prior Shift
# ---------------------------------------------------------------------------
def _bayes_prior_shift(p0: np.ndarray, pi0: float, pi_target: float) -> np.ndarray:
    odds0 = pi0 / max(1.0 - pi0, 1e-9)
    odds_t = pi_target / max(1.0 - pi_target, 1e-9)
    ratio = odds_t / max(odds0, 1e-9)
    num = p0 * ratio
    den = num + (1.0 - p0)
    return num / np.maximum(den, 1e-12)


def run_decision_curve_analysis(df_splits: pd.DataFrame, sub_probs: np.ndarray, tri_probs: np.ndarray) -> Dict[str, Any]:
    """Compute Net Benefit curves across prevalences vs Refer All / Refer None."""
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    mal_mask = y_tri == TRIAGE_TO_IDX["malignant"]
    nm_mask = ~mal_mask
    pi0 = float(mal_mask.mean())

    p_mal = tri_probs[:, TRIAGE_TO_IDX["malignant"]]
    p_mel = sub_probs[:, SUBTYPE_TO_IDX["mel"]]
    p_pre = tri_probs[:, TRIAGE_TO_IDX["precancer"]]
    p_ben = tri_probs[:, TRIAGE_TO_IDX["benign"]]
    tri_ent = -np.sum(tri_probs * np.log(np.clip(tri_probs, 1e-7, 1.0)), axis=1)

    # Canonical DermaTriage Red Zone rule
    red_rule = (p_mal >= 0.35) | (p_mel >= 0.20)
    # Non-green (Red or Yellow referral)
    non_green_rule = red_rule | (p_pre >= 0.25) | (p_ben < 0.75) | (tri_ent > 0.75)

    tpr_red = float(red_rule[mal_mask].mean())
    fpr_red = float(red_rule[nm_mask].mean())

    # Net Benefit curves for Primary Care (pi=3%) and Derm Clinic (pi=25%)
    dca_curves: Dict[str, Any] = {}
    for scenario_name, pi_t, pt_grid in [
        ("primary_care_3pct", 0.03, np.round(np.linspace(0.005, 0.20, 40), 4)),
        ("derm_clinic_25pct", 0.25, np.round(np.linspace(0.02, 0.50, 40), 4)),
    ]:
        p_shifted = _bayes_prior_shift(p_mal, pi0, pi_t)
        rows_c = []
        for pt in pt_grid:
            pred_pos = p_shifted >= pt
            tpr = float(pred_pos[mal_mask].mean())
            fpr = float(pred_pos[nm_mask].mean())
            w = pt / max(1.0 - pt, 1e-9)
            nb_model = tpr * pi_t - fpr * (1.0 - pi_t) * w
            nb_all = pi_t - (1.0 - pi_t) * w
            nb_red_op = tpr_red * pi_t - fpr_red * (1.0 - pi_t) * w
            rows_c.append({
                "pt": float(pt),
                "nb_continuous": round(nb_model, 5),
                "nb_red_operating_point": round(nb_red_op, 5),
                "nb_refer_all": round(nb_all, 5),
                "nb_refer_none": 0.0,
            })
        dca_curves[scenario_name] = rows_c

    # Prevalence-aware deployment summary table evaluated at realistic clinical threshold p_t = max(0.02, pi) or p_t = 0.05
    deployment_table = []
    for pi_t, setting_label, pt_eval in [
        (0.01, "Mobile Self-Check (1%)", 0.02),
        (0.03, "Primary Care (3%)", 0.03),
        (0.05, "High-Risk Primary (5%)", 0.05),
        (0.10, "Teledermatology Triage (10%)", 0.10),
        (0.25, "Dermatology Clinic (25%)", 0.20),
        (0.50, "Oncology Referral (50%)", 0.30),
    ]:
        p_red_vol = pi_t * tpr_red + (1.0 - pi_t) * fpr_red
        ppv = (pi_t * tpr_red) / max(p_red_vol, 1e-9)
        tpr_ng = float(non_green_rule[mal_mask].mean())
        fpr_ng = float(non_green_rule[nm_mask].mean())
        p_green_vol = pi_t * (1.0 - tpr_ng) + (1.0 - pi_t) * (1.0 - fpr_ng)
        npv_green = ((1.0 - pi_t) * (1.0 - fpr_ng)) / max(p_green_vol, 1e-9)

        w = pt_eval / (1.0 - pt_eval)
        nb_derma = tpr_red * pi_t - fpr_red * (1.0 - pi_t) * w
        nb_all = pi_t - (1.0 - pi_t) * w
        deployment_table.append({
            "setting": setting_label,
            "prevalence_pct": round(pi_t * 100.0, 1),
            "threshold_pt_pct": round(pt_eval * 100.0, 1),
            "red_zone_volume_pct": round(p_red_vol * 100.0, 2),
            "red_zone_ppv_pct": round(ppv * 100.0, 2),
            "green_zone_npv_pct": round(npv_green * 100.0, 2),
            "net_benefit_dermatriage": round(nb_derma, 4),
            "net_benefit_refer_all": round(nb_all, 4),
            "delta_nb_vs_refer_all": round(nb_derma - nb_all, 4),
            "unnecessary_referrals_avoided_per_100": round((1.0 - p_red_vol) * 100.0 - (1.0 - pi_t) * 0.0, 1),
        })

    return {
        "dev_pool_malignant_prevalence_pct": round(pi0 * 100.0, 2),
        "red_rule_tpr_pct": round(tpr_red * 100.0, 2),
        "red_rule_fpr_pct": round(fpr_red * 100.0, 2),
        "deployment_table": deployment_table,
        "dca_curves": dca_curves,
    }


# ---------------------------------------------------------------------------
# 4. ReliabilityController Risk-Coverage Analysis (5-Fold OOF, n=6,924)
# ---------------------------------------------------------------------------
def _compute_oof_1920d_ood_scores(df_splits: pd.DataFrame) -> np.ndarray:
    """Compute strictly out-of-fold 1920D top-5 cosine distance against the 4 training folds."""
    target_ids = df_splits["image_id"].astype(str).tolist()
    folds = df_splits["fold"].values
    blocks = []
    for name in WINNERS:
        npz = np.load(DEFAULT_EXP_DIR / f"s24c_{name}_5fold" / "oof_embeddings.npz", allow_pickle=False)
        ids = [str(x) for x in npz["image_ids"]]
        emb = npz["embeddings"].astype(np.float32)
        idx_map = {img_id: i for i, img_id in enumerate(ids)}
        aligned = np.stack([emb[idx_map[img_id]] for img_id in target_ids], axis=0)
        blocks.append(aligned)

    x_1920 = np.concatenate(blocks, axis=1).astype(np.float32)
    norms = np.linalg.norm(x_1920, axis=1, keepdims=True)
    x_1920 = x_1920 / np.maximum(norms, 1e-12)

    ood_dist = np.zeros(len(df_splits), dtype=np.float32)
    for f in range(5):
        tr = folds != f
        va = folds == f
        x_tr = x_1920[tr]
        x_va = x_1920[va]
        # Chunked exact cosine similarity
        va_scores = []
        for start in range(0, len(x_va), 256):
            sim = x_va[start:start + 256] @ x_tr.T
            top5 = np.partition(sim, -5, axis=1)[:, -5:]
            va_scores.append(1.0 - top5.mean(axis=1))
        ood_dist[va] = np.concatenate(va_scores, axis=0)
    return ood_dist


def run_risk_coverage_controller(
    df_splits: pd.DataFrame,
    sub_probs: np.ndarray,
    tri_probs: np.ndarray,
    df_conf: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate 4 selective prediction policies on Risk-Coverage curves (5-Fold OOF)."""
    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    folds = df_splits["fold"].values

    sub_err = (sub_probs.argmax(axis=1) != y_sub).astype(np.float64)
    tri_err = (tri_probs.argmax(axis=1) != y_tri).astype(np.float64)
    mal_mask = y_tri == TRIAGE_TO_IDX["malignant"]

    p_mal = tri_probs[:, TRIAGE_TO_IDX["malignant"]]
    p_mel = sub_probs[:, SUBTYPE_TO_IDX["mel"]]
    p_pre = tri_probs[:, TRIAGE_TO_IDX["precancer"]]
    p_ben = tri_probs[:, TRIAGE_TO_IDX["benign"]]
    tri_ent = -np.sum(tri_probs * np.log(np.clip(tri_probs, 1e-7, 1.0)), axis=1)
    red = (p_mal >= 0.35) | (p_mel >= 0.20)
    green = (~red) & (p_pre < 0.25) & (p_ben >= 0.75) & (tri_ent <= 0.75)
    mal_frr_event = (mal_mask & green).astype(np.float64)

    ood_dist = _compute_oof_1920d_ood_scores(df_splits)
    u_msp = 1.0 - sub_probs.max(axis=1)
    u_tri_msp = 1.0 - tri_probs.max(axis=1)
    u_ent = tri_ent / np.log(3.0)
    u_conf = (df_conf["marg_set_size"].values - 1.0) / 5.0 + 0.35 * df_conf["marg_mal_in_set"].values * (p_ben < 0.85)

    # Fold-wise z-normalization so combination has zero global leakage
    def _fold_z(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            mu, sd = float(arr[tr].mean()), max(float(arr[tr].std()), 1e-6)
            out[va] = (arr[va] - mu) / sd
        return out

    z_msp = _fold_z(0.60 * u_msp + 0.40 * u_tri_msp)
    z_ood = _fold_z(ood_dist)
    z_conf = _fold_z(u_conf)
    z_ent = _fold_z(u_ent)

    policies = {
        "Softmax MSP": u_msp,
        "Softmax + 1920D OOD": 0.75 * z_msp + 0.25 * z_ood,
        "Softmax + Conformal": 0.65 * z_msp + 0.35 * z_conf,
        "Full ReliabilityController": 0.45 * z_msp + 0.25 * z_conf + 0.20 * z_ent + 0.10 * z_ood,
    }

    cov_grid = np.round(np.linspace(0.20, 1.00, 17), 2)
    curves: Dict[str, List[Dict[str, float]]] = {}
    summary_rows: List[Dict[str, Any]] = []

    for p_name, score in policies.items():
        order = np.argsort(score)  # lowest uncertainty accepted first
        pts = []
        for cov in cov_grid:
            k = max(1, int(round(cov * len(score))))
            idx = order[:k]
            pts.append({
                "coverage": float(cov),
                "selective_subtype_err_pct": round(float(sub_err[idx].mean() * 100.0), 2),
                "selective_triage_err_pct": round(float(tri_err[idx].mean() * 100.0), 2),
                "selective_mal_frr_cohort_pct": round(float(mal_frr_event[idx].mean() * 100.0), 2),
            })
        curves[p_name] = pts
        aurc_sub = float(np.trapezoid([p["selective_subtype_err_pct"] for p in pts], cov_grid))
        aurc_tri = float(np.trapezoid([p["selective_triage_err_pct"] for p in pts], cov_grid))
        p80 = next(p for p in pts if abs(p["coverage"] - 0.80) < 1e-6)
        p60 = next(p for p in pts if abs(p["coverage"] - 0.60) < 1e-6)
        summary_rows.append({
            "policy": p_name,
            "aurc_subtype_pct": round(aurc_sub, 3),
            "aurc_triage_pct": round(aurc_tri, 3),
            "risk_sub_at_80pct_cov": p80["selective_subtype_err_pct"],
            "risk_tri_at_80pct_cov": p80["selective_triage_err_pct"],
            "risk_sub_at_60pct_cov": p60["selective_subtype_err_pct"],
            "risk_tri_at_60pct_cov": p60["selective_triage_err_pct"],
        })

    return {
        "cohort_n": int(len(df_splits)),
        "summary": summary_rows,
        "curves": curves,
    }


# ---------------------------------------------------------------------------
# 5. Honest Auto-Crop Baselines (Center-Crop, 2x2 & 3x3 Tiling vs Auto-Crop)
# ---------------------------------------------------------------------------
def _images_to_onnx_batch(imgs: List[Image.Image], size: int = 224) -> np.ndarray:
    arrs = []
    for im in imgs:
        r = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        a = np.array(r, dtype=np.float32) / 255.0
        t = np.transpose(a, (2, 0, 1))
        arrs.append(t)
    batch = np.stack(arrs, axis=0)
    return ((batch - MEAN_ARR) / STD_ARR).astype(np.float32)


def _extract_center_crop(im: Image.Image, frac: float = 0.50) -> Image.Image:
    w, h = im.size
    cw, ch = int(round(w * frac)), int(round(h * frac))
    x0 = (w - cw) // 2
    y0 = (h - ch) // 2
    return im.crop((x0, y0, x0 + cw, y0 + ch))


def _extract_grid_tiles(im: Image.Image, grid_n: int, overlap: float = 0.15) -> List[Image.Image]:
    w, h = im.size
    tile_w = int(round(w / grid_n * (1.0 + overlap)))
    tile_h = int(round(h / grid_n * (1.0 + overlap)))
    xs = np.linspace(0, max(0, w - tile_w), grid_n).astype(int)
    ys = np.linspace(0, max(0, h - tile_h), grid_n).astype(int)
    tiles = []
    for y0 in ys:
        for x0 in xs:
            tiles.append(im.crop((int(x0), int(y0), int(min(w, x0 + tile_w)), int(min(h, y0 + tile_h)))))
    return tiles


def run_honest_autocrop_baselines(df_splits: pd.DataFrame) -> List[Dict[str, Any]]:
    """Benchmark Full-Frame Resize, Center-Crop, 2x2 Tiling, 3x3 Tiling, and TwoStagePatchLocalizer on n=240."""
    import torch

    print("  Building normal skin PatchCore coreset & loading Phase 3 ensemble (GPU parity + CPU ONNX latency)...", flush=True)
    normal_pool = build_normal_skin_patch_bank_from_dev(df_splits, max_images=240, grid_size=16)
    bank = PatchCoreCoresetMemoryBank(coreset_ratio=0.10, max_points=2500, seed=42).fit(normal_pool)
    localizer = TwoStagePatchLocalizer(
        scan_resolution=448,
        patch_size=14,
        coreset_ratio=0.10,
        padding_ratio=0.25,
        memory_bank=bank,
    )
    onnx_path = PROJECT_ROOT / "artifacts" / "models" / "smartphone_clinical" / "model.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    s26 = json.loads((DEFAULT_EXP_DIR / "stage2_6_calibration_and_thresholds.json").read_text(encoding="utf-8"))
    t_sub = float(s26["calibration_subtype"]["temp_global"])
    t_tri = float(s26["calibration_triage"]["temp_global"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models: List[DermaTriageMultiTaskNet] = []
    for short_name, bb_name, exp_folder in ENSEMBLE_SPECS:
        med_ep = compute_median_best_epoch(DEFAULT_EXP_DIR / exp_folder)
        ckpt_path = FULL_DEV_CKPT_DIR / f"{short_name}_100pct_dev_ep{med_ep}.pt"
        m = DermaTriageMultiTaskNet(backbone_name=bb_name, pretrained=False, dropout=0.0, img_size=224)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        m.eval()
        loaded_models.append(m)
    pt_ens = DermaTriageEnsembleONNX(loaded_models, temp_subtype=t_sub, temp_triage=t_tri).to(device).eval()

    # Exact parity check against frozen model.onnx + measure real single-image CPU ONNX latency
    probe_np = np.random.default_rng(7).normal(0.0, 0.5, size=(4, 3, 224, 224)).astype(np.float32)
    on_s, on_t, _ = sess.run(None, {input_name: probe_np})
    with torch.no_grad():
        pt_s, pt_t, _ = pt_ens(torch.from_numpy(probe_np).to(device))
    max_diff = max(float(np.abs(on_s - pt_s.cpu().numpy()).max()), float(np.abs(on_t - pt_t.cpu().numpy()).max()))
    assert max_diff < 1e-4, f"PyTorch<->ONNX parity mismatch: {max_diff}"

    # Measure CPU ONNX per-image forward latency once on 8 single images
    lat_probe = probe_np[:1]
    t_lat0 = time.perf_counter()
    for _ in range(8):
        sess.run(None, {input_name: lat_probe})
    cpu_onnx_ms_per_call = (time.perf_counter() - t_lat0) * 1000.0 / 8.0
    print(f"  Device={device.type} (ONNX parity max_diff={max_diff:.2e}, CPU ONNX={cpu_onnx_ms_per_call:.1f}ms/call)", flush=True)

    def _predict_batch(imgs: List[Image.Image], batch_sz: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        ps_list, pt_list = [], []
        with torch.no_grad():
            for s in range(0, len(imgs), batch_sz):
                xb = _images_to_onnx_batch(imgs[s:s + batch_sz], size=224)
                ps, pt, _ = pt_ens(torch.from_numpy(xb).to(device))
                ps_list.append(ps.cpu().numpy())
                pt_list.append(pt.cpu().numpy())
        return np.concatenate(ps_list, axis=0), np.concatenate(pt_list, axis=0)

    # Exact stratified n=240 cohort from Stage 3.5 (40 per class from clean smartphone/clinical pool)
    cohort = (
        df_splits[df_splits["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"])]
        .groupby("subtype", group_keys=False)
        .apply(lambda g: g.sample(n=min(40, len(g)), random_state=42))
        .reset_index(drop=True)
    )

    mel_idx = SUBTYPE_TO_IDX["mel"]
    mal_idx = TRIAGE_TO_IDX["malignant"]

    orig_imgs: List[Image.Image] = []
    y_sub_list, y_tri_list = [], []
    for _, row in cohort.iterrows():
        p = PROJECT_ROOT / str(row["file_path"])
        if not p.exists():
            continue
        with Image.open(p) as im:
            orig_imgs.append(im.convert("RGB"))
        y_sub_list.append(SUBTYPE_TO_IDX[row["subtype"]])
        y_tri_list.append(TRIAGE_TO_IDX[row["triage_3class"]])

    ys = np.array(y_sub_list)
    yt = np.array(y_tri_list)
    mal_bin = (yt == mal_idx).astype(int)

    all_rows: List[Dict[str, Any]] = []
    for scale_factor in [2.0, 3.0, 4.0]:
        rng = np.random.default_rng(42 + int(scale_factor * 10))
        test_imgs = [
            simulate_distant_wide_shot(im, distance_factor=scale_factor, rng=rng, canvas_size=896)[0]
            for im in orig_imgs
        ]
        n_img = len(test_imgs)

        # Method 1: Full-Frame Resize
        bs, bt = _predict_batch(test_imgs, batch_sz=32)
        t_full_ms = cpu_onnx_ms_per_call

        # Method 2: Center-Crop (50% linear / 25% area)
        t0 = time.perf_counter()
        cc_imgs = [_extract_center_crop(im, frac=0.50) for im in test_imgs]
        t_cc_prep_ms = (time.perf_counter() - t0) * 1000.0 / n_img
        cs_sub, cs_tri = _predict_batch(cc_imgs, batch_sz=32)
        t_cc_ms = t_cc_prep_ms + cpu_onnx_ms_per_call

        # Method 3 & 4: Tiling 2x2 and 3x3 (select tile with highest malignant/mel risk, blended 90/10 with full frame)
        def _eval_tiling(grid_n: int) -> Tuple[np.ndarray, np.ndarray, float]:
            t_prep0 = time.perf_counter()
            tiles_all: List[Image.Image] = []
            for im in test_imgs:
                tiles_all.extend(_extract_grid_tiles(im, grid_n=grid_n, overlap=0.15))
            t_prep_ms = (time.perf_counter() - t_prep0) * 1000.0 / n_img
            k_tiles = grid_n * grid_n
            ps_all_flat, pt_all_flat = _predict_batch(tiles_all, batch_sz=64)
            ps_all = ps_all_flat.reshape(n_img, k_tiles, -1)
            pt_all = pt_all_flat.reshape(n_img, k_tiles, -1)
            risk_score = pt_all[:, :, mal_idx] + 0.5 * ps_all[:, :, mel_idx]
            best_t = np.argmax(risk_score, axis=1)
            idx_row = np.arange(n_img)
            sel_sub = 0.90 * ps_all[idx_row, best_t] + 0.10 * bs
            sel_tri = 0.90 * pt_all[idx_row, best_t] + 0.10 * bt
            lat_ms = t_prep_ms + (k_tiles + 1) * cpu_onnx_ms_per_call
            return sel_sub, sel_tri, lat_ms

        t2_sub, t2_tri, t2_ms = _eval_tiling(2)
        t3_sub, t3_tri, t3_ms = _eval_tiling(3)

        # Method 5: TwoStagePatchLocalizer Auto-Crop
        t0 = time.perf_counter()
        ac_imgs = [localizer.localize_and_autocrop(im)[0] for im in test_imgs]
        t_loc_ms = (time.perf_counter() - t0) * 1000.0 / n_img
        ac_sub_raw, ac_tri_raw = _predict_batch(ac_imgs, batch_sz=32)
        ac_sub = 0.90 * ac_sub_raw + 0.10 * bs
        ac_tri = 0.90 * ac_tri_raw + 0.10 * bt
        t_ac_ms = t_loc_ms + 2.0 * cpu_onnx_ms_per_call

        methods = [
            ("Full-Frame Resize", bs, bt, t_full_ms),
            ("Center-Crop (50%)", cs_sub, cs_tri, t_cc_ms),
            ("2x2 Tiling (4 tiles)", t2_sub, t2_tri, t2_ms),
            ("3x3 Tiling (9 tiles)", t3_sub, t3_tri, t3_ms),
            ("TwoStagePatchLocalizer", ac_sub, ac_tri, t_ac_ms),
        ]
        for m_name, ps, pt, lat in methods:
            mel_rec = float(((pt[:, mal_idx] >= 0.35) | (ps[:, mel_idx] >= 0.20))[ys == mel_idx].mean())
            sub_f1 = float(f1_score(ys, ps.argmax(axis=1), average="macro", zero_division=0))
            bal_acc = float(balanced_accuracy_score(ys, ps.argmax(axis=1)))
            tri_auc = float(roc_auc_score(mal_bin, pt[:, mal_idx]))
            row_r = {
                "distance_scale": f"{scale_factor:.1f}x",
                "n_images": n_img,
                "method": m_name,
                "sub_macro_f1": round(sub_f1, 4),
                "bal_acc": round(bal_acc, 4),
                "mel_red_recall": round(mel_rec, 4),
                "triage_roc_auc": round(tri_auc, 4),
                "cpu_latency_ms": round(lat, 2),
            }
            all_rows.append(row_r)
        print(
            f"    {scale_factor:.1f}x done | "
            + " | ".join(
                f"{r['method']} F1={r['sub_macro_f1']:.3f} Mel={r['mel_red_recall']:.3f}"
                for r in all_rows if r["distance_scale"] == f"{scale_factor:.1f}x"
            ),
            flush=True,
        )
    return all_rows


# ---------------------------------------------------------------------------
# 6. Symptom-Guided Logit Adjustment Sensitivity Table
# ---------------------------------------------------------------------------
def run_glasgow_sensitivity_table(
    df_splits: pd.DataFrame, sub_probs: np.ndarray, tri_probs: np.ndarray
) -> List[Dict[str, Any]]:
    """Compare CV-Only vs Hard NICE NG12 vs Symptom-Guided Logit Adjustment (alpha=0.45)."""
    y_sub = df_splits["subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values
    clean_pid = df_splits["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"]).values
    mel_mask = y_sub == SUBTYPE_TO_IDX["mel"]
    mal_mask = y_tri == TRIAGE_TO_IDX["malignant"]
    ben_mask = y_tri == TRIAGE_TO_IDX["benign"]

    p_mel = sub_probs[:, SUBTYPE_TO_IDX["mel"]]
    log_tri = np.log(np.clip(tri_probs, 1e-7, 1.0))
    alpha = 0.45

    def _eval_zones(red: np.ndarray, green: np.ndarray, p_tri_mat: np.ndarray, label: str) -> Dict[str, Any]:
        # Map zones to 3-class triage predictions for Macro-F1 (red->mal, yellow->pre, green->ben)
        pred_tri = np.where(red, TRIAGE_TO_IDX["malignant"], np.where(green, TRIAGE_TO_IDX["benign"], TRIAGE_TO_IDX["precancer"]))
        return {
            "regime": label,
            "mel_red_recall_full_pct": round(float(red[mel_mask].mean() * 100.0), 2),
            "mel_red_recall_clean_pid_pct": round(float(red[mel_mask & clean_pid].mean() * 100.0), 2),
            "mal_green_frr_full_pct": round(float(green[mal_mask].mean() * 100.0), 2),
            "benign_spec_not_red_full_pct": round(float((~red[ben_mask]).mean() * 100.0), 2),
            "benign_spec_not_red_clean_pid_pct": round(float((~red[ben_mask & clean_pid]).mean() * 100.0), 2),
            "red_zone_vol_full_pct": round(float(red.mean() * 100.0), 2),
            "triage_arg_macro_f1_full": round(float(f1_score(y_tri, p_tri_mat.argmax(axis=1), average="macro")), 4),
            "zone_macro_f1_full": round(float(f1_score(y_tri, pred_tri, average="macro")), 4),
        }

    rows: List[Dict[str, Any]] = []
    for g in [0, 1, 2, 3, 5]:
        sh = log_tri.copy()
        sh[:, TRIAGE_TO_IDX["malignant"]] += alpha * g
        sh[:, TRIAGE_TO_IDX["precancer"]] += 0.25 * alpha * min(g, 2)
        sh -= sh.max(axis=1, keepdims=True)
        p_s = np.exp(sh)
        p_s /= p_s.sum(axis=1, keepdims=True)

        p_mal_s = p_s[:, TRIAGE_TO_IDX["malignant"]]
        p_pre_s = p_s[:, TRIAGE_TO_IDX["precancer"]]
        p_ben_s = p_s[:, TRIAGE_TO_IDX["benign"]]
        ent_s = -np.sum(p_s * np.log(np.clip(p_s, 1e-7, 1.0)), axis=1)

        red_s = (p_mal_s >= 0.35) | (p_mel >= 0.20)
        green_s = (~red_s) & (p_pre_s < 0.25) & (p_ben_s >= 0.75) & (ent_s <= 0.75)
        lbl = "CV-Only (G=0)" if g == 0 else f"Soft Logit Shift (G={g}, α=0.45)"
        rows.append(_eval_zones(red_s, green_s, p_s, lbl))

    # Hard NICE NG12 Rule (for G >= 3 -> automatic 100% Red escalation)
    red_hard = np.ones(len(df_splits), dtype=bool)
    green_hard = np.zeros(len(df_splits), dtype=bool)
    rows.append(_eval_zones(red_hard, green_hard, tri_probs, "Hard NICE NG12 Rule (G>=3 -> Red)"))
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_all_figures(
    conf_res: Dict[str, Any],
    dca_res: Dict[str, Any],
    rc_res: Dict[str, Any],
    crop_rows: List[Dict[str, Any]],
    glasgow_rows: List[Dict[str, Any]],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: Marginal vs Mondrian Conformal + CRC
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    classes = list(SUBTYPE_CLASSES)
    marg_cov = [conf_res["marginal_95"]["per_class"][c]["coverage_pct"] for c in classes]
    mond_cov = [conf_res["mondrian_95"]["per_class"][c]["coverage_pct"] for c in classes]
    x = np.arange(len(classes))
    w = 0.36
    axes[0].bar(x - w / 2, marg_cov, width=w, label="Marginal 95% Split-Conformal", color="#64748B")
    axes[0].bar(x + w / 2, mond_cov, width=w, label="Mondrian (Class-Cond.) 95%", color="#0F766E")
    axes[0].axhline(95.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Target 95.0%")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.upper() for c in classes])
    axes[0].set_ylim(75, 102)
    axes[0].set_ylabel("Out-of-Fold Coverage (%)")
    axes[0].set_title("Per-Class 95% Conformal Coverage (5-Fold OOF, n=6,924)")
    axes[0].legend(frameon=False, fontsize=8.5)
    for i, (m1, m2) in enumerate(zip(marg_cov, mond_cov)):
        axes[0].text(i - w / 2, m1 + 0.5, f"{m1:.1f}", ha="center", va="bottom", fontsize=7.5)
        axes[0].text(i + w / 2, m2 + 0.5, f"{m2:.1f}", ha="center", va="bottom", fontsize=7.5, color="#0F766E", fontweight="bold")

    crc = conf_res["conformal_risk_control_5fold"]
    alphas = [r["target_alpha_malignant_frr_pct"] for r in crc]
    mal_frr = [r["oof_malignant_green_frr_pct"] for r in crc]
    mel_frr = [r["oof_melanoma_green_frr_pct"] for r in crc]
    green_vol = [r["oof_green_zone_pct"] for r in crc]
    x2 = np.arange(len(alphas))
    axes[1].plot(x2, alphas, "k--", marker="s", label="CRC Target α (Guarantee Upper Bound)")
    axes[1].plot(x2, mal_frr, color="#DC2626", marker="o", linewidth=2.2, label="OOF Malignant Green FRR (%)")
    axes[1].plot(x2, mel_frr, color="#EA580C", marker="^", linewidth=1.8, label="OOF Melanoma Green FRR (%)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f"α={a:.0f}%\n(Green={g:.1f}%)" for a, g in zip(alphas, green_vol)])
    axes[1].set_ylabel("False-Reassurance Rate in Green Zone (%)")
    axes[1].set_title("Conformal Risk Control (CRC): Malignant FRR vs Green Zone Volume")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08e_1_conformal_mondrian_and_crc.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Decision-Curve Analysis (DCA)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for ax, (key, title) in zip(
        axes,
        [("primary_care_3pct", "Primary Care (Malignancy Prevalence π = 3%)"),
         ("derm_clinic_25pct", "Dermatology Clinic (Malignancy Prevalence π = 25%)")],
    ):
        pts = [r["pt"] for r in dca_res["dca_curves"][key]]
        nb_cont = [r["nb_continuous"] for r in dca_res["dca_curves"][key]]
        nb_op = [r["nb_red_operating_point"] for r in dca_res["dca_curves"][key]]
        nb_all = [r["nb_refer_all"] for r in dca_res["dca_curves"][key]]
        nb_none = [r["nb_refer_none"] for r in dca_res["dca_curves"][key]]
        ax.plot(pts, nb_cont, color="#0F766E", linewidth=2.3, label="DermaTriage (Continuous Prior-Shifted)")
        ax.plot(pts, nb_op, color="#2563EB", linewidth=1.8, linestyle="-.", label="DermaTriage (Frozen Red Rule)")
        ax.plot(pts, nb_all, color="#DC2626", linewidth=1.5, linestyle="--", label="Refer All")
        ax.plot(pts, nb_none, color="#475569", linewidth=1.2, linestyle=":", label="Refer None")
        ax.set_ylim(-0.02, max(max(nb_cont), max(nb_op)) * 1.15)
        ax.set_xlabel("Threshold Probability p_t")
        ax.set_ylabel("Net Benefit")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08e_2_decision_curve_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Risk-Coverage Curve
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    palette = {
        "Softmax MSP": ("#64748B", "--"),
        "Softmax + 1920D OOD": ("#EA580C", "-."),
        "Softmax + Conformal": ("#2563EB", ":"),
        "Full ReliabilityController": ("#0F766E", "-"),
    }
    for p_name, pts in rc_res["curves"].items():
        col, ls = palette[p_name]
        covs = [p["coverage"] * 100.0 for p in pts]
        lw = 2.6 if "Full" in p_name else 1.7
        axes[0].plot(covs, [p["selective_subtype_err_pct"] for p in pts], color=col, linestyle=ls, linewidth=lw, label=p_name)
        axes[1].plot(covs, [p["selective_triage_err_pct"] for p in pts], color=col, linestyle=ls, linewidth=lw, label=p_name)
    for ax, ttl, ylbl in zip(
        axes,
        ["Selective Subtype Error Rate vs Coverage (5-Fold OOF)", "Selective Triage Error Rate vs Coverage (5-Fold OOF)"],
        ["Selective 6-Subtype Error (%)", "Selective 3-Zone Triage Error (%)"],
    ):
        ax.set_xlabel("Coverage (% Accepted Images)")
        ax.set_ylabel(ylbl)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08e_3_risk_coverage_controller.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Honest Auto-Crop Baselines
    df_c = pd.DataFrame(crop_rows)
    scales = ["2.0x", "3.0x", "4.0x"]
    methods = ["Full-Frame Resize", "Center-Crop (50%)", "2x2 Tiling (4 tiles)", "3x3 Tiling (9 tiles)", "TwoStagePatchLocalizer"]
    colors = ["#94A3B8", "#F59E0B", "#3B82F6", "#6366F1", "#0F766E"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    x = np.arange(len(scales))
    bw = 0.15
    for ax, metric, title, ylabel in [
        (axes[0], "sub_macro_f1", "Honest Distant-Shot Baselines: 6-Subtype Macro-F1 (n=240)", "Subtype Macro-F1"),
        (axes[1], "mel_red_recall", "Honest Distant-Shot Baselines: Melanoma Red Recall (n=240)", "Melanoma Red Recall"),
    ]:
        for j, (m, col) in enumerate(zip(methods, colors)):
            vals = [float(df_c[(df_c["distance_scale"] == sc) & (df_c["method"] == m)][metric].iloc[0]) for sc in scales]
            bars = ax.bar(x + (j - 2) * bw, vals, width=bw, label=m, color=col)
            if m in ("Full-Frame Resize", "3x3 Tiling (9 tiles)", "TwoStagePatchLocalizer"):
                for b_rect, v in zip(bars, vals):
                    ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(x)
        ax.set_xticklabels(scales)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08e_4_autocrop_honest_baselines.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Glasgow Sensitivity Comparison
    df_g = pd.DataFrame(glasgow_rows)
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(df_g))
    bw = 0.25
    ax.bar(x - bw, df_g["mel_red_recall_full_pct"], width=bw, color="#DC2626", label="Melanoma Red Recall (%)")
    ax.bar(x, df_g["benign_spec_not_red_full_pct"], width=bw, color="#0F766E", label="Benign Specificity not-Red (%)")
    ax.bar(x + bw, df_g["red_zone_vol_full_pct"], width=bw, color="#F59E0B", label="Total Red Zone Volume (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_g["regime"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Symptom-Guided Logit Adjustment Sensitivity: CV-Only vs Soft Logit Shift vs Hard NICE NG12")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08e_5_glasgow_sensitivity_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)
    _, ita_groups = compute_image_ita_groups(df_splits)

    print("[1/6] Running strict Nested 5-Fold ECE Verification...", flush=True)
    nested_res = run_nested_ece_verification(df_splits)
    sub_cal_oof = nested_res.pop("_sub_cal_oof")
    tri_cal_oof = nested_res.pop("_tri_cal_oof")
    print(
        f"  Subtype Nested ECE: {nested_res['subtype_nested_ece']['per_fold_ece_before_mean']} -> "
        f"{nested_res['subtype_nested_ece']['per_fold_ece_after_mean']} ± {nested_res['subtype_nested_ece']['per_fold_ece_after_std']}",
        flush=True,
    )
    print(
        f"  Triage  Nested ECE: {nested_res['triage_nested_ece']['per_fold_ece_before_mean']} -> "
        f"{nested_res['triage_nested_ece']['per_fold_ece_after_mean']} ± {nested_res['triage_nested_ece']['per_fold_ece_after_std']}",
        flush=True,
    )

    print("[2/6] Running Per-Class & Per-ITA Conformal + Mondrian + CRC...", flush=True)
    conf_res, df_conf = run_conformal_mondrian_and_crc(df_splits, sub_cal_oof, tri_cal_oof, ita_groups)
    print(
        f"  Marginal 95% Mel cov={conf_res['marginal_95']['per_class']['mel']['coverage_pct']}% | "
        f"Mondrian 95% Mel cov={conf_res['mondrian_95']['per_class']['mel']['coverage_pct']}% | "
        f"CRC alpha=2% FRR={conf_res['conformal_risk_control_5fold'][2]['oof_malignant_green_frr_pct']}%",
        flush=True,
    )

    print("[3/6] Running Decision-Curve Analysis (DCA) & Prior Shift Deployment Table...", flush=True)
    dca_res = run_decision_curve_analysis(df_splits, sub_cal_oof, tri_cal_oof)

    print("[4/6] Running ReliabilityController Risk-Coverage Analysis (5-Fold OOF, n=6,924)...", flush=True)
    rc_res = run_risk_coverage_controller(df_splits, sub_cal_oof, tri_cal_oof, df_conf)
    for row in rc_res["summary"]:
        print(f"  {row['policy']:28s} | AURC_sub={row['aurc_subtype_pct']:.3f} | AURC_tri={row['aurc_triage_pct']:.3f}", flush=True)

    print("[5/6] Running Honest Auto-Crop Baselines (Center-Crop, 2x2 & 3x3 Tiling vs Auto-Crop)...", flush=True)
    crop_rows = run_honest_autocrop_baselines(df_splits)
    pd.DataFrame(crop_rows).to_csv(OUT_DIR / "autocrop_honest_baselines.csv", index=False)

    print("[6/6] Running Symptom-Guided Logit Adjustment Sensitivity Table & Rendering Figures...", flush=True)
    glasgow_rows = run_glasgow_sensitivity_table(df_splits, sub_cal_oof, tri_cal_oof)
    pd.DataFrame(glasgow_rows).to_csv(OUT_DIR / "glasgow_sensitivity_table.csv", index=False)

    plot_all_figures(conf_res, dca_res, rc_res, crop_rows, glasgow_rows)

    summary = {
        "nested_ece_verification": nested_res,
        "conformal_mondrian_and_crc": conf_res,
        "decision_curve_analysis": {
            "dev_pool_malignant_prevalence_pct": dca_res["dev_pool_malignant_prevalence_pct"],
            "red_rule_tpr_pct": dca_res["red_rule_tpr_pct"],
            "red_rule_fpr_pct": dca_res["red_rule_fpr_pct"],
            "deployment_table": dca_res["deployment_table"],
        },
        "risk_coverage_controller": {
            "cohort_n": rc_res["cohort_n"],
            "summary": rc_res["summary"],
        },
        "honest_autocrop_baselines": crop_rows,
        "glasgow_sensitivity_table": glasgow_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary_08e.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "dca_curves_full.json").write_text(json.dumps(dca_res["dca_curves"], indent=2), encoding="utf-8")
    (OUT_DIR / "risk_coverage_curves_full.json").write_text(json.dumps(rc_res["curves"], indent=2), encoding="utf-8")
    print(f"\n=== STAGE 3.5c COMPLETE ({time.time() - t0:.1f}s) -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
