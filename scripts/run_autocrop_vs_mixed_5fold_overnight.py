"""Overnight 5-Fold Apples-to-Apples Study: Raw vs 100% Auto-Crop vs Mixed (Raw + Auto-Crop).

Evaluates the winning 3-backbone DermaTriage v1.0 ensemble (ConvNeXt-Tiny, Swin-Tiny, DINOv2-Small)
on the full Dev Pool (n=6,924, data/splits/v2/dev_pool_5fold.csv) with 0% access to Internal Test
or Stanford DDI, using the exact frozen hyperparameters from s24c_*_5fold/config.json.

Phases (resumable):
  A. Precompute 320x320 Auto-Crop cache from full-resolution data/raw/ via TwoStagePatchLocalizer.
  B. Train 3 backbones x 5 folds on 100% Auto-Crop (s35g_autocrop_*_5fold).
  C. Train 3 backbones x 5 folds on Mixed 50% Raw / 50% Auto-Crop (s35g_mixed_*_5fold).
  D. Cross-view OOF evaluation (Raw, Auto-Crop, 2-View TTA), Soft-Voting ensembles, nested
     Temperature Scaling, triage operating metrics, and paired Cluster Bootstrap vs Raw champion.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer
from ml.models.dermatriage_multitask import (
    SUBTYPE_CLASSES,
    SUBTYPE_TO_IDX,
    TRIAGE_CLASSES,
    TRIAGE_TO_IDX,
    DermaTriageMultiTaskNet,
)
from ml.training.experiment_runner import (
    DEFAULT_EXP_DIR,
    DEFAULT_SPLITS_CSV,
    DermaTriageDataset,
    ExperimentConfig,
    build_transforms,
    compute_oof_metrics,
    run_experiment,
)

RAW_CACHE_DIR = PROJECT_ROOT / "data" / "cache_320"
AUTOCROP_CACHE_DIR = PROJECT_ROOT / "data" / "cache_320_autocrop"
SUMMARY_DIR = DEFAULT_EXP_DIR / "s35g_autocrop_vs_mixed_summary"

BACKBONE_SPECS = [
    ("convnext_tiny", "s24c_convnext_tiny_5fold"),
    ("swin_tiny", "s24c_swin_tiny_5fold"),
    ("dinov2_small", "s24c_dinov2_small_5fold"),
]


# ---------------------------------------------------------------------------
# Phase A: Precompute 320x320 Auto-Crop cache from full-resolution originals
# ---------------------------------------------------------------------------

def _process_single_autocrop(task: Tuple[str, str, str, str, str, int]) -> Dict[str, Any]:
    """Worker function: localize lesion on raw image and save 320x320 Auto-Crop JPEG."""
    image_id, file_path_str, dataset, subtype, triage_3class, fold = task
    out_path = AUTOCROP_CACHE_DIR / f"{image_id}.jpg"
    raw_path = PROJECT_ROOT / file_path_str

    localizer = TwoStagePatchLocalizer(scan_resolution=448, padding_ratio=0.25)
    with Image.open(raw_path) as im:
        rgb = im.convert("RGB")
        cropped_pil, _, meta = localizer.localize_and_autocrop(rgb)
        if not out_path.exists():
            resized = cropped_pil.resize((320, 320), Image.Resampling.LANCZOS)
            resized.save(out_path, format="JPEG", quality=95)

    row = meta.to_dict()
    row.update({
        "image_id": image_id,
        "dataset": dataset,
        "subtype": subtype,
        "triage_3class": triage_3class,
        "fold": int(fold),
    })
    return row


def run_phase_a_cache(workers: int = 6) -> pd.DataFrame:
    """Build data/cache_320_autocrop/ and autocrop_metadata.csv for all 6,924 Dev Pool images."""
    AUTOCROP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_csv = AUTOCROP_CACHE_DIR / "autocrop_metadata.csv"
    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)

    if meta_csv.exists():
        df_meta = pd.read_csv(meta_csv)
        if len(df_meta) == len(df_splits):
            existing_jpgs = sum(1 for iid in df_splits["image_id"].astype(str) if (AUTOCROP_CACHE_DIR / f"{iid}.jpg").exists())
            if existing_jpgs == len(df_splits):
                print(f"[Phase A] Cache already complete ({len(df_meta)} images). Skipping.", flush=True)
                return df_meta

    print(f"[Phase A] Building Auto-Crop 320x320 cache for {len(df_splits)} Dev Pool images (workers={workers})...", flush=True)
    t0 = time.time()
    tasks = [
        (
            str(r.image_id),
            str(r.file_path),
            str(r.dataset),
            str(r.subtype),
            str(r.triage_3class),
            int(r.fold),
        )
        for r in df_splits.itertuples(index=False)
    ]

    rows: List[Dict[str, Any]] = []
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_process_single_autocrop, t) for t in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
            completed += 1
            if completed % 500 == 0 or completed == len(tasks):
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-3)
                eta = (len(tasks) - completed) / max(rate, 1e-3)
                print(
                    f"[Phase A] {completed}/{len(tasks)} ({100.0 * completed / len(tasks):.1f}%) | "
                    f"{rate:.1f} img/s | elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m",
                    flush=True,
                )

    df_meta = pd.DataFrame(rows)
    # Preserve exact split ordering
    order_map = {str(iid): i for i, iid in enumerate(df_splits["image_id"].astype(str))}
    df_meta["_ord"] = df_meta["image_id"].astype(str).map(order_map)
    df_meta = df_meta.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    df_meta.to_csv(meta_csv, index=False)

    print(f"[Phase A] Completed in {(time.time() - t0)/60:.2f} min. Regime counts:", flush=True)
    print(df_meta["regime"].value_counts().to_dict(), flush=True)
    return df_meta


# ---------------------------------------------------------------------------
# Phase B & C: 5-Fold Training with Exact s24c Hyperparameters
# ---------------------------------------------------------------------------

def _load_s24c_cfg(s24c_name: str, new_exp_name: str, cache_dir: str, sec_cache: Optional[str], sec_prob: float, val_cache: str) -> ExperimentConfig:
    with open(DEFAULT_EXP_DIR / s24c_name / "config.json", "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg["exp_name"] = new_exp_name
    raw_cfg["cache_dir"] = cache_dir
    raw_cfg["secondary_cache_dir"] = sec_cache
    raw_cfg["secondary_cache_prob"] = sec_prob
    raw_cfg["val_cache_dir"] = val_cache
    raw_cfg.setdefault("head_type", "linear")
    raw_cfg.setdefault("hidden_dim", 256)
    return ExperimentConfig(**raw_cfg)


def run_training_suite(variant: str) -> None:
    """Train 3 backbones x 5 folds for 'autocrop' or 'mixed' variant (resumable)."""
    assert variant in ("autocrop", "mixed")
    for short_name, s24c_name in BACKBONE_SPECS:
        exp_name = f"s35g_{variant}_{short_name}_5fold"
        exp_dir = DEFAULT_EXP_DIR / exp_name
        if (exp_dir / "metrics.json").exists() and (exp_dir / "oof_predictions.csv").exists():
            print(f"[Phase {variant.upper()}] {exp_name} already completed. Skipping.", flush=True)
            continue

        if variant == "autocrop":
            cfg = _load_s24c_cfg(
                s24c_name=s24c_name,
                new_exp_name=exp_name,
                cache_dir="data/cache_320_autocrop",
                sec_cache=None,
                sec_prob=0.0,
                val_cache="data/cache_320_autocrop",
            )
        else:
            cfg = _load_s24c_cfg(
                s24c_name=s24c_name,
                new_exp_name=exp_name,
                cache_dir="data/cache_320",
                sec_cache="data/cache_320_autocrop",
                sec_prob=0.5,
                val_cache="data/cache_320_autocrop",
            )

        print(f"\n=== Starting {exp_name} (backbone={cfg.backbone}, lr={cfg.lr:.6f}, wd={cfg.weight_decay:.6f}, lambda_tri={cfg.lambda_triage}) ===", flush=True)
        t0 = time.time()
        metrics = run_experiment(cfg)
        ov = metrics["overall"]
        print(
            f"=== Finished {exp_name} in {(time.time()-t0)/60:.1f}m | "
            f"sub_F1={ov['subtype_macro_f1']} tri_F1={ov['triage_macro_f1']} "
            f"AUC={ov['triage_binary_roc_auc']} mel_Rec={ov['mel_recall']} ===\n",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Phase D: Cross-View OOF Evaluation, Ensemble Fusion, Calibration & Bootstrap
# ---------------------------------------------------------------------------

@torch.no_grad()
def _infer_5fold_oof_on_cache(
    exp_name: str,
    eval_cache_dir: Path,
    eval_tag: str,
    df_splits: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    """Run saved 5-fold checkpoints of `exp_name` on `eval_cache_dir` and cache OOF CSV."""
    exp_dir = DEFAULT_EXP_DIR / exp_name
    out_csv = exp_dir / f"oof_predictions_{eval_tag}.csv"
    if out_csv.exists():
        return pd.read_csv(out_csv)

    with open(exp_dir / "config.json", "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    backbone = cfg_dict["backbone"]
    img_size = int(cfg_dict.get("img_size", 224))
    dropout = float(cfg_dict.get("dropout", 0.25))
    head_type = str(cfg_dict.get("head_type", "linear"))
    hidden_dim = int(cfg_dict.get("hidden_dim", 256))
    _, val_tf = build_transforms(backbone, img_size=img_size, augment_mode="basic")

    oof_dfs: List[pd.DataFrame] = []
    use_amp = device.type == "cuda"

    for fold in range(5):
        val_df = df_splits[df_splits["fold"] == fold].reset_index(drop=True)
        val_ds = DermaTriageDataset(val_df, transform=val_tf, cache_dir=eval_cache_dir)
        val_loader = DataLoader(
            val_ds,
            batch_size=64,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
        model = DermaTriageMultiTaskNet(
            backbone_name=backbone,
            pretrained=False,
            dropout=dropout,
            img_size=img_size,
            head_type=head_type,
            hidden_dim=hidden_dim,
        ).to(device)
        ckpt_path = exp_dir / f"fold_{fold}_best.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.eval()

        sub_logits_all, tri_logits_all, ids_all = [], [], []
        for imgs, _, _, img_ids in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    l_sub, l_tri, _ = model(imgs)
            else:
                l_sub, l_tri, _ = model(imgs)
            sub_logits_all.append(l_sub.float().cpu().numpy())
            tri_logits_all.append(l_tri.float().cpu().numpy())
            ids_all.extend(list(img_ids))

        l_sub_np = np.concatenate(sub_logits_all, axis=0)
        l_tri_np = np.concatenate(tri_logits_all, axis=0)
        sub_p = F.softmax(torch.from_numpy(l_sub_np), dim=1).numpy()
        tri_p = F.softmax(torch.from_numpy(l_tri_np), dim=1).numpy()

        fold_oof = pd.DataFrame({
            "image_id": ids_all,
            "dataset": val_df["dataset"].values,
            "fold": fold,
            "true_subtype": val_df["subtype"].values,
            "pred_subtype": [SUBTYPE_CLASSES[i] for i in sub_p.argmax(axis=1)],
            "true_triage": val_df["triage_3class"].values,
            "pred_triage": [TRIAGE_CLASSES[i] for i in tri_p.argmax(axis=1)],
        })
        for ci, cname in enumerate(SUBTYPE_CLASSES):
            fold_oof[f"prob_{cname}"] = np.round(sub_p[:, ci], 6)
        for ti, tname in enumerate(TRIAGE_CLASSES):
            fold_oof[f"prob_{tname}"] = np.round(tri_p[:, ti], 6)
        oof_dfs.append(fold_oof)

        del model, val_loader, val_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_oof = pd.concat(oof_dfs, ignore_index=True)
    df_oof.to_csv(out_csv, index=False)
    print(f"[Phase D] Saved cross-view OOF: {out_csv.name} ({len(df_oof)} rows)", flush=True)
    return df_oof


def _align_oof(df_oof: pd.DataFrame, df_splits: pd.DataFrame) -> pd.DataFrame:
    """Align OOF DataFrame strictly to df_splits image_id order and attach metadata."""
    merged = df_splits[["image_id", "dataset", "has_patient_id", "patient_id", "lesion_id", "fold", "subtype", "triage_3class"]].merge(
        df_oof.drop(columns=[c for c in ["dataset", "fold"] if c in df_oof.columns]),
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    assert len(merged) == len(df_splits), f"Alignment mismatch: {len(merged)} vs {len(df_splits)}"
    return merged


def _build_soft_voting_oof(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Average subtype and triage probabilities across aligned OOF DataFrames."""
    base = dfs[0][["image_id", "dataset", "has_patient_id", "patient_id", "lesion_id", "fold", "true_subtype", "true_triage"]].copy()
    sub_cols = [f"prob_{c}" for c in SUBTYPE_CLASSES]
    tri_cols = [f"prob_{c}" for c in TRIAGE_CLASSES]

    sub_avg = np.mean([d[sub_cols].values for d in dfs], axis=0)
    tri_avg = np.mean([d[tri_cols].values for d in dfs], axis=0)

    for ci, col in enumerate(sub_cols):
        base[col] = np.round(sub_avg[:, ci], 6)
    for ti, col in enumerate(tri_cols):
        base[col] = np.round(tri_avg[:, ti], 6)

    base["pred_subtype"] = [SUBTYPE_CLASSES[i] for i in sub_avg.argmax(axis=1)]
    base["pred_triage"] = [TRIAGE_CLASSES[i] for i in tri_avg.argmax(axis=1)]
    return base


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1]) if i > 0 else (confidences >= bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def _nested_temperature_scaling(df_ens: pd.DataFrame) -> Dict[str, Any]:
    """Fit 5-fold nested Temperature Scaling on log-probabilities and compute calibrated triage metrics."""
    sub_cols = [f"prob_{c}" for c in SUBTYPE_CLASSES]
    tri_cols = [f"prob_{c}" for c in TRIAGE_CLASSES]
    y_sub = df_ens["true_subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_ens["true_triage"].map(TRIAGE_TO_IDX).values
    folds = df_ens["fold"].values

    p_sub_raw = np.clip(df_ens[sub_cols].values, 1e-7, 1.0)
    p_tri_raw = np.clip(df_ens[tri_cols].values, 1e-7, 1.0)
    z_sub = np.log(p_sub_raw)
    z_tri = np.log(p_tri_raw)

    def _fit_t(z: np.ndarray, y: np.ndarray) -> float:
        def nll(t_arr: np.ndarray) -> float:
            t = float(t_arr[0])
            scaled = z / max(t, 0.05)
            scaled -= scaled.max(axis=1, keepdims=True)
            log_p = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
            return float(-np.mean(log_p[np.arange(len(y)), y]))
        res = minimize(nll, x0=np.array([1.0]), bounds=[(0.1, 5.0)], method="L-BFGS-B")
        return float(res.x[0])

    cal_sub = np.zeros_like(p_sub_raw)
    cal_tri = np.zeros_like(p_tri_raw)
    t_subs, t_tris = [], []

    for f in range(5):
        tr = folds != f
        va = folds == f
        ts = _fit_t(z_sub[tr], y_sub[tr])
        tt = _fit_t(z_tri[tr], y_tri[tr])
        t_subs.append(ts)
        t_tris.append(tt)

        s_va = z_sub[va] / ts
        s_va -= s_va.max(axis=1, keepdims=True)
        cal_sub[va] = np.exp(s_va) / np.sum(np.exp(s_va), axis=1, keepdims=True)

        t_va = z_tri[va] / tt
        t_va -= t_va.max(axis=1, keepdims=True)
        cal_tri[va] = np.exp(t_va) / np.sum(np.exp(t_va), axis=1, keepdims=True)

    # Apply frozen v1.0 thresholds (0.35 / 0.20 / 0.25 / 0.75) on calibrated probs
    p_mal = cal_tri[:, TRIAGE_TO_IDX["malignant"]]
    p_pre = cal_tri[:, TRIAGE_TO_IDX["precancer"]]
    p_ben = cal_tri[:, TRIAGE_TO_IDX["benign"]]
    p_mel = cal_sub[:, SUBTYPE_TO_IDX["mel"]]

    zone = np.full(len(df_ens), "yellow", dtype=object)
    is_red = (p_mal >= 0.35) | (p_mel >= 0.20)
    is_green = (~is_red) & (p_ben >= 0.75) & (p_pre < 0.25)
    zone[is_red] = "red"
    zone[is_green] = "green"

    mel_mask = y_sub == SUBTYPE_TO_IDX["mel"]
    mal_mask = y_tri == TRIAGE_TO_IDX["malignant"]
    ben_mask = y_tri == TRIAGE_TO_IDX["benign"]

    return {
        "T_sub_mean": round(float(np.mean(t_subs)), 4),
        "T_tri_mean": round(float(np.mean(t_tris)), 4),
        "ece_sub_raw": round(_compute_ece(p_sub_raw, y_sub), 4),
        "ece_sub_cal": round(_compute_ece(cal_sub, y_sub), 4),
        "ece_tri_raw": round(_compute_ece(p_tri_raw, y_tri), 4),
        "ece_tri_cal": round(_compute_ece(cal_tri, y_tri), 4),
        "frozen_thresh_mel_red_recall": round(float(np.mean(zone[mel_mask] == "red")), 4),
        "frozen_thresh_mal_red_recall": round(float(np.mean(zone[mal_mask] == "red")), 4),
        "frozen_thresh_benign_non_red_spec": round(float(np.mean(zone[ben_mask] != "red")), 4),
        "frozen_thresh_mel_green_frr": round(float(np.mean(zone[mel_mask] == "green")), 4),
        "frozen_thresh_mal_green_frr": round(float(np.mean(zone[mal_mask] == "green")), 4),
    }


def _paired_cluster_bootstrap(
    df_base: pd.DataFrame,
    df_cand: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster bootstrap (clustered by patient_id if available else lesion_id) vs baseline."""
    rng = np.random.default_rng(seed)
    clusters = np.where(
        df_base["patient_id"].notna() & (df_base["patient_id"].astype(str) != ""),
        df_base["patient_id"].astype(str),
        df_base["lesion_id"].astype(str),
    )
    uniq_clusters, inv = np.unique(clusters, return_inverse=True)
    cluster_indices = [np.where(inv == i)[0] for i in range(len(uniq_clusters))]
    n_c = len(uniq_clusters)

    y_sub = df_base["true_subtype"].map(SUBTYPE_TO_IDX).values
    y_tri = df_base["true_triage"].map(TRIAGE_TO_IDX).values
    y_mal = (y_tri == TRIAGE_TO_IDX["malignant"]).astype(int)
    mel_idx = SUBTYPE_TO_IDX["mel"]

    p_sub_b = df_base["pred_subtype"].map(SUBTYPE_TO_IDX).values
    p_sub_c = df_cand["pred_subtype"].map(SUBTYPE_TO_IDX).values
    p_tri_b = df_base["pred_triage"].map(TRIAGE_TO_IDX).values
    p_tri_c = df_cand["pred_triage"].map(TRIAGE_TO_IDX).values
    mal_prob_b = df_base["prob_malignant"].values
    mal_prob_c = df_cand["prob_malignant"].values

    d_sub_f1, d_tri_f1, d_auc, d_mel_rec = [], [], [], []
    for _ in range(n_boot):
        drawn = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([cluster_indices[i] for i in drawn])
        yt_s, yt_t, yt_m = y_sub[idx], y_tri[idx], y_mal[idx]
        d_sub_f1.append(
            f1_score(yt_s, p_sub_c[idx], average="macro", zero_division=0)
            - f1_score(yt_s, p_sub_b[idx], average="macro", zero_division=0)
        )
        d_tri_f1.append(
            f1_score(yt_t, p_tri_c[idx], average="macro", zero_division=0)
            - f1_score(yt_t, p_tri_b[idx], average="macro", zero_division=0)
        )
        d_auc.append(roc_auc_score(yt_m, mal_prob_c[idx]) - roc_auc_score(yt_m, mal_prob_b[idx]))
        d_mel_rec.append(
            recall_score(yt_s == mel_idx, p_sub_c[idx] == mel_idx, zero_division=0)
            - recall_score(yt_s == mel_idx, p_sub_b[idx] == mel_idx, zero_division=0)
        )

    def _summarize(arr: List[float]) -> Dict[str, float]:
        a = np.array(arr, dtype=np.float64)
        p_two = float(2.0 * min(np.mean(a <= 0.0), np.mean(a >= 0.0)))
        return {
            "delta_pp": round(float(np.mean(a) * 100.0), 3),
            "ci95_low_pp": round(float(np.percentile(a, 2.5) * 100.0), 3),
            "ci95_high_pp": round(float(np.percentile(a, 97.5) * 100.0), 3),
            "p_value": round(min(1.0, p_two), 4),
        }

    return {
        "n_clusters": int(n_c),
        "n_boot": int(n_boot),
        "delta_sub_macro_f1": _summarize(d_sub_f1),
        "delta_tri_macro_f1": _summarize(d_tri_f1),
        "delta_triage_auc": _summarize(d_auc),
        "delta_mel_recall": _summarize(d_mel_rec),
    }


def _evaluate_ensemble_suite(df_ens: pd.DataFrame, df_meta: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall, patient_id-only, per-dataset, per-regime, and calibration metrics."""
    full_m = compute_oof_metrics(df_ens)
    pid_df = df_ens[df_ens["has_patient_id"] == True].reset_index(drop=True)
    pid_m = compute_oof_metrics(pid_df)["overall"]

    merged_regime = df_ens.merge(df_meta[["image_id", "regime"]], on="image_id", how="left")
    by_regime: Dict[str, Any] = {}
    for reg_label, mask in [
        ("distant_auto_cropped", merged_regime["regime"] == "distant_auto_cropped"),
        ("macro_or_no_crop", merged_regime["regime"] != "distant_auto_cropped"),
    ]:
        sub_df = merged_regime[mask].reset_index(drop=True)
        if len(sub_df) > 0:
            by_regime[reg_label] = compute_oof_metrics(sub_df)["overall"]

    cal_m = _nested_temperature_scaling(df_ens)
    return {
        "overall": full_m["overall"],
        "patient_id_pool": pid_m,
        "by_dataset": full_m["by_dataset"],
        "by_regime": by_regime,
        "calibration_and_triage": cal_m,
    }


def run_phase_d_eval() -> Dict[str, Any]:
    """Run full cross-view OOF evaluation, Soft-Voting fusion, calibration, and bootstrap."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)
    df_meta = pd.read_csv(AUTOCROP_CACHE_DIR / "autocrop_metadata.csv")

    print("\n[Phase D] Collecting single-model OOF predictions across views...", flush=True)
    single_oofs: Dict[str, Dict[str, pd.DataFrame]] = {
        "raw_on_raw": {},
        "raw_on_autocrop": {},
        "autocrop_on_autocrop": {},
        "autocrop_on_raw": {},
        "mixed_on_raw": {},
        "mixed_on_autocrop": {},
        "mixed_on_2view_tta": {},
    }

    for short_name, s24c_name in BACKBONE_SPECS:
        ac_name = f"s35g_autocrop_{short_name}_5fold"
        mx_name = f"s35g_mixed_{short_name}_5fold"

        # 1. Raw-trained (s24c)
        df_r_r = _align_oof(pd.read_csv(DEFAULT_EXP_DIR / s24c_name / "oof_predictions.csv"), df_splits)
        df_r_ac = _align_oof(_infer_5fold_oof_on_cache(s24c_name, AUTOCROP_CACHE_DIR, "eval_autocrop", df_splits, device), df_splits)

        # 2. AutoCrop-trained (s35g_autocrop)
        df_ac_ac = _align_oof(pd.read_csv(DEFAULT_EXP_DIR / ac_name / "oof_predictions.csv"), df_splits)
        df_ac_r = _align_oof(_infer_5fold_oof_on_cache(ac_name, RAW_CACHE_DIR, "eval_raw", df_splits, device), df_splits)

        # 3. Mixed-trained (s35g_mixed)
        df_mx_ac = _align_oof(pd.read_csv(DEFAULT_EXP_DIR / mx_name / "oof_predictions.csv"), df_splits)
        df_mx_r = _align_oof(_infer_5fold_oof_on_cache(mx_name, RAW_CACHE_DIR, "eval_raw", df_splits, device), df_splits)
        df_mx_tta = _build_soft_voting_oof([df_mx_r, df_mx_ac])

        single_oofs["raw_on_raw"][short_name] = df_r_r
        single_oofs["raw_on_autocrop"][short_name] = df_r_ac
        single_oofs["autocrop_on_autocrop"][short_name] = df_ac_ac
        single_oofs["autocrop_on_raw"][short_name] = df_ac_r
        single_oofs["mixed_on_raw"][short_name] = df_mx_r
        single_oofs["mixed_on_autocrop"][short_name] = df_mx_ac
        single_oofs["mixed_on_2view_tta"][short_name] = df_mx_tta

    summary: Dict[str, Any] = {
        "n_dev_pool": int(len(df_splits)),
        "autocrop_regime_counts": {k: int(v) for k, v in df_meta["regime"].value_counts().to_dict().items()},
        "autocrop_regime_by_dataset": {
            ds: {k: int(v) for k, v in grp["regime"].value_counts().to_dict().items()}
            for ds, grp in df_meta.groupby("dataset")
        },
        "single_models": {},
        "ensembles": {},
        "bootstrap_vs_raw_ensemble": {},
    }

    ensemble_oofs: Dict[str, pd.DataFrame] = {}
    for mode_key, model_dict in single_oofs.items():
        summary["single_models"][mode_key] = {}
        for short_name, df_m in model_dict.items():
            summary["single_models"][mode_key][short_name] = compute_oof_metrics(df_m)["overall"]

        df_ens = _build_soft_voting_oof([model_dict[s] for s, _ in BACKBONE_SPECS])
        df_ens.to_csv(SUMMARY_DIR / f"ensemble_oof_{mode_key}.csv", index=False)
        ensemble_oofs[mode_key] = df_ens
        summary["ensembles"][mode_key] = _evaluate_ensemble_suite(df_ens, df_meta)

    # Paired Cluster Bootstrap of every candidate ensemble against Raw Champion (raw_on_raw)
    base_ens = ensemble_oofs["raw_on_raw"]
    for mode_key, cand_ens in ensemble_oofs.items():
        if mode_key == "raw_on_raw":
            continue
        print(f"[Phase D] Running paired Cluster Bootstrap: {mode_key} vs raw_on_raw...", flush=True)
        summary["bootstrap_vs_raw_ensemble"][mode_key] = _paired_cluster_bootstrap(base_ens, cand_ens, n_boot=1000, seed=42)

    out_json = SUMMARY_DIR / "summary_08g.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Phase D] Saved full summary to {out_json}", flush=True)
    print("\n=== ENSEMBLE SUMMARY (Full Dev Pool n=6,924) ===", flush=True)
    for mode_key, res in summary["ensembles"].items():
        ov = res["overall"]
        pid = res["patient_id_pool"]
        cal = res["calibration_and_triage"]
        print(
            f"  {mode_key:22s} | sub_F1={ov['subtype_macro_f1']:.4f} (pid={pid['subtype_macro_f1']:.4f}) | "
            f"tri_F1={ov['triage_macro_f1']:.4f} | AUC={ov['triage_binary_roc_auc']:.4f} | "
            f"mel_Rec={ov['mel_recall']:.4f} | mel_Red={cal['frozen_thresh_mel_red_recall']:.4f} | "
            f"ben_Spec={cal['frozen_thresh_benign_non_red_spec']:.4f}",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Overnight Raw vs Auto-Crop vs Mixed 5-Fold Experiment")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "cache", "autocrop", "mixed", "eval"],
        help="Which phase to run (all phases are resumable).",
    )
    parser.add_argument("--workers", type=int, default=6, help="CPU workers for Phase A Auto-Crop cache.")
    args = parser.parse_args()

    t_start = time.time()
    if args.phase in ("all", "cache"):
        run_phase_a_cache(workers=args.workers)
    if args.phase in ("all", "autocrop"):
        run_training_suite("autocrop")
    if args.phase in ("all", "mixed"):
        run_training_suite("mixed")
    if args.phase in ("all", "eval"):
        run_phase_d_eval()

    print(f"\n[DONE] Total elapsed: {(time.time() - t_start)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
