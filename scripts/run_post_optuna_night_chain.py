"""Master Post-Optuna Sequential GPU/CPU Night Pipeline for DermaTriage v1.0.

Executes in strict dependency order after Stage 2.4b Optuna TPE completes:
1. Stage 2.4c: Full 5-Fold CV for all 5 backbones with updated Optuna TPE parameters
2. Stage 2.4d: 5-Fold End-to-End Linear vs MLP-256 Head Ablation + 5-Fold 1920D H0..H4 Ablation
3. Stage 2.5:  Full 25-combination Fusion Matrix (5 singles + 10 pairs + 10 triples)
4. Stage 2.6:  Temperature Scaling Calibration, Thresholds, Prior Shift, Grouped Domain Probe & Soft Glasgow Shift
5. Stage 2.6c: 5-Fold Read-Only 1920D Embedding Space & Clustering Audit
6. Phase 3:    100% Dev Pool Retraining (CB-1 fix) + Unified ONNX Export + Dev-Pool k-NN Index + Final Ensemble Cache-vs-Raw Audit
7. Stage 3.5:  Two-Stage Patch-Anomaly Localizer (Auto-ROI Macro Crop) + 1,220 ISIC Unmapped OOD & Conformal Benchmark
8. Notebook:   Build & execute notebooks/08c_patch_localization_and_anomaly_autocrop.ipynb
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from ml.models.dermatriage_multitask import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUBTYPE_TO_IDX,
    TRIAGE_TO_IDX,
)
from ml.training.experiment_runner import DEFAULT_EXP_DIR, DEFAULT_SPLITS_CSV, PROJECT_ROOT


def run_step(title: str, module_or_script: str, is_module: bool = False) -> None:
    print(f"\n{'=' * 78}\n>>> STARTING: {title}\n{'=' * 78}", flush=True)
    t0 = time.time()
    cmd = [sys.executable, "-u", "-m", module_or_script] if is_module else [sys.executable, "-u", module_or_script]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {res.returncode}")
    print(f">>> COMPLETED: {title} in {time.time() - t0:.1f}s\n", flush=True)


def run_final_ensemble_cache320_vs_raw_audit() -> None:
    """Verify cache_320 vs data/raw/ originals on the final 3-model ensemble (MF-5 fix)."""
    print("\n>>> Running Final Ensemble cache_320 vs data/raw/ Verification (Fold 0, n=1,395)...", flush=True)
    df_all = pd.read_csv(DEFAULT_SPLITS_CSV)
    df_f0 = df_all[df_all["fold"] == 0].reset_index(drop=True)

    onnx_path = PROJECT_ROOT / "artifacts" / "models" / "smartphone_clinical" / "model.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

    def _prep(p: Path) -> np.ndarray:
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        t = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
        return ((t - mean) / std).astype(np.float32)

    sub_cache, tri_cache = [], []
    sub_raw, tri_raw = [], []
    for _, row in df_f0.iterrows():
        iid = str(row["image_id"])
        p_raw = PROJECT_ROOT / str(row["file_path"])
        p_cache = PROJECT_ROOT / "data" / "cache_320" / f"{iid}.jpg"
        sc, tc, _ = sess.run(None, {in_name: _prep(p_cache if p_cache.exists() else p_raw)})
        sr, tr, _ = sess.run(None, {in_name: _prep(p_raw)})
        sub_cache.append(sc[0])
        tri_cache.append(tc[0])
        sub_raw.append(sr[0])
        tri_raw.append(tr[0])

    sc_arr, tc_arr = np.stack(sub_cache), np.stack(tri_cache)
    sr_arr, tr_arr = np.stack(sub_raw), np.stack(tri_raw)
    ys = df_f0["subtype"].map(SUBTYPE_TO_IDX).values
    yt = df_f0["triage_3class"].map(TRIAGE_TO_IDX).values
    mal_bin = (yt == TRIAGE_TO_IDX["malignant"]).astype(int)
    mel_idx = SUBTYPE_TO_IDX["mel"]

    audit = {
        "n_samples_fold0": int(len(df_f0)),
        "mean_abs_prob_diff_subtype": round(float(np.mean(np.abs(sc_arr - sr_arr))), 5),
        "mean_abs_prob_diff_triage": round(float(np.mean(np.abs(tc_arr - tr_arr))), 5),
        "cache_320_sub_macro_f1": round(float(f1_score(ys, sc_arr.argmax(axis=1), average="macro", zero_division=0)), 4),
        "raw_sub_macro_f1": round(float(f1_score(ys, sr_arr.argmax(axis=1), average="macro", zero_division=0)), 4),
        "cache_320_triage_auc": round(float(roc_auc_score(mal_bin, tc_arr[:, TRIAGE_TO_IDX["malignant"]])), 4),
        "raw_triage_auc": round(float(roc_auc_score(mal_bin, tr_arr[:, TRIAGE_TO_IDX["malignant"]])), 4),
        "cache_320_mel_recall": round(float(recall_score(ys == mel_idx, sc_arr.argmax(axis=1) == mel_idx, zero_division=0)), 4),
        "raw_mel_recall": round(float(recall_score(ys == mel_idx, sr_arr.argmax(axis=1) == mel_idx, zero_division=0)), 4),
    }
    (DEFAULT_EXP_DIR / "final_ensemble_cache_vs_raw.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved final_ensemble_cache_vs_raw.json:", json.dumps(audit, ensure_ascii=False), flush=True)


def main() -> None:
    t0 = time.time()
    run_step("Stage 2.4c: Full 5-Fold CV with Optuna TPE Hyperparameters", "scripts/run_stage2_4c_5fold_cv.py")
    run_step("Stage 2.5: 25-Combination Fusion Matrix (5-Fold OOF)", "scripts/run_stage2_5_fusion_matrix.py")
    run_step("Stage 2.6: Calibration, Thresholds, Prior Shift, Grouped Domain Probe & Soft Glasgow Shift", "scripts/run_stage2_6_calibration_and_audit.py")
    run_step("Stage 2.4d: 5-Fold Linear vs MLP-256 Head Ablation & 1920D H0..H4 Comparison", "ml.training.mlp_head_ablation", is_module=True)
    run_step("Stage 2.6c: 5-Fold Read-Only 1920D Embedding Space & Clustering Audit", "ml.explainability.embedding_space_audit", is_module=True)
    run_step("Phase 3: 100% Dev Pool Retraining (CB-1) + Unified ONNX Export + Dev-Pool k-NN Index", "scripts/export_phase3_onnx_and_knn.py")
    run_final_ensemble_cache320_vs_raw_audit()
    run_step("Stage 3.5: Two-Stage Patch-Anomaly Localizer (Auto-Crop) & 1,220 ISIC Unmapped OOD Benchmark", "scripts/run_stage3_5_patch_localization_and_anomaly.py")
    run_step("Build & Execute Notebook 08c", "scripts/build_and_execute_notebook_08c.py")
    print(f"\n{'=' * 78}\nALL POST-OPTUNA NIGHT PIPELINE STEPS COMPLETED IN {(time.time() - t0)/60.0:.1f} MIN\n{'=' * 78}", flush=True)


if __name__ == "__main__":
    main()
