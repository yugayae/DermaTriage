"""Stage 2.5: Full Fusion / Ensemble Matrix (5 Singles + All 10 Pairs + All 10 Triples).

Why probability/logit fusion instead of cross-fold fine-tuned embedding concatenation:
- Each fold's fine-tuned backbone (fold_0_best.pt .. fold_4_best.pt) learns an
  independent latent rotation/coordinate basis; concatenating OOF embeddings across
  different fold checkpoints mixes incompatible coordinate spaces.
- Out-of-fold probabilities from `oof_predictions.csv` live in the canonical aligned
  class space (6 subtypes + 3 triage zones) and are 100% leak-free.

Evaluates:
- All 5 single models (5-Fold OOF from Stage 2.4c)
- All C(5, 2) = 10 pairs (soft-voting probability fusion)
- All C(5, 3) = 10 triples (soft-voting probability fusion)
Also retains real PyTorch CPU single-image latency measurements.
"""

from __future__ import annotations

import itertools
import json
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ml.models.dermatriage_multitask import SUBTYPE_CLASSES, TRIAGE_CLASSES
from ml.training.experiment_runner import DEFAULT_EXP_DIR, DEFAULT_SPLITS_CSV, compute_oof_metrics

BACKBONES = [
    ("effnet_b0", "efficientnet_b0"),
    ("convnext_tiny", "convnext_tiny"),
    ("swin_tiny", "swin_tiny_patch4_window7_224"),
    ("dinov2_small", "vit_small_patch14_dinov2"),
    ("biomedclip", "biomedclip"),
]

# Real PyTorch FP32 single-image CPU latencies measured in this workspace
MEASURED_CPU_MS = {
    "effnet_b0": 19.6,
    "convnext_tiny": 41.6,
    "swin_tiny": 48.8,
    "dinov2_small": 42.4,
    "biomedclip": 115.8,
}


def load_aligned_oofs(df_splits: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load and align 5-Fold OOF probability matrices (sub_probs, tri_probs) by image_id."""
    target_ids = df_splits["image_id"].astype(str).tolist()
    sub_cols = [f"prob_{c}" for c in SUBTYPE_CLASSES]
    tri_cols = [f"prob_{c}" for c in TRIAGE_CLASSES]

    oofs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for short_name, _ in BACKBONES:
        df_oof = pd.read_csv(DEFAULT_EXP_DIR / f"s24c_{short_name}_5fold" / "oof_predictions.csv")
        df_oof["image_id"] = df_oof["image_id"].astype(str)
        df_oof = df_oof.set_index("image_id").loc[target_ids].reset_index()
        oofs[short_name] = (
            df_oof[sub_cols].values.astype(np.float64),
            df_oof[tri_cols].values.astype(np.float64),
        )
    return oofs


def eval_prob_fusion(
    combo: Tuple[str, ...],
    oofs: Dict[str, Tuple[np.ndarray, np.ndarray]],
    df_splits: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate equal-weight probability fusion for a given subset of models."""
    sub_p = np.mean([oofs[name][0] for name in combo], axis=0)
    tri_p = np.mean([oofs[name][1] for name in combo], axis=0)

    df_fused = pd.DataFrame({
        "image_id": df_splits["image_id"].values,
        "dataset": df_splits["dataset"].values,
        "fold": df_splits["fold"].values,
        "true_subtype": df_splits["subtype"].values,
        "pred_subtype": [SUBTYPE_CLASSES[i] for i in sub_p.argmax(axis=1)],
        "true_triage": df_splits["triage_3class"].values,
        "pred_triage": [TRIAGE_CLASSES[i] for i in tri_p.argmax(axis=1)],
        "prob_malignant": tri_p[:, 0],
    })
    return compute_oof_metrics(df_fused)["overall"]


def main() -> None:
    t0 = time.time()
    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)
    oofs = load_aligned_oofs(df_splits)
    names = [s for s, _ in BACKBONES]

    rows: List[Dict[str, Any]] = []

    for n_models, group_name in [(1, "1_single"), (2, "2_pair"), (3, "3_triple")]:
        for combo in itertools.combinations(names, n_models):
            ov = eval_prob_fusion(combo, oofs, df_splits)
            label = " + ".join(combo)
            est_ms = round(sum(MEASURED_CPU_MS[n] for n in combo), 1)
            rows.append({
                "group": group_name,
                "n_models": n_models,
                "combo": label,
                "est_cpu_ms": est_ms,
                "sub_Macro_F1": ov["subtype_macro_f1"],
                "Bal_Acc": ov["subtype_balanced_acc"],
                "mel_Recall": ov["mel_recall"],
                "mel_F1": ov["per_class_f1"]["mel"],
                "tri_Macro_F1": ov["triage_macro_f1"],
                "Triage_ROC_AUC": ov["triage_binary_roc_auc"],
            })

    df_res = pd.DataFrame(rows).sort_values("sub_Macro_F1", ascending=False).reset_index(drop=True)
    df_res.to_csv(DEFAULT_EXP_DIR / "stage2_5_fusion_table.csv", index=False)

    summary = {
        "fusion_method": "aligned_5fold_oof_probability_fusion",
        "cpu_latency_ms_pytorch_fp32": MEASURED_CPU_MS,
        "best_single": df_res[df_res["n_models"] == 1].iloc[0].to_dict(),
        "best_pair": df_res[df_res["n_models"] == 2].iloc[0].to_dict(),
        "best_triple": df_res[df_res["n_models"] == 3].iloc[0].to_dict(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (DEFAULT_EXP_DIR / "stage2_5_fusion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== STAGE 2.5 FUSION MATRIX (5 SINGLES + 10 PAIRS + 10 TRIPLES) ===")
    print(df_res.to_string(index=False))
    print("\n=== BEST BY GROUP ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
