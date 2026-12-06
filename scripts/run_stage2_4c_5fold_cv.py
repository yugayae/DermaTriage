"""Stage 2.4c: Full 5-Fold CV for All 5 Backbones using Optuna-Tuned Hyperparameters.

Reads artifacts/experiments/optuna/best_params_<short_name>.json for each backbone,
trains Full FT on all 5 folds (6,924 OOF images), saves weights, oof_predictions.csv,
oof_embeddings.npz, and metrics.json. Fully resumable.
"""

from __future__ import annotations

import gc
import json
import time
from typing import Any, Dict, List

import torch

from ml.training.experiment_runner import DEFAULT_EXP_DIR, ExperimentConfig, run_experiment

BACKBONES = [
    ("effnet_b0", "efficientnet_b0"),
    ("convnext_tiny", "convnext_tiny"),
    ("swin_tiny", "swin_tiny_patch4_window7_224"),
    ("dinov2_small", "vit_small_patch14_dinov2"),
    ("biomedclip", "biomedclip"),
]


def main() -> None:
    t0 = time.time()
    opt_dir = DEFAULT_EXP_DIR / "optuna"
    summary_path = DEFAULT_EXP_DIR / "stage2_4c_summary.json"
    results: List[Dict[str, Any]] = []

    for idx, (short_name, bb_name) in enumerate(BACKBONES, start=1):
        exp_name = f"s24c_{short_name}_5fold"
        exp_dir = DEFAULT_EXP_DIR / exp_name
        metrics_file = exp_dir / "metrics.json"
        emb_file = exp_dir / "oof_embeddings.npz"

        bp = json.loads((opt_dir / f"best_params_{short_name}.json").read_text(encoding="utf-8"))
        p = bp["best_params"]

        cfg_file = exp_dir / "config.json"
        params_match = False
        if cfg_file.exists():
            old_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            params_match = (
                old_cfg.get("loss_type") == p["loss_type"]
                and abs(float(old_cfg.get("lr", 0.0)) - float(p["lr"])) < 1e-9
                and abs(float(old_cfg.get("backbone_lr_mult", 0.0)) - float(p["backbone_lr_mult"])) < 1e-9
                and abs(float(old_cfg.get("weight_decay", 0.0)) - float(p["weight_decay"])) < 1e-9
                and abs(float(old_cfg.get("dropout", 0.0)) - float(p["dropout"])) < 1e-9
                and abs(float(old_cfg.get("lambda_triage", 0.0)) - float(p["lambda_triage"])) < 1e-9
            )

        if metrics_file.exists() and emb_file.exists() and params_match:
            print(f"[{idx}/5] [SKIP] {exp_name} already completed with identical Optuna params", flush=True)
            m = json.loads(metrics_file.read_text(encoding="utf-8"))
        else:
            if exp_dir.exists() and not params_match:
                print(f"[{idx}/5] [RETRAIN] Optuna best_params changed for {short_name}; clearing old fold checkpoints...", flush=True)
                for old_f in exp_dir.glob("*"):
                    if old_f.is_file():
                        old_f.unlink()
            print(
                f"\n=== [{idx}/5] Running {exp_name} ({bb_name}) with Optuna params: {p} ===",
                flush=True,
            )
            cfg = ExperimentConfig(
                exp_name=exp_name,
                backbone=bb_name,
                mode="fine_tuning",
                loss_type=p["loss_type"],
                augment_mode="strong",
                img_size=224,
                epochs=12,
                batch_size=32,
                lr=float(p["lr"]),
                backbone_lr_mult=float(p["backbone_lr_mult"]),
                weight_decay=float(p["weight_decay"]),
                dropout=float(p["dropout"]),
                lambda_triage=float(p["lambda_triage"]),
                label_smoothing=0.05,
                focal_gamma=2.0,
                class_weight_power=0.5,
                folds=[0, 1, 2, 3, 4],
                seed=42,
                patience=4,
                num_workers=2,
                use_amp=True,
                cache_dir="data/cache_320",
            )
            m = run_experiment(cfg)

        ov = m["overall"]
        results.append({
            "exp_name": exp_name,
            "short_name": short_name,
            "backbone": bb_name,
            "loss_type": p["loss_type"],
            "subtype_macro_f1": ov["subtype_macro_f1"],
            "subtype_balanced_acc": ov["subtype_balanced_acc"],
            "mel_recall": ov["mel_recall"],
            "mel_f1": ov["per_class_f1"]["mel"],
            "triage_macro_f1": ov["triage_macro_f1"],
            "triage_binary_roc_auc": ov["triage_binary_roc_auc"],
            "by_dataset": m["by_dataset"],
            "elapsed_sec": m["elapsed_sec"],
        })
        summary_path.write_text(
            json.dumps({"models": results, "total_elapsed_sec": round(time.time() - t0, 1)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== STAGE 2.4c COMPLETE (ALL 5 MODELS, 5-FOLD CV) ===", flush=True)
    for r in sorted(results, key=lambda x: x["subtype_macro_f1"], reverse=True):
        print(
            f"{r['short_name']:14s} | loss={r['loss_type']:11s} | sub_F1={r['subtype_macro_f1']:.4f} | "
            f"bal_acc={r['subtype_balanced_acc']:.4f} | mel_Rec={r['mel_recall']:.4f} | "
            f"tri_F1={r['triage_macro_f1']:.4f} | AUC={r['triage_binary_roc_auc']:.4f} | {r['elapsed_sec']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
