"""Stage 2.4a: 5 Backbones x 3 Training Regimes Screening on Fold 0 (15 runs).

Backbones:
1. efficientnet_b0               (CNN, ImageNet-1k, ~5.3M)
2. convnext_tiny                 (Modern CNN, ImageNet-1k, ~28.6M)
3. swin_tiny_patch4_window7_224  (Hierarchical ViT, ImageNet-1k, ~28.3M)
4. vit_small_patch14_dinov2      (Self-supervised ViT, LVD-142M, ~22.1M)
5. biomedclip                    (Medical ViT-B/16, PMC-15M, ~86M)

Regimes:
- feature_extraction (frozen backbone, lr=1e-3)
- partial_ft         (top ~35% backbone unfrozen, lr_head=5e-4, lr_bb=5e-5)
- fine_tuning        (100% backbone unfrozen, lr_head=3e-4, lr_bb=3e-5)

Standard from Stage 2.3: Weighted Cross-Entropy + strong augmentations.
"""

from __future__ import annotations

import gc
import json
import time

import torch

from ml.training.experiment_runner import DEFAULT_EXP_DIR, ExperimentConfig, run_experiment

BACKBONES = [
    ("effnet_b0", "efficientnet_b0"),
    ("convnext_tiny", "convnext_tiny"),
    ("swin_tiny", "swin_tiny_patch4_window7_224"),
    ("dinov2_small", "vit_small_patch14_dinov2"),
    ("biomedclip", "biomedclip"),
]

REGIMES = [
    ("fe", "feature_extraction", 1e-3, 1.0),
    ("partial_ft", "partial_ft", 5e-4, 0.1),
    ("full_ft", "fine_tuning", 3e-4, 0.1),
]


def main() -> None:
    t0 = time.time()
    summary_path = DEFAULT_EXP_DIR / "stage2_4a_summary.json"
    results = []
    if summary_path.exists():
        try:
            results = json.loads(summary_path.read_text(encoding="utf-8")).get("runs", [])
        except Exception:
            results = []
    done_names = {r["exp_name"] for r in results}

    total_runs = len(BACKBONES) * len(REGIMES)
    run_idx = 0

    for short_name, bb_name in BACKBONES:
        for reg_tag, mode, lr, bb_mult in REGIMES:
            run_idx += 1
            exp_name = f"s24a_{short_name}_{reg_tag}"
            metrics_file = DEFAULT_EXP_DIR / exp_name / "metrics.json"
            if exp_name in done_names and metrics_file.exists():
                print(f"[{run_idx:02d}/{total_runs}] Skipping already completed {exp_name}", flush=True)
                continue

            print(f"\n=== [{run_idx:02d}/{total_runs}] Running {exp_name} ({bb_name} | {mode}) ===", flush=True)
            cfg = ExperimentConfig(
                exp_name=exp_name,
                backbone=bb_name,
                mode=mode,
                loss_type="weighted_ce",
                augment_mode="strong",
                img_size=224,
                epochs=12,
                batch_size=32,
                lr=lr,
                backbone_lr_mult=bb_mult,
                weight_decay=1e-2,
                dropout=0.2,
                lambda_triage=0.5,
                label_smoothing=0.05,
                class_weight_power=0.5,
                folds=[0],
                seed=42,
                patience=4,
                num_workers=4,
                use_amp=True,
                cache_dir="data/cache_320",
            )
            m = run_experiment(cfg)
            ov = m["overall"]
            results.append({
                "exp_name": exp_name,
                "short_name": short_name,
                "backbone": bb_name,
                "regime": reg_tag,
                "mode": mode,
                "subtype_macro_f1": ov["subtype_macro_f1"],
                "subtype_balanced_acc": ov["subtype_balanced_acc"],
                "mel_recall": ov["mel_recall"],
                "mel_f1": ov["per_class_f1"]["mel"],
                "triage_macro_f1": ov["triage_macro_f1"],
                "triage_binary_roc_auc": ov["triage_binary_roc_auc"],
                "elapsed_sec": m["elapsed_sec"],
            })
            # Checkpoint summary after every run so progress is never lost
            summary_path.write_text(
                json.dumps({"runs": results, "total_elapsed_sec": round(time.time() - t0, 1)}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n=== STAGE 2.4a COMPLETE (15 RUNS) ===", flush=True)
    for r in results:
        print(
            f"{r['exp_name']:28s} | sub_F1={r['subtype_macro_f1']:.4f} | "
            f"bal_acc={r['subtype_balanced_acc']:.4f} | mel_Rec={r['mel_recall']:.4f} | "
            f"tri_F1={r['triage_macro_f1']:.4f} | AUC={r['triage_binary_roc_auc']:.4f} | {r['elapsed_sec']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
