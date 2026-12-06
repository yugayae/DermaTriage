"""Stage 2.3: Loss & Augmentation Ablation on Baseline (EfficientNet-B0, 5-Fold CV).

Runs:
1. exp02_effnet_b0_wce_basic   (Weighted Cross-Entropy + basic augs)
2. exp03_effnet_b0_focal_basic (Class-Weighted Focal Loss + basic augs)
3. exp04_effnet_b0_<best>_strong (Best loss from exp02/exp03 + strong augs)
"""

from __future__ import annotations

import json
from pathlib import Path

from ml.training.experiment_runner import DEFAULT_EXP_DIR, ExperimentConfig, run_experiment


def _common_kwargs(exp_name: str, loss_type: str, augment_mode: str) -> ExperimentConfig:
    return ExperimentConfig(
        exp_name=exp_name,
        backbone="efficientnet_b0",
        mode="fine_tuning",
        loss_type=loss_type,
        augment_mode=augment_mode,
        img_size=224,
        epochs=12,
        batch_size=32,
        lr=3e-4,
        backbone_lr_mult=0.1,
        weight_decay=1e-2,
        dropout=0.2,
        lambda_triage=0.5,
        label_smoothing=0.05,
        focal_gamma=2.0,
        class_weight_power=0.5,
        folds=[0, 1, 2, 3, 4],
        seed=42,
        patience=4,
        num_workers=4,
        use_amp=True,
        cache_dir="data/cache_320",
    )


def _score(metrics: dict) -> float:
    ov = metrics["overall"]
    return 0.4 * ov["subtype_macro_f1"] + 0.3 * ov["triage_macro_f1"] + 0.3 * ov["mel_recall"]


def main() -> None:
    print("=== [1/3] Running exp02_effnet_b0_wce_basic ===", flush=True)
    m_wce = run_experiment(_common_kwargs("exp02_effnet_b0_wce_basic", "weighted_ce", "basic"))

    print("\n=== [2/3] Running exp03_effnet_b0_focal_basic ===", flush=True)
    m_focal = run_experiment(_common_kwargs("exp03_effnet_b0_focal_basic", "focal", "basic"))

    if _score(m_wce) >= _score(m_focal):
        best_loss = "weighted_ce"
        best_tag = "wce"
    else:
        best_loss = "focal"
        best_tag = "focal"

    exp04_name = f"exp04_effnet_b0_{best_tag}_strong"
    print(f"\n=== [3/3] Best loss={best_loss}. Running {exp04_name} ===", flush=True)
    m_strong = run_experiment(_common_kwargs(exp04_name, best_loss, "strong"))

    # Load baseline exp01 for comparison table
    m_base = json.loads((DEFAULT_EXP_DIR / "exp01_baseline_effnet_b0_ce_basic" / "metrics.json").read_text(encoding="utf-8"))

    summary = {
        "best_loss_basic": best_loss,
        "exp04_name": exp04_name,
        "comparison": {
            "exp01_baseline_ce_basic": m_base["overall"],
            "exp02_wce_basic": m_wce["overall"],
            "exp03_focal_basic": m_focal["overall"],
            exp04_name: m_strong["overall"],
        },
    }
    out_path = DEFAULT_EXP_DIR / "stage2_3_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 2.3 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
