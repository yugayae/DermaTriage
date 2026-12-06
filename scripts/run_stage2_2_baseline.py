"""Stage 2.2: Train Official Baseline (EfficientNet-B0, Fine-Tuning, CE, Basic Augs, 5-Fold CV)."""

from __future__ import annotations

import json

from ml.training.experiment_runner import ExperimentConfig, run_experiment


def main() -> None:
    cfg = ExperimentConfig(
        exp_name="exp01_baseline_effnet_b0_ce_basic",
        backbone="efficientnet_b0",
        mode="fine_tuning",
        loss_type="ce",
        augment_mode="basic",
        img_size=224,
        epochs=12,
        batch_size=32,
        lr=3e-4,
        backbone_lr_mult=0.1,
        weight_decay=1e-2,
        dropout=0.2,
        lambda_triage=0.5,
        label_smoothing=0.05,
        folds=[0, 1, 2, 3, 4],
        seed=42,
        patience=4,
        num_workers=4,
        use_amp=True,
        cache_dir="data/cache_320",
    )
    metrics = run_experiment(cfg)
    print("\n=== STAGE 2.2 BASELINE 5-FOLD OOF SUMMARY ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
