"""Stage 2.4b: Optuna Hyperparameter Tuning for All 5 Backbones (Full FT, Fold 0).

Features:
- Fair identical search space across all 5 backbones:
  lr, backbone_lr_mult, weight_decay, dropout, loss_type (weighted_ce/focal), lambda_triage
- Trial 0 enqueued with Stage 2.4a verified defaults (guarantees >= baseline quality)
- MedianPruner (prunes weak trials at epoch 4+)
- Inter-trial early stopping callback (stops study after 5 consecutive trials without improvement)
- Persistent SQLite + CSV + JSON logging in artifacts/experiments/optuna/
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score
from torch.utils.data import DataLoader

from ml.models.dermatriage_multitask import SUBTYPE_TO_IDX, DermaTriageMultiTaskNet
from ml.training.experiment_runner import (
    DEFAULT_EXP_DIR,
    DEFAULT_SPLITS_CSV,
    PROJECT_ROOT,
    DermaTriageDataset,
    _predict_loader,
    build_criteria,
    build_transforms,
    seed_everything,
)

BACKBONES = [
    ("effnet_b0", "efficientnet_b0"),
    ("convnext_tiny", "convnext_tiny"),
    ("swin_tiny", "swin_tiny_patch4_window7_224"),
    ("dinov2_small", "vit_small_patch14_dinov2"),
    ("biomedclip", "biomedclip"),
]

OPTUNA_DIR = DEFAULT_EXP_DIR / "optuna"
MAX_TRIALS = 15
TRIAL_PATIENCE = 5
EPOCHS_PER_TRIAL = 10
EPOCH_PATIENCE = 3


class NoImprovementStopCallback:
    """Stop an Optuna study only if `patience` consecutive COMPLETE trials after startup fail to improve."""

    def __init__(self, patience: int = 8, n_startup_trials: int = 5):
        self.patience = patience
        self.n_startup_trials = n_startup_trials
        self.best_value: float = -1.0
        self.no_improve: int = 0
        self.completed_seen: int = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        # Never count PRUNED trials as non-improving iterations; let TPE explore full budget.
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None:
            self.completed_seen += 1
            if trial.value > self.best_value + 1e-5:
                self.best_value = trial.value
                self.no_improve = 0
            elif self.completed_seen > self.n_startup_trials:
                self.no_improve += 1
        if self.no_improve >= self.patience:
            print(
                f"  -> Early-stopping study '{study.study_name}': "
                f"{self.no_improve} consecutive completed TPE trials without improvement (best={self.best_value:.4f})",
                flush=True,
            )
            study.stop()


def run_optuna_for_backbone(short_name: str, bb_name: str, df_all: pd.DataFrame, bb_idx: int = 0) -> Dict[str, Any]:
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    best_json_path = OPTUNA_DIR / f"best_params_{short_name}.json"
    if best_json_path.exists():
        existing = json.loads(best_json_path.read_text(encoding="utf-8"))
        if existing.get("n_trials_run", 0) >= MAX_TRIALS and existing.get("tpe_completed", False):
            print(f"[SKIP] {short_name}: already completed {existing['n_trials_run']} full TPE trials", flush=True)
            return existing
        print(
            f"[RESUME] {short_name}: expanding from {existing.get('n_trials_run', 0)} to {MAX_TRIALS} trials with Bayesian TPE...",
            flush=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cache_path = PROJECT_ROOT / "data" / "cache_320"

    train_df = df_all[df_all["fold"] != 0].reset_index(drop=True)
    val_df = df_all[df_all["fold"] == 0].reset_index(drop=True)
    train_tf, val_tf = build_transforms(bb_name, img_size=224, augment_mode="strong")
    train_ds = DermaTriageDataset(train_df, transform=train_tf, cache_dir=cache_path)
    val_ds = DermaTriageDataset(val_df, transform=val_tf, cache_dir=cache_path)

    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        pin_memory=use_amp,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=use_amp,
        persistent_workers=True,
    )

    storage_url = f"sqlite:///{(OPTUNA_DIR / f'study_{short_name}.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=42 + bb_idx * 97, n_startup_trials=5, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=4)
    study = optuna.create_study(
        study_name=f"s24b_{short_name}",
        direction="maximize",
        storage=storage_url,
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )

    # Enqueue Stage 2.4a verified defaults as Trial 0 if study is empty
    if len(study.trials) == 0:
        study.enqueue_trial({
            "lr": 3e-4,
            "backbone_lr_mult": 0.1,
            "weight_decay": 1e-2,
            "dropout": 0.2,
            "loss_type": "weighted_ce",
            "lambda_triage": 0.5,
        })

    def objective(trial: optuna.Trial) -> float:
        t_trial = time.time()
        seed_everything(42 + trial.number)

        lr = trial.suggest_float("lr", 1e-4, 1e-3, log=True)
        bb_mult = trial.suggest_categorical("backbone_lr_mult", [0.05, 0.1, 0.2])
        wd = trial.suggest_float("weight_decay", 1e-4, 5e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.4, step=0.05)
        loss_type = trial.suggest_categorical("loss_type", ["weighted_ce", "focal"])
        lambda_triage = trial.suggest_categorical("lambda_triage", [0.3, 0.5, 0.8, 1.0])

        model = DermaTriageMultiTaskNet(
            backbone_name=bb_name,
            pretrained=True,
            dropout=dropout,
            img_size=224,
        ).to(device)
        model.set_training_mode("fine_tuning")

        crit_sub, crit_tri = build_criteria(
            loss_type, train_df, label_smoothing=0.05, focal_gamma=2.0, power=0.5, device=device
        )

        head_params = list(model.classifier_subtype.parameters()) + list(model.classifier_triage.parameters())
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * bb_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=wd,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_PER_TRIAL)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        best_combo = -1.0
        best_sub_f1 = 0.0
        best_tri_f1 = 0.0
        best_mel_rec = 0.0
        no_imp_ep = 0
        mel_idx = SUBTYPE_TO_IDX["mel"]

        try:
            for epoch in range(1, EPOCHS_PER_TRIAL + 1):
                model.train()
                for imgs, y_sub, y_tri, _ in train_loader:
                    imgs = imgs.to(device, non_blocking=True)
                    y_sub = y_sub.to(device, non_blocking=True)
                    y_tri = y_tri.to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    if use_amp and scaler is not None:
                        with torch.amp.autocast("cuda"):
                            l_sub, l_tri, _ = model(imgs)
                            loss = crit_sub(l_sub, y_sub) + lambda_triage * crit_tri(l_tri, y_tri)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        l_sub, l_tri, _ = model(imgs)
                        loss = crit_sub(l_sub, y_sub) + lambda_triage * crit_tri(l_tri, y_tri)
                        loss.backward()
                        optimizer.step()

                scheduler.step()

                sub_p, tri_p, _, sub_t, tri_t, _ = _predict_loader(model, val_loader, device, use_amp)
                val_sub_f1 = float(f1_score(sub_t, sub_p.argmax(axis=1), average="macro", zero_division=0))
                val_tri_f1 = float(f1_score(tri_t, tri_p.argmax(axis=1), average="macro", zero_division=0))
                val_mel_rec = float(recall_score(sub_t == mel_idx, sub_p.argmax(axis=1) == mel_idx, zero_division=0))
                combo = 0.5 * val_sub_f1 + 0.5 * val_tri_f1

                if combo > best_combo:
                    best_combo = combo
                    best_sub_f1 = val_sub_f1
                    best_tri_f1 = val_tri_f1
                    best_mel_rec = val_mel_rec
                    no_imp_ep = 0
                else:
                    no_imp_ep += 1

                trial.report(combo, step=epoch)
                if trial.should_prune():
                    print(
                        f"  [{short_name} | T{trial.number:02d}] PRUNED at ep {epoch} (combo={combo:.4f}, {time.time()-t_trial:.0f}s)",
                        flush=True,
                    )
                    raise optuna.TrialPruned()

                if no_imp_ep >= EPOCH_PATIENCE:
                    break
        finally:
            del model, optimizer, scheduler, scaler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        trial.set_user_attr("sub_macro_f1", round(best_sub_f1, 4))
        trial.set_user_attr("tri_macro_f1", round(best_tri_f1, 4))
        trial.set_user_attr("mel_recall", round(best_mel_rec, 4))
        print(
            f"  [{short_name} | T{trial.number:02d}] DONE combo={best_combo:.4f} "
            f"(sub_F1={best_sub_f1:.4f}, tri_F1={best_tri_f1:.4f}, mel_Rec={best_mel_rec:.4f}, "
            f"loss={loss_type}, lr={lr:.1e}, mult={bb_mult}, lam={lambda_triage}, {time.time()-t_trial:.0f}s)",
            flush=True,
        )
        return best_combo

    print(f"\n================ OPTUNA: {short_name} ({bb_name}) ================", flush=True)
    t0_bb = time.time()
    stop_cb = NoImprovementStopCallback(patience=10, n_startup_trials=5)
    remaining = max(0, MAX_TRIALS - len(study.trials))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[stop_cb])

    # Export trials CSV + best params JSON
    trials_df = study.trials_dataframe()
    trials_df.to_csv(OPTUNA_DIR / f"trials_{short_name}.csv", index=False)

    best_t = study.best_trial
    n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    result = {
        "short_name": short_name,
        "backbone": bb_name,
        "n_trials_run": len(study.trials),
        "n_trials_complete": n_complete,
        "n_trials_pruned": sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED),
        "n_startup_trials": 5,
        "tpe_completed": True,
        "best_trial_number": best_t.number,
        "best_combo_score": round(float(best_t.value), 4),
        "best_sub_macro_f1": best_t.user_attrs.get("sub_macro_f1"),
        "best_tri_macro_f1": best_t.user_attrs.get("tri_macro_f1"),
        "best_mel_recall": best_t.user_attrs.get("mel_recall"),
        "best_params": best_t.params,
        "elapsed_sec": round(time.time() - t0_bb, 1),
    }
    best_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Best for {short_name}: combo={result['best_combo_score']} | params={result['best_params']}", flush=True)

    # Explicitly release DataLoader references before moving to the next backbone
    train_loader = None
    val_loader = None
    train_ds = None
    val_ds = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    t0 = time.time()
    df_all = pd.read_csv(DEFAULT_SPLITS_CSV)
    all_results: List[Dict[str, Any]] = []

    for bb_idx, (short_name, bb_name) in enumerate(BACKBONES):
        res = run_optuna_for_backbone(short_name, bb_name, df_all, bb_idx=bb_idx)
        all_results.append(res)
        summary_path = DEFAULT_EXP_DIR / "stage2_4b_optuna_summary.json"
        summary_path.write_text(
            json.dumps({"studies": all_results, "total_elapsed_sec": round(time.time() - t0, 1)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print("\n=== STAGE 2.4b OPTUNA COMPLETE (ALL 5 BACKBONES) ===", flush=True)
    for r in all_results:
        print(
            f"{r['short_name']:14s} | trials={r['n_trials_run']:2d} (pruned={r['n_trials_pruned']:2d}) | "
            f"combo={r['best_combo_score']:.4f} | sub_F1={r['best_sub_macro_f1']} | "
            f"tri_F1={r['best_tri_macro_f1']} | mel_Rec={r['best_mel_recall']} | {r['best_params']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
