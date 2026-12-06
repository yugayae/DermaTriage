"""DermaTriage (v1.0) Reproducible Multi-Task Experiment Runner (Phase 2).

Handles:
- Deterministic seeding
- Canonical preprocessing & basic/strong augmentations
- Loss selection (ce, weighted_ce, focal) computed strictly on each fold's train split
- Mixed-precision (AMP) training on CUDA with differential learning rates
- Full artifact logging: config.json, fold_<k>_best.pt, history_fold_<k>.csv,
  oof_predictions.csv, oof_embeddings.npz, metrics.json (with per-dataset breakdown)
"""

from __future__ import annotations

import gc
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.models.dermatriage_multitask import (
    SUBTYPE_CLASSES,
    SUBTYPE_TO_IDX,
    TRIAGE_CLASSES,
    TRIAGE_TO_IDX,
    DermaTriageMultiTaskNet,
    get_backbone_norm_stats,
)
from ml.models.losses import ClassWeightedFocalLoss, compute_class_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
DEFAULT_EXP_DIR = PROJECT_ROOT / "artifacts" / "experiments"


def seed_everything(seed: int = 42) -> None:
    """Fix all RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ExperimentConfig:
    """Serializable configuration for a single DermaTriage Phase 2 experiment."""

    exp_name: str
    backbone: str = "efficientnet_b0"
    mode: str = "fine_tuning"  # 'fine_tuning' | 'feature_extraction'
    loss_type: str = "ce"  # 'ce' | 'weighted_ce' | 'focal'
    augment_mode: str = "basic"  # 'basic' | 'strong'
    img_size: int = 224
    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-4
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-2
    dropout: float = 0.2
    lambda_triage: float = 0.5
    label_smoothing: float = 0.05
    focal_gamma: float = 2.0
    class_weight_power: float = 0.5
    folds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    seed: int = 42
    patience: int = 4
    num_workers: int = 4
    use_amp: bool = True
    cache_dir: Optional[str] = "data/cache_320"  # Used for Dev Pool training speed; tests always use originals
    secondary_cache_dir: Optional[str] = None  # Optional second view (e.g. Auto-Crop) for Mixed multi-scale training
    secondary_cache_prob: float = 0.0  # Probability of sampling secondary_cache_dir per train item
    val_cache_dir: Optional[str] = None  # Optional explicit cache_dir for validation (defaults to cache_dir)
    max_train_samples: Optional[int] = None  # For quick smoke tests only
    max_val_samples: Optional[int] = None
    head_type: str = "linear"  # 'linear' | 'mlp_256'
    hidden_dim: int = 256


def build_transforms(
    backbone_name: str,
    img_size: int = 224,
    augment_mode: str = "basic",
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, val_transform) with canonical normalization."""
    mean, std = get_backbone_norm_stats(backbone_name)

    if augment_mode == "basic":
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    elif augment_mode == "strong":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        raise ValueError(f"Unknown augment_mode: {augment_mode}")

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf


class DermaTriageDataset(Dataset):
    """Dataset reading image paths and multi-task labels from a split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path = PROJECT_ROOT,
        transform: Optional[transforms.Compose] = None,
        cache_dir: Optional[Path] = None,
        secondary_cache_dir: Optional[Path] = None,
        secondary_cache_prob: float = 0.0,
    ):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform
        self.cache_dir = cache_dir
        self.secondary_cache_dir = secondary_cache_dir
        self.secondary_cache_prob = float(secondary_cache_prob)
        self.file_paths = self.df["file_path"].tolist()
        self.subtype_labels = [SUBTYPE_TO_IDX[s] for s in self.df["subtype"]]
        self.triage_labels = [TRIAGE_TO_IDX[t] for t in self.df["triage_3class"]]
        self.image_ids = self.df["image_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, str]:
        img_id = self.image_ids[idx]
        active_cache = self.cache_dir
        if (
            self.secondary_cache_dir is not None
            and self.secondary_cache_prob > 0.0
            and random.random() < self.secondary_cache_prob
        ):
            active_cache = self.secondary_cache_dir

        if active_cache is not None:
            cached_path = active_cache / f"{img_id}.jpg"
            img_path = cached_path if cached_path.exists() else (self.root_dir / self.file_paths[idx])
        else:
            img_path = self.root_dir / self.file_paths[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.subtype_labels[idx], self.triage_labels[idx], img_id


def build_criteria(
    loss_type: str,
    train_df: pd.DataFrame,
    label_smoothing: float = 0.05,
    focal_gamma: float = 2.0,
    power: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, nn.Module]:
    """Construct (subtype_criterion, triage_criterion) strictly from train_df counts."""
    if loss_type == "ce":
        return (
            nn.CrossEntropyLoss(label_smoothing=label_smoothing),
            nn.CrossEntropyLoss(label_smoothing=label_smoothing),
        )

    sub_counts = train_df["subtype"].value_counts().to_dict()
    tri_counts = train_df["triage_3class"].value_counts().to_dict()
    sub_w = compute_class_weights(sub_counts, SUBTYPE_CLASSES, power=power).to(device)
    tri_w = compute_class_weights(tri_counts, TRIAGE_CLASSES, power=power).to(device)

    if loss_type == "weighted_ce":
        return (
            nn.CrossEntropyLoss(weight=sub_w, label_smoothing=label_smoothing),
            nn.CrossEntropyLoss(weight=tri_w, label_smoothing=label_smoothing),
        )
    if loss_type == "focal":
        return (
            ClassWeightedFocalLoss(alpha=sub_w, gamma=focal_gamma, label_smoothing=label_smoothing),
            ClassWeightedFocalLoss(alpha=tri_w, gamma=focal_gamma, label_smoothing=label_smoothing),
        )
    raise ValueError(f"Unknown loss_type: {loss_type}")


def compute_oof_metrics(df_oof: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall and per-dataset metrics from OOF predictions DataFrame."""
    y_sub_true = df_oof["true_subtype"].map(SUBTYPE_TO_IDX).values
    y_sub_pred = df_oof["pred_subtype"].map(SUBTYPE_TO_IDX).values
    y_tri_true = df_oof["true_triage"].map(TRIAGE_TO_IDX).values
    y_tri_pred = df_oof["pred_triage"].map(TRIAGE_TO_IDX).values

    mel_idx = SUBTYPE_TO_IDX["mel"]
    mel_recall = float(recall_score(y_sub_true == mel_idx, y_sub_pred == mel_idx, zero_division=0))

    y_mal_bin = (y_tri_true == TRIAGE_TO_IDX["malignant"]).astype(int)
    p_mal = df_oof["prob_malignant"].values
    triage_roc_auc = (
        float(roc_auc_score(y_mal_bin, p_mal))
        if len(np.unique(y_mal_bin)) == 2
        else float("nan")
    )

    per_class_f1 = f1_score(
        y_sub_true, y_sub_pred, labels=list(range(len(SUBTYPE_CLASSES))), average=None, zero_division=0
    )
    per_class_recall = recall_score(
        y_sub_true, y_sub_pred, labels=list(range(len(SUBTYPE_CLASSES))), average=None, zero_division=0
    )

    overall = {
        "n_samples": int(len(df_oof)),
        "subtype_macro_f1": round(float(f1_score(y_sub_true, y_sub_pred, average="macro", zero_division=0)), 4),
        "subtype_balanced_acc": round(float(balanced_accuracy_score(y_sub_true, y_sub_pred)), 4),
        "mel_recall": round(mel_recall, 4),
        "triage_macro_f1": round(float(f1_score(y_tri_true, y_tri_pred, average="macro", zero_division=0)), 4),
        "triage_binary_roc_auc": round(triage_roc_auc, 4) if not np.isnan(triage_roc_auc) else None,
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(SUBTYPE_CLASSES, per_class_f1)},
        "per_class_recall": {c: round(float(v), 4) for c, v in zip(SUBTYPE_CLASSES, per_class_recall)},
    }

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds_name, grp in df_oof.groupby("dataset"):
        g_sub_t = grp["true_subtype"].map(SUBTYPE_TO_IDX).values
        g_sub_p = grp["pred_subtype"].map(SUBTYPE_TO_IDX).values
        g_tri_t = grp["true_triage"].map(TRIAGE_TO_IDX).values
        g_tri_p = grp["pred_triage"].map(TRIAGE_TO_IDX).values
        g_mal_bin = (g_tri_t == TRIAGE_TO_IDX["malignant"]).astype(int)
        g_auc = (
            round(float(roc_auc_score(g_mal_bin, grp["prob_malignant"].values)), 4)
            if len(np.unique(g_mal_bin)) == 2
            else None
        )
        g_mel_mask = g_sub_t == mel_idx
        g_mel_rec = (
            round(float(recall_score(g_mel_mask, g_sub_p == mel_idx, zero_division=0)), 4)
            if g_mel_mask.sum() > 0
            else None
        )
        present_labels = sorted(set(g_sub_t.tolist()))
        by_dataset[str(ds_name)] = {
            "n_samples": int(len(grp)),
            "subtype_macro_f1": round(
                float(f1_score(g_sub_t, g_sub_p, labels=present_labels, average="macro", zero_division=0)), 4
            ),
            "triage_macro_f1": round(
                float(f1_score(g_tri_t, g_tri_p, average="macro", zero_division=0)), 4
            ),
            "mel_recall": g_mel_rec,
            "triage_binary_roc_auc": g_auc,
        }

    return {"overall": overall, "by_dataset": by_dataset}


@torch.no_grad()
def _predict_loader(
    model: DermaTriageMultiTaskNet,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Run inference over a validation loader and return probabilities, labels, embeddings, ids."""
    model.eval()
    sub_probs_all, tri_probs_all, embs_all = [], [], []
    sub_t_all, tri_t_all, ids_all = [], [], []

    for imgs, y_sub, y_tri, img_ids in loader:
        imgs = imgs.to(device, non_blocking=True)
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                l_sub, l_tri, emb = model(imgs)
        else:
            l_sub, l_tri, emb = model(imgs)
        sub_probs_all.append(torch.softmax(l_sub.float(), dim=1).cpu().numpy())
        tri_probs_all.append(torch.softmax(l_tri.float(), dim=1).cpu().numpy())
        embs_all.append(emb.float().cpu().numpy())
        sub_t_all.append(y_sub.numpy())
        tri_t_all.append(y_tri.numpy())
        ids_all.extend(list(img_ids))

    return (
        np.concatenate(sub_probs_all, axis=0),
        np.concatenate(tri_probs_all, axis=0),
        np.concatenate(embs_all, axis=0),
        np.concatenate(sub_t_all, axis=0),
        np.concatenate(tri_t_all, axis=0),
        ids_all,
    )


def run_experiment(
    cfg: ExperimentConfig,
    splits_csv: Path = DEFAULT_SPLITS_CSV,
    exp_root: Path = DEFAULT_EXP_DIR,
) -> Dict[str, Any]:
    """Execute training & OOF evaluation for all folds specified in cfg."""
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.use_amp and device.type == "cuda"

    exp_dir = exp_root / cfg.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)

    df_all = pd.read_csv(splits_csv)
    train_tf, val_tf = build_transforms(cfg.backbone, cfg.img_size, cfg.augment_mode)

    oof_dfs: List[pd.DataFrame] = []
    oof_embs_list: List[np.ndarray] = []
    oof_ids_list: List[str] = []
    t0_total = time.time()

    for fold in cfg.folds:
        seed_everything(cfg.seed + fold)
        train_df = df_all[df_all["fold"] != fold].reset_index(drop=True)
        val_df = df_all[df_all["fold"] == fold].reset_index(drop=True)
        if cfg.max_train_samples:
            train_df = train_df.head(cfg.max_train_samples)
        if cfg.max_val_samples:
            val_df = val_df.head(cfg.max_val_samples)

        cache_path = (PROJECT_ROOT / cfg.cache_dir) if cfg.cache_dir else None
        if cache_path is not None and not cache_path.exists():
            cache_path = None

        sec_cache_path = (PROJECT_ROOT / cfg.secondary_cache_dir) if cfg.secondary_cache_dir else None
        if sec_cache_path is not None and not sec_cache_path.exists():
            sec_cache_path = None

        val_cache_path = (PROJECT_ROOT / cfg.val_cache_dir) if cfg.val_cache_dir else cache_path
        if val_cache_path is not None and not val_cache_path.exists():
            val_cache_path = cache_path

        train_ds = DermaTriageDataset(
            train_df,
            transform=train_tf,
            cache_dir=cache_path,
            secondary_cache_dir=sec_cache_path,
            secondary_cache_prob=cfg.secondary_cache_prob,
        )
        val_ds = DermaTriageDataset(val_df, transform=val_tf, cache_dir=val_cache_path)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(cfg.num_workers > 0),
        )

        model = DermaTriageMultiTaskNet(
            backbone_name=cfg.backbone,
            pretrained=True,
            dropout=cfg.dropout,
            img_size=cfg.img_size,
            head_type=cfg.head_type,
            hidden_dim=cfg.hidden_dim,
        ).to(device)
        model.set_training_mode(cfg.mode)

        crit_sub, crit_tri = build_criteria(
            cfg.loss_type,
            train_df,
            label_smoothing=cfg.label_smoothing,
            focal_gamma=cfg.focal_gamma,
            power=cfg.class_weight_power,
            device=device,
        )

        head_params = list(model.classifier_subtype.parameters()) + list(model.classifier_triage.parameters())
        if cfg.mode == "feature_extraction":
            param_groups = [{"params": head_params, "lr": cfg.lr}]
        else:
            backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
            param_groups = [
                {"params": backbone_params, "lr": cfg.lr * cfg.backbone_lr_mult},
                {"params": head_params, "lr": cfg.lr},
            ]

        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        best_score = -1.0
        no_improve = 0
        history_rows: List[Dict[str, Any]] = []
        best_ckpt_path = exp_dir / f"fold_{fold}_best.pt"

        for epoch in range(1, cfg.epochs + 1):
            t_ep = time.time()
            model.train()
            running_loss = 0.0

            for imgs, y_sub, y_tri, _ in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                y_sub = y_sub.to(device, non_blocking=True)
                y_tri = y_tri.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if use_amp and scaler is not None:
                    with torch.amp.autocast("cuda"):
                        l_sub, l_tri, _ = model(imgs)
                        loss = crit_sub(l_sub, y_sub) + cfg.lambda_triage * crit_tri(l_tri, y_tri)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    l_sub, l_tri, _ = model(imgs)
                    loss = crit_sub(l_sub, y_sub) + cfg.lambda_triage * crit_tri(l_tri, y_tri)
                    loss.backward()
                    optimizer.step()

                running_loss += float(loss.item()) * imgs.size(0)

            scheduler.step()
            train_loss = running_loss / max(1, len(train_ds))

            sub_p, tri_p, _, sub_t, tri_t, _ = _predict_loader(model, val_loader, device, use_amp)
            val_sub_f1 = float(f1_score(sub_t, sub_p.argmax(axis=1), average="macro", zero_division=0))
            val_tri_f1 = float(f1_score(tri_t, tri_p.argmax(axis=1), average="macro", zero_division=0))
            mel_idx = SUBTYPE_TO_IDX["mel"]
            val_mel_rec = float(recall_score(sub_t == mel_idx, sub_p.argmax(axis=1) == mel_idx, zero_division=0))
            combo_score = 0.5 * val_sub_f1 + 0.5 * val_tri_f1

            ep_sec = time.time() - t_ep
            history_rows.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_sub_macro_f1": round(val_sub_f1, 4),
                "val_tri_macro_f1": round(val_tri_f1, 4),
                "val_mel_recall": round(val_mel_rec, 4),
                "combo_score": round(combo_score, 4),
                "epoch_sec": round(ep_sec, 1),
            })
            print(
                f"[{cfg.exp_name} | Fold {fold} | Ep {epoch:02d}/{cfg.epochs}] "
                f"loss={train_loss:.4f} sub_F1={val_sub_f1:.4f} tri_F1={val_tri_f1:.4f} "
                f"mel_Rec={val_mel_rec:.4f} ({ep_sec:.1f}s)",
                flush=True,
            )

            if combo_score > best_score:
                best_score = combo_score
                no_improve = 0
                torch.save(model.state_dict(), best_ckpt_path)
            else:
                no_improve += 1
                if no_improve >= cfg.patience:
                    print(f"Early stopping on fold {fold} at epoch {epoch}", flush=True)
                    break

        pd.DataFrame(history_rows).to_csv(exp_dir / f"history_fold_{fold}.csv", index=False)

        # Load best fold checkpoint and collect OOF predictions + embeddings
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
        sub_p, tri_p, embs, _, _, img_ids = _predict_loader(model, val_loader, device, use_amp)

        fold_oof = pd.DataFrame({
            "image_id": img_ids,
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
        oof_embs_list.append(embs.astype(np.float32))
        oof_ids_list.extend(img_ids)

        # Explicitly release DataLoader workers and GPU memory after each fold
        del train_loader, val_loader, train_ds, val_ds, model, optimizer, scheduler, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_oof = pd.concat(oof_dfs, ignore_index=True)
    df_oof.to_csv(exp_dir / "oof_predictions.csv", index=False)

    np.savez_compressed(
        exp_dir / "oof_embeddings.npz",
        image_ids=np.array(oof_ids_list),
        embeddings=np.concatenate(oof_embs_list, axis=0),
    )

    metrics = compute_oof_metrics(df_oof)
    metrics["exp_name"] = cfg.exp_name
    metrics["backbone"] = cfg.backbone
    metrics["mode"] = cfg.mode
    metrics["loss_type"] = cfg.loss_type
    metrics["augment_mode"] = cfg.augment_mode
    metrics["folds_run"] = cfg.folds
    metrics["elapsed_sec"] = round(time.time() - t0_total, 1)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    return metrics
