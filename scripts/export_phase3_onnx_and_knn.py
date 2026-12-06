"""Phase 3 (Steps 3.1 & 3.2): Export Unified 3-Model ONNX Ensemble + Build Dev-Pool k-NN Index.

Produces self-contained production bundle in artifacts/models/smartphone_clinical/:
- model.onnx      (input: (B, 3, 224, 224) -> outputs: probs_subtype (B, 6), probs_triage (B, 3), embedding (B, 1920))
- knn_index.npz   (verified permissive Dev Pool images only: PAD-UFES-20 + ISIC Clinical; 0 test images)
- manifest.yaml   (classes, normalization, temperatures, thresholds, SHA-256, CPU latency)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ml.models.dermatriage_multitask import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUBTYPE_CLASSES,
    TRIAGE_CLASSES,
    DermaTriageMultiTaskNet,
)
from ml.training.experiment_runner import (
    DEFAULT_EXP_DIR,
    PROJECT_ROOT,
    DermaTriageDataset,
    build_criteria,
    build_transforms,
    seed_everything,
)

BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "models" / "smartphone_clinical"
FULL_DEV_CKPT_DIR = DEFAULT_EXP_DIR / "full_dev_pool_final"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "v2"

ENSEMBLE_SPECS = [
    ("convnext_tiny", "convnext_tiny", "s24c_convnext_tiny_5fold"),
    ("swin_tiny", "swin_tiny_patch4_window7_224", "s24c_swin_tiny_5fold"),
    ("dinov2_small", "vit_small_patch14_dinov2", "s24c_dinov2_small_5fold"),
]


class DermaTriageEnsembleONNX(nn.Module):
    """Unified 3-model ensemble with built-in calibrated Soft Voting and 1920D L2 embedding."""

    def __init__(
        self,
        models: List[DermaTriageMultiTaskNet],
        temp_subtype: float,
        temp_triage: float,
    ):
        super().__init__()
        self.m0 = models[0]
        self.m1 = models[1]
        self.m2 = models[2]
        self.inv_t_sub = float(1.0 / temp_subtype)
        self.inv_t_tri = float(1.0 / temp_triage)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0, t0, e0 = self.m0(x)
        s1, t1, e1 = self.m1(x)
        s2, t2, e2 = self.m2(x)

        p_sub = (F.softmax(s0, dim=1) + F.softmax(s1, dim=1) + F.softmax(s2, dim=1)) / 3.0
        p_tri = (F.softmax(t0, dim=1) + F.softmax(t1, dim=1) + F.softmax(t2, dim=1)) / 3.0

        # Apply fitted Temperature Scaling in log-probability space
        cal_sub = F.softmax(torch.log(torch.clamp(p_sub, min=1e-7)) * self.inv_t_sub, dim=1)
        cal_tri = F.softmax(torch.log(torch.clamp(p_tri, min=1e-7)) * self.inv_t_tri, dim=1)

        emb_cat = torch.cat([e0, e1, e2], dim=1)
        emb_norm = F.normalize(emb_cat, p=2, dim=1)
        return cal_sub, cal_tri, emb_norm


def compute_median_best_epoch(exp_dir: Path) -> int:
    """Compute the median best epoch across the 5 CV folds (objective stopping rule for 100% Dev Pool retrain)."""
    best_epochs: List[int] = []
    for f in range(5):
        hdf = pd.read_csv(exp_dir / f"history_fold_{f}.csv")
        best_idx = int(hdf["combo_score"].idxmax())
        best_epochs.append(int(hdf.loc[best_idx, "epoch"]))
    return max(6, int(round(float(np.median(best_epochs)))))


def train_or_load_full_dev_pool_model(
    short_name: str,
    bb_name: str,
    exp_dir: Path,
    df_dev: pd.DataFrame,
) -> Tuple[Path, int]:
    """Train backbone on 100% of Dev Pool (n=6,924) using its 5-fold validated config and median best epoch (CB-1 fix)."""
    FULL_DEV_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    median_epochs = compute_median_best_epoch(exp_dir)
    ckpt_path = FULL_DEV_CKPT_DIR / f"{short_name}_100pct_dev_ep{median_epochs}.pt"
    meta_path = FULL_DEV_CKPT_DIR / f"{short_name}_100pct_dev_meta.json"

    if ckpt_path.exists() and meta_path.exists():
        old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            old_meta.get("loss_type") == cfg["loss_type"]
            and abs(float(old_meta.get("lr", 0.0)) - float(cfg["lr"])) < 1e-9
            and old_meta.get("epochs") == median_epochs
        ):
            print(f"[SKIP] {short_name} 100% Dev Pool checkpoint already trained ({ckpt_path.name})", flush=True)
            return ckpt_path, median_epochs

    print(
        f"\n[CB-1 100% DEV POOL RETRAIN] Training {short_name} ({bb_name}) on all {len(df_dev)} Dev Pool images "
        f"for {median_epochs} epochs (median of 5 folds)...",
        flush=True,
    )
    t0 = time.time()
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cache_path = PROJECT_ROOT / "data" / "cache_320"

    train_tf, _ = build_transforms(bb_name, img_size=224, augment_mode=cfg.get("augment_mode", "strong"))
    train_ds = DermaTriageDataset(df_dev, transform=train_tf, cache_dir=cache_path)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("batch_size", 32)),
        shuffle=True,
        num_workers=2,
        pin_memory=use_amp,
    )

    model = DermaTriageMultiTaskNet(
        backbone_name=bb_name,
        pretrained=True,
        dropout=float(cfg.get("dropout", 0.2)),
        img_size=224,
    ).to(device)
    model.set_training_mode("fine_tuning")

    crit_sub, crit_tri = build_criteria(
        cfg["loss_type"],
        df_dev,
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
        focal_gamma=float(cfg.get("focal_gamma", 2.0)),
        power=float(cfg.get("class_weight_power", 0.5)),
        device=device,
    )
    lr = float(cfg["lr"])
    bb_mult = float(cfg["backbone_lr_mult"])
    wd = float(cfg["weight_decay"])
    lam_tri = float(cfg["lambda_triage"])

    head_params = list(model.classifier_subtype.parameters()) + list(model.classifier_triage.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * bb_mult},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=wd,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg.get("epochs", 12)))
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    for ep in range(1, median_epochs + 1):
        ep_t0 = time.time()
        model.train()
        loss_sum = 0.0
        for imgs, y_sub, y_tri, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            y_sub = y_sub.to(device, non_blocking=True)
            y_tri = y_tri.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    l_sub, l_tri, _ = model(imgs)
                    loss = crit_sub(l_sub, y_sub) + lam_tri * crit_tri(l_tri, y_tri)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                l_sub, l_tri, _ = model(imgs)
                loss = crit_sub(l_sub, y_sub) + lam_tri * crit_tri(l_tri, y_tri)
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.item()) * imgs.size(0)
        scheduler.step()
        print(
            f"  [{short_name} 100% Dev] ep {ep:02d}/{median_epochs:02d} | train_loss={loss_sum/len(df_dev):.4f} ({time.time()-ep_t0:.1f}s)",
            flush=True,
        )

    torch.save(model.state_dict(), ckpt_path)
    meta_path.write_text(
        json.dumps(
            {
                "short_name": short_name,
                "backbone": bb_name,
                "training_samples": len(df_dev),
                "epochs": median_epochs,
                "loss_type": cfg["loss_type"],
                "lr": lr,
                "backbone_lr_mult": bb_mult,
                "weight_decay": wd,
                "dropout": cfg.get("dropout", 0.2),
                "lambda_triage": lam_tri,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    del model, optimizer, scheduler, scaler, train_loader, train_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path, median_epochs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _SimpleImgDS(Dataset):
    def __init__(self, paths: List[str], root: Path, tf: transforms.Compose):
        self.paths = paths
        self.root = root
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.root / self.paths[idx]) as im:
            return self.tf(im.convert("RGB"))


def main() -> None:
    t0 = time.time()
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    s26 = json.loads((DEFAULT_EXP_DIR / "stage2_6_calibration_and_thresholds.json").read_text(encoding="utf-8"))
    t_sub = float(s26["calibration_subtype"]["temp_global"])
    t_tri = float(s26["calibration_triage"]["temp_global"])
    op = s26["operating_point"]

    df_dev = pd.read_csv(SPLITS_DIR / "dev_pool_5fold.csv")
    loaded_models: List[DermaTriageMultiTaskNet] = []
    median_epochs_map: Dict[str, int] = {}

    for short_name, bb_name, exp_folder in ENSEMBLE_SPECS:
        exp_dir = DEFAULT_EXP_DIR / exp_folder
        ckpt_path, med_ep = train_or_load_full_dev_pool_model(short_name, bb_name, exp_dir, df_dev)
        median_epochs_map[short_name] = med_ep
        print(f"Loading 100% Dev Pool model {short_name} ({bb_name}) from {ckpt_path.name}...", flush=True)

        m = DermaTriageMultiTaskNet(backbone_name=bb_name, pretrained=False, dropout=0.0, img_size=224)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        m.eval()

        # Pre-resample DINOv2 pos_embed once for fixed 224x224 input so ONNX opset 17
        # does not trace aten::_upsample_bicubic2d_aa (exact 0.0 numerical difference).
        if "dinov2" in bb_name and hasattr(m.backbone, "pos_embed") and getattr(m.backbone, "dynamic_img_size", False):
            from timm.layers.pos_embed import resample_abs_pos_embed

            with torch.no_grad():
                check_x = torch.randn(1, 3, 224, 224)
                ref_s, ref_t, ref_e = m(check_x)
                ph, pw = m.backbone.patch_embed.patch_size
                grid_size = (224 // ph, 224 // pw)
                new_pos = resample_abs_pos_embed(
                    m.backbone.pos_embed,
                    new_size=grid_size,
                    num_prefix_tokens=m.backbone.num_prefix_tokens,
                )
                m.backbone.pos_embed = nn.Parameter(new_pos, requires_grad=False)
                m.backbone.dynamic_img_size = False
                m.backbone.patch_embed.dynamic_img_size = False
                m.backbone.patch_embed.flatten = True
                new_s, new_t, new_e = m(check_x)
                pos_diff = float(max(
                    (ref_s - new_s).abs().max(),
                    (ref_t - new_t).abs().max(),
                    (ref_e - new_e).abs().max(),
                ))
                print(f"  Pre-resampled DINOv2 pos_embed to {grid_size} (diff={pos_diff:.8f})", flush=True)
                assert pos_diff < 1e-6, f"pos_embed freeze diff too large: {pos_diff}"

        loaded_models.append(m)

    ensemble = DermaTriageEnsembleONNX(loaded_models, temp_subtype=t_sub, temp_triage=t_tri).eval()

    # 1. Export unified ONNX graph
    onnx_path = BUNDLE_DIR / "model.onnx"
    dummy = torch.randn(1, 3, 224, 224)
    print(f"\nExporting unified ensemble to {onnx_path}...", flush=True)
    torch.onnx.export(
        ensemble,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["probs_subtype", "probs_triage", "embedding"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "probs_subtype": {0: "batch_size"},
            "probs_triage": {0: "batch_size"},
            "embedding": {0: "batch_size"},
        },
        dynamo=False,
    )

    # 2. Verify PyTorch vs ONNX numerical parity
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        pt_sub, pt_tri, pt_emb = ensemble(test_x)
    ort_sub, ort_tri, ort_emb = sess.run(None, {"input": test_x.numpy()})

    diff_sub = float(np.max(np.abs(pt_sub.numpy() - ort_sub)))
    diff_tri = float(np.max(np.abs(pt_tri.numpy() - ort_tri)))
    diff_emb = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))
    print(f"Parity check (max abs diff): sub={diff_sub:.6f}, tri={diff_tri:.6f}, emb={diff_emb:.6f}", flush=True)
    assert diff_sub < 1e-4 and diff_tri < 1e-4 and diff_emb < 1e-4, "ONNX parity check failed!"

    # 3. Benchmark real CPU latency in ONNX Runtime (50 runs)
    x_bench = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(5):
        sess.run(None, {"input": x_bench})
    latencies = []
    for _ in range(50):
        tb = time.perf_counter()
        sess.run(None, {"input": x_bench})
        latencies.append((time.perf_counter() - tb) * 1000.0)
    mean_ms = round(float(np.mean(latencies)), 2)
    p95_ms = round(float(np.percentile(latencies, 95)), 2)
    print(f"ONNX Runtime CPU Latency (50 runs): mean={mean_ms} ms, p95={p95_ms} ms", flush=True)

    # 4. Build verified permissive Dev Pool k-NN Index (PAD-UFES-20 + ISIC Clinical ONLY; 0 test images!)
    df_dev = pd.read_csv(SPLITS_DIR / "dev_pool_5fold.csv")
    df_itest = pd.read_csv(SPLITS_DIR / "internal_test.csv")
    df_ddi = pd.read_csv(SPLITS_DIR / "external_test_ddi.csv")

    df_knn = df_dev[df_dev["dataset"].isin(["pad_ufes_20", "isic_clinical"])].reset_index(drop=True)
    forbidden_ids = set(df_itest["image_id"].astype(str)) | set(df_ddi["image_id"].astype(str))
    overlap = set(df_knn["image_id"].astype(str)) & forbidden_ids
    assert len(overlap) == 0, f"Test leakage detected in k-NN index: {len(overlap)}"

    print(f"\nBuilding verified Dev Pool k-NN index ({len(df_knn)} permissive images, 0 test overlap)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensemble_gpu = ensemble.to(device).eval()

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds_knn = _SimpleImgDS(df_knn["file_path"].tolist(), PROJECT_ROOT, val_tf)
    dl_knn = DataLoader(ds_knn, batch_size=64, shuffle=False, num_workers=0)

    embs_all = []
    with torch.no_grad():
        for xb in dl_knn:
            xb = xb.to(device)
            _, _, emb = ensemble_gpu(xb)
            embs_all.append(emb.cpu().numpy().astype(np.float32))
    knn_embs = np.concatenate(embs_all, axis=0)

    knn_path = BUNDLE_DIR / "knn_index.npz"
    np.savez_compressed(
        knn_path,
        image_ids=np.asarray(df_knn["image_id"].astype(str).tolist(), dtype="U"),
        datasets=np.asarray(df_knn["dataset"].astype(str).tolist(), dtype="U"),
        subtypes=np.asarray(df_knn["subtype"].astype(str).tolist(), dtype="U"),
        triage_zones=np.asarray(df_knn["triage_3class"].astype(str).tolist(), dtype="U"),
        file_paths=np.asarray(df_knn["file_path"].astype(str).tolist(), dtype="U"),
        embeddings=knn_embs,
    )
    print(f"Saved k-NN index: {knn_path} (shape={knn_embs.shape})", flush=True)

    # 5. Write canonical manifest.yaml
    model_sha = sha256_file(onnx_path)
    knn_sha = sha256_file(knn_path)
    manifest = {
        "profile": "smartphone_clinical",
        "version": "1.0.0",
        "architecture": "DermaTriageEnsembleONNX (ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small)",
        "ensemble_backbones": [b for _, b, _ in ENSEMBLE_SPECS],
        "training_protocol": "100pct_dev_pool_retrained_from_5fold_cv_median_epoch",
        "median_epochs_per_backbone": median_epochs_map,
        "onnx_file": "model.onnx",
        "onnx_sha256": model_sha,
        "knn_index_file": "knn_index.npz",
        "knn_index_sha256": knn_sha,
        "knn_index_count": int(len(df_knn)),
        "classes": SUBTYPE_CLASSES,
        "triage_zones": TRIAGE_CLASSES,
        "input_size": [3, 224, 224],
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "temperature": 1.0,  # Already calibrated inside model.onnx
        "calibration_inside_onnx": {
            "temperature_subtype": t_sub,
            "temperature_triage": t_tri,
            "oof_ece_subtype": s26["calibration_subtype"]["ece_after"],
            "oof_ece_triage": s26["calibration_triage"]["ece_after"],
        },
        "thresholds": {
            "tau_abstain": 0.40,
            "tau_malignant": op["tau_malignant"],
            "tau_referral_melanoma": op["tau_mel"],
            "tau_precancer": op["tau_precancer"],
            "tau_benign": op["tau_benign"],
            "triage_entropy_limit": op["triage_entropy_limit"],
        },
        "quality_filters": {
            "min_dimension": 128,
            "blur_laplacian_threshold": 15.0,
        },
        "cpu_benchmark_onnxruntime": {
            "mean_ms": mean_ms,
            "p95_ms": p95_ms,
            "runs": 50,
            "parity_max_abs_diff": round(max(diff_sub, diff_tri, diff_emb), 6),
        },
    }
    manifest_path = BUNDLE_DIR / "manifest.yaml"
    with open(manifest_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)

    print(f"\n=== PHASE 3 EXPORT COMPLETE ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"Bundle dir: {BUNDLE_DIR}")
    print(f"model.onnx: {onnx_path.stat().st_size / (1024*1024):.1f} MB | SHA256: {model_sha[:16]}...")
    print(f"knn_index.npz: {knn_path.stat().st_size / (1024*1024):.1f} MB | count={len(df_knn)}")


if __name__ == "__main__":
    main()
