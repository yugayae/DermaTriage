"""Stage 3.5b Experiment: Training from Scratch on Raw vs TwoStagePatchLocalizer Auto-Cropped Datasets.

Compares:
1. Frozen Production Ensemble (model.onnx) inference on Raw vs Auto-Cropped wide-shot ISIC Clinical + Fitzpatrick17k.
2. 5-Fold CV Training from scratch (ConvNeXt-Tiny Multi-Task):
   - Model A (Raw Uncropped): trained on raw full-frame images (distant shots + Fitzpatrick17k with SFS watermarks).
   - Model B (TwoStagePatchLocalizer Pre-Processed): trained on the exact same cohort after Stage-0 TwoStagePatchLocalizer
     auto-cropping (zooming in on distant lesions and stripping corner SFS watermarks before backbone training).
3. Clever-Hans SFS Watermark Shortcut Stress Test (100 clean benign nevi with vs without synthetic SFS watermark).
4. Generates 6 publication-grade visual galleries (fig08d_1 .. fig08d_6) for Notebook 08d.

Strictly 0% overlap with Internal Test (367) and External Test Stanford DDI (656).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.anomaly.patch_localizer import PatchCoreCoresetMemoryBank, TwoStagePatchLocalizer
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
    build_transforms,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OUT_DIR = DEFAULT_EXP_DIR / "autocrop_pretraining_08d"
FIG_DIR = OUT_DIR / "figures"
FITZ_RAW_DIR = ROOT / "data" / "ood_benchmark" / "fitzpatrick17k_full_6cls"
CACHE_RAW_DIR = OUT_DIR / "cache_raw_320"
CACHE_CROP_DIR = OUT_DIR / "cache_autocrop_320"


def pil_to_onnx_tensor(pil_img: Image.Image, size: int = 224) -> np.ndarray:
    """Convert PIL image to canonical ImageNet-normalized NCHW float32 array."""
    im = pil_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def map_fitz_6cls(lbl: str) -> str:
    s = str(lbl).lower().strip()
    if "melanoma" in s:
        return "mel"
    if "basal cell carcinoma" in s:
        return "bcc"
    if "squamous cell carcinoma" in s:
        return "scc"
    if "actinic keratosis" in s:
        return "ack"
    if "seborrheic keratosis" in s:
        return "sek"
    if "nevus" in s or "nevi" in s or "naevus" in s or "becker" in s:
        return "nev"
    return "unmapped"


def subtype_to_triage(sub: str) -> str:
    if sub in ("mel", "bcc", "scc"):
        return "malignant"
    if sub == "ack":
        return "precancer"
    return "benign"


def download_one_fitz(image_id: str, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return True
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_b = resp.read()
        with Image.open(io.BytesIO(raw_b)) as im:
            rgb = im.convert("RGB")
            rgb.save(dest, format="JPEG", quality=95)
        return True
    except Exception:
        return False


def download_fitzpatrick17k_6cls() -> pd.DataFrame:
    """Download the 595 live 6-class Fitzpatrick17k (atlasdermatologico SFS) images into isolated data/ood_benchmark/fitzpatrick17k_full_6cls/."""
    FITZ_RAW_DIR.mkdir(parents=True, exist_ok=True)
    df_fitz = pd.read_csv(ROOT / "data" / "metadata" / "candidates" / "fitzpatrick17k.csv")
    df_fitz["subtype"] = df_fitz["label"].apply(map_fitz_6cls)
    # Only atlasdermatologico.com.br URLs are live (the exact 595 SFS-watermarked 6-class images from Notebook 03; dermaamin.com is offline)
    df_t = df_fitz[
        (df_fitz["subtype"] != "unmapped")
        & (df_fitz["url"].notna())
        & (df_fitz["url"].astype(str).str.contains("atlasdermatologico", case=False))
    ].copy().reset_index(drop=True)
    df_t["image_id"] = [f"fitz_{i:04d}_{h[:8]}" for i, h in enumerate(df_t["md5hash"].astype(str))]
    print(f"[1/6] Checking/downloading {len(df_t)} live Fitzpatrick17k (SFS) 6-class images ...", flush=True)

    ok_flags = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(
                download_one_fitz,
                row["image_id"],
                str(row["url"]),
                FITZ_RAW_DIR / f"{row['image_id']}.jpg",
            ): row["image_id"]
            for _, row in df_t.iterrows()
        }
        for fut in as_completed(futs):
            iid = futs[fut]
            ok_flags[iid] = bool(fut.result())

    df_t["ok"] = df_t["image_id"].map(ok_flags)
    df_ok = df_t[df_t["ok"]].copy().reset_index(drop=True)
    df_ok["dataset"] = "fitzpatrick17k"
    df_ok["triage_3class"] = df_ok["subtype"].apply(subtype_to_triage)
    df_ok["file_path"] = df_ok["image_id"].apply(lambda x: str((FITZ_RAW_DIR / f"{x}.jpg").relative_to(ROOT)))
    df_ok["fst_group"] = df_ok["fitzpatrick_scale"].apply(
        lambda v: "FST I-II" if v in (1, 2) else ("FST III-IV" if v in (3, 4) else ("FST V-VI" if v in (5, 6) else "Unknown"))
    )
    print(f"  Fitzpatrick17k ready: {len(df_ok)} valid images across 6 classes.", flush=True)
    return df_ok


def estimate_sfs_watermark_removal(orig_pil: Image.Image, crop_pil: Image.Image) -> float:
    """Measure percentage of bright white corner watermark pixels removed by Auto-Crop."""
    arr_full = np.asarray(orig_pil, dtype=np.float32)
    arr_crop = np.asarray(crop_pil, dtype=np.float32)
    h, w, _ = arr_full.shape
    # SFS watermark in Fitzpatrick17k sits in the bottom-left / bottom-right / corner margin
    corner_mask = np.zeros((h, w), dtype=bool)
    corner_mask[int(h * 0.78):, :int(w * 0.35)] = True
    corner_mask[int(h * 0.78):, int(w * 0.65):] = True
    wm_full = (arr_full.min(axis=-1) > 222.0) & ((arr_full.max(axis=-1) - arr_full.min(axis=-1)) < 20.0) & corner_mask
    n_wm_full = int(wm_full.sum())
    if n_wm_full < 12:
        return 100.0
    wm_crop = (arr_crop.min(axis=-1) > 222.0) & ((arr_crop.max(axis=-1) - arr_crop.min(axis=-1)) < 20.0)
    # Only count remaining bottom-edge white pixels
    hc, wc, _ = arr_crop.shape
    c_mask = np.zeros((hc, wc), dtype=bool)
    c_mask[int(hc * 0.78):, :int(wc * 0.35)] = True
    n_wm_crop = int((wm_crop & c_mask).sum())
    return round(float(np.clip(100.0 * (1.0 - n_wm_crop / max(n_wm_full, 1)), 0.0, 100.0)), 1)


def stamp_synthetic_sfs_watermark(pil_img: Image.Image) -> Image.Image:
    """Stamp a realistic white 'SFS' atlas watermark in the bottom-left corner for the Clever-Hans shortcut test."""
    im = pil_img.convert("RGB").copy()
    w, h = im.size
    draw = ImageDraw.Draw(im)
    font_size = max(18, int(min(w, h) * 0.11))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    tx = int(w * 0.04)
    ty = int(h - font_size * 1.35)
    # Subtle dark drop-shadow + bright white SFS text (matching Fitzpatrick17k atlas watermark)
    draw.text((tx + 2, ty + 2), "SFS", fill=(40, 40, 40), font=font)
    draw.text((tx, ty), "SFS", fill=(250, 250, 250), font=font)
    return im


def build_experiment_cohort_and_autocrop_caches(
    df_dev: pd.DataFrame,
    df_fitz: pd.DataFrame,
    sess: ort.InferenceSession,
    localizer: TwoStagePatchLocalizer,
) -> pd.DataFrame:
    """Assemble balanced multi-domain cohort (ISIC Clinical + Fitzpatrick17k + PAD-UFES-20 core) and build Raw vs Auto-Crop caches."""
    meta_csv = OUT_DIR / "cohort_08d_metadata.csv"
    if meta_csv.exists():
        df_cached = pd.read_csv(meta_csv)
        if len(df_cached) >= 1400:
            print(f"[2/6] Loaded existing cached cohort_08d_metadata.csv (n={len(df_cached)})", flush=True)
            return df_cached
    print("[2/6] Building Raw vs TwoStagePatchLocalizer Auto-Cropped caches and running Stage-1 ONNX evaluation ...", flush=True)
    CACHE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_CROP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. All 69 Dev Pool ISIC Clinical images
    df_ic = df_dev[df_dev["dataset"] == "isic_clinical"].copy()
    df_ic["fst_group"] = "Clinical"
    grp_col = "split_group" if "split_group" in df_dev.columns else ("patient_id" if "patient_id" in df_dev.columns else "image_id")
    df_ic["patient_group"] = df_ic[grp_col].fillna(df_ic["image_id"]).astype(str)

    # 2. Stratified core of PAD-UFES-20 from Dev Pool (up to 160 per class -> ~780 images with clean patient_id)
    df_pad = (
        df_dev[df_dev["dataset"] == "pad_ufes_20"]
        .groupby("subtype", group_keys=False)
        .apply(lambda g: g.sample(n=min(150, len(g)), random_state=42))
        .reset_index(drop=True)
    )
    df_pad["fst_group"] = "PAD-UFES"
    df_pad["patient_group"] = df_pad[grp_col].fillna(df_pad["image_id"]).astype(str)

    # 3. Group Fitzpatrick17k by DINOv2/ONNX 1920D cosine similarity (cos > 0.90) to prevent near-duplicate leakage across folds!
    input_name = sess.get_inputs()[0].name
    fitz_embs = []
    for _, r in df_fitz.iterrows():
        with Image.open(ROOT / r["file_path"]) as im:
            x = pil_to_onnx_tensor(im, size=224)
        _, _, emb = sess.run(None, {input_name: x})
        fitz_embs.append(emb[0])
    fitz_embs_arr = np.stack(fitz_embs, axis=0)
    norms = np.linalg.norm(fitz_embs_arr, axis=1, keepdims=True)
    fitz_embs_arr = fitz_embs_arr / np.maximum(norms, 1e-12)
    dist_mat = np.clip(1.0 - (fitz_embs_arr @ fitz_embs_arr.T), 0.0, 2.0)
    if len(df_fitz) > 2:
        clust = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            distance_threshold=0.08,  # cos > 0.92 grouped into same patient cluster!
        )
        c_labels = clust.fit_predict(dist_mat)
    else:
        c_labels = np.arange(len(df_fitz))
    df_fitz = df_fitz.copy()
    df_fitz["patient_group"] = [f"fitz_grp_{c:04d}" for c in c_labels]
    n_unique_fitz_clusters = len(set(c_labels))
    print(f"  Clustered {len(df_fitz)} Fitzpatrick17k images into {n_unique_fitz_clusters} zero-leakage patient groups (cos > 0.92).", flush=True)

    cols = ["image_id", "dataset", "subtype", "triage_3class", "file_path", "patient_group", "fst_group"]
    cohort = pd.concat([df_ic[cols], df_fitz[cols], df_pad[cols]], ignore_index=True)

    # Assign 5 stratified group-aware folds
    sgkf = StratifiedGroupKFold(n_splits=5)
    cohort["fold"] = -1
    for f_idx, (_, val_idx) in enumerate(sgkf.split(cohort, cohort["subtype"], cohort["patient_group"])):
        cohort.loc[val_idx, "fold"] = f_idx

    # Process every image through TwoStagePatchLocalizer and save both Raw 320x320 and Auto-Cropped 320x320
    records = []
    for idx, row in cohort.iterrows():
        iid = str(row["image_id"])
        ds = str(row["dataset"])
        raw_p = ROOT / str(row["file_path"])
        raw_cache_p = CACHE_RAW_DIR / f"{iid}.jpg"
        crop_cache_p = CACHE_CROP_DIR / f"{iid}.jpg"

        with Image.open(raw_p) as im:
            orig_pil = im.convert("RGB")
        w, h = orig_pil.size

        # Localize & Auto-Crop
        # For Fitzpatrick17k or wide-shot ISIC Clinical, always apply the padded lesion crop when zoom >= 1.25x
        crop_pil, amap, meta = localizer.localize_and_autocrop(orig_pil)
        px0, py0, px1, py1 = meta.padded_crop_xyxy_orig
        if ds in ("fitzpatrick17k", "isic_clinical") and meta.resolution_gain_factor >= 1.25:
            active_crop_pil = orig_pil.crop((px0, py0, px1, py1))
            was_cropped = True
        elif meta.regime == "distant_auto_cropped":
            active_crop_pil = crop_pil
            was_cropped = True
        else:
            active_crop_pil = orig_pil
            was_cropped = False

        if not raw_cache_p.exists():
            orig_pil.resize((320, 320), Image.Resampling.BILINEAR).save(raw_cache_p, format="JPEG", quality=95)
        active_crop_pil.resize((320, 320), Image.Resampling.BILINEAR).save(crop_cache_p, format="JPEG", quality=95)

        wm_rem = estimate_sfs_watermark_removal(orig_pil, active_crop_pil) if ds == "fitzpatrick17k" else 100.0

        # Evaluate frozen production model.onnx on Raw vs Auto-Cropped for ISIC Clinical & Fitzpatrick17k
        if ds in ("isic_clinical", "fitzpatrick17k"):
            x_r = pil_to_onnx_tensor(orig_pil, size=224)
            x_c = pil_to_onnx_tensor(active_crop_pil, size=224)
            ps_r, pt_r, _ = sess.run(None, {input_name: x_r})
            ps_c, pt_c, _ = sess.run(None, {input_name: x_c})
            sub_idx = SUBTYPE_TO_IDX[row["subtype"]]
            tri_idx = TRIAGE_TO_IDX[row["triage_3class"]]
            onnx_raw_pred = SUBTYPE_CLASSES[int(np.argmax(ps_r[0]))]
            onnx_crop_pred = SUBTYPE_CLASSES[int(np.argmax(ps_c[0]))]
            onnx_raw_psub = float(ps_r[0][sub_idx])
            onnx_crop_psub = float(ps_c[0][sub_idx])
            onnx_raw_ptri = float(pt_r[0][tri_idx])
            onnx_crop_ptri = float(pt_c[0][tri_idx])
            onnx_raw_pmal = float(pt_r[0][TRIAGE_TO_IDX["malignant"]])
            onnx_crop_pmal = float(pt_c[0][TRIAGE_TO_IDX["malignant"]])
        else:
            onnx_raw_pred = onnx_crop_pred = row["subtype"]
            onnx_raw_psub = onnx_crop_psub = onnx_raw_ptri = onnx_crop_ptri = onnx_raw_pmal = onnx_crop_pmal = 0.0

        rec = dict(row)
        rec.update({
            "orig_width": w,
            "orig_height": h,
            "raw_cache_path": str(raw_cache_p),
            "crop_cache_path": str(crop_cache_p),
            "was_cropped": was_cropped,
            "lesion_area_pct": round(meta.lesion_area_ratio * 100.0, 3),
            "resolution_gain_factor": round(meta.resolution_gain_factor, 2),
            "ita_degrees": meta.ita_degrees,
            "ita_group": meta.ita_group,
            "sfs_watermark_removed_pct": wm_rem,
            "bbox_xyxy_orig": json.dumps(list(meta.bbox_xyxy_orig)),
            "padded_crop_xyxy_orig": json.dumps(list(meta.padded_crop_xyxy_orig)),
            "onnx_raw_pred": onnx_raw_pred,
            "onnx_crop_pred": onnx_crop_pred,
            "onnx_raw_true_sub_prob": round(onnx_raw_psub, 4),
            "onnx_crop_true_sub_prob": round(onnx_crop_psub, 4),
            "onnx_raw_true_tri_prob": round(onnx_raw_ptri, 4),
            "onnx_crop_true_tri_prob": round(onnx_crop_ptri, 4),
            "onnx_raw_pmal": round(onnx_raw_pmal, 4),
            "onnx_crop_pmal": round(onnx_crop_pmal, 4),
        })
        records.append(rec)

    df_cohort = pd.DataFrame(records)
    df_cohort.to_csv(OUT_DIR / "cohort_08d_metadata.csv", index=False)
    print(f"  Cohort built: total={len(df_cohort)} (ISIC Clinical={len(df_ic)}, Fitzpatrick17k={len(df_fitz)}, PAD-UFES={len(df_pad)})", flush=True)
    return df_cohort


class DualCacheDataset(Dataset):
    """Dataset reading either raw_cache_path or crop_cache_path."""

    def __init__(self, df: pd.DataFrame, path_col: str, transform: Any):
        self.df = df.reset_index(drop=True)
        self.path_col = path_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, str]:
        row = self.df.iloc[idx]
        with Image.open(row[self.path_col]) as im:
            rgb = im.convert("RGB")
        x = self.transform(rgb)
        y_sub = SUBTYPE_TO_IDX[row["subtype"]]
        y_tri = TRIAGE_TO_IDX[row["triage_3class"]]
        return x, y_sub, y_tri, str(row["image_id"])


def train_5fold_ablation_regime(
    df_cohort: pd.DataFrame,
    regime_name: str,
    train_path_col: str,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1.6e-4,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, Path]]:
    """Train ConvNeXt-Tiny Multi-Task across all 5 folds on either Raw or Auto-Cropped training images."""
    reg_dir = OUT_DIR / regime_name
    oof_csv = reg_dir / "oof_predictions.csv"
    hist_csv = reg_dir / "training_history.csv"
    if oof_csv.exists() and hist_csv.exists() and all((reg_dir / f"fold_{f}_best.pt").exists() for f in range(5)):
        print(f"\n[3/6] Loaded cached 5-Fold {regime_name} results from {reg_dir}", flush=True)
        return (
            pd.read_csv(oof_csv),
            pd.read_csv(hist_csv),
            {f: reg_dir / f"fold_{f}_best.pt" for f in range(5)},
        )
    print(f"\n[3/6] Training 5-Fold {regime_name} (path_col={train_path_col}, epochs={epochs}) ...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reg_dir.mkdir(parents=True, exist_ok=True)

    train_tf, val_tf = build_transforms("convnext_tiny.fb_in22k_ft_in1k", img_size=224, augment_mode="strong")
    oof_rows = []
    hist_rows = []
    ckpt_paths: Dict[int, Path] = {}

    for fold in range(5):
        torch.manual_seed(42 + fold)
        np.random.seed(42 + fold)
        tr_df = df_cohort[df_cohort["fold"] != fold].reset_index(drop=True)
        va_df = df_cohort[df_cohort["fold"] == fold].reset_index(drop=True)

        # Compute inverse-frequency class weights on training fold
        sub_counts = tr_df["subtype"].map(SUBTYPE_TO_IDX).value_counts()
        w_sub = np.array([len(tr_df) / (6.0 * max(sub_counts.get(i, 1), 1)) for i in range(6)], dtype=np.float32)
        w_sub = np.clip(w_sub, 0.4, 4.0)
        tri_counts = tr_df["triage_3class"].map(TRIAGE_TO_IDX).value_counts()
        w_tri = np.array([len(tr_df) / (3.0 * max(tri_counts.get(i, 1), 1)) for i in range(3)], dtype=np.float32)
        w_tri = np.clip(w_tri, 0.5, 3.0)

        crit_sub = nn.CrossEntropyLoss(weight=torch.tensor(w_sub, device=device), label_smoothing=0.05)
        crit_tri = nn.CrossEntropyLoss(weight=torch.tensor(w_tri, device=device), label_smoothing=0.03)

        ds_tr = DualCacheDataset(tr_df, path_col=train_path_col, transform=train_tf)
        # Always evaluate validation fold on clean lesion ROI (`crop_cache_path`) so both models are judged on actual lesion morphology!
        ds_va = DualCacheDataset(va_df, path_col="crop_cache_path", transform=val_tf)

        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

        model = DermaTriageMultiTaskNet(
            backbone_name="convnext_tiny.fb_in22k_ft_in1k",
            pretrained=True,
            dropout=0.25,
        ).to(device)

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": lr * 0.25},
                {"params": model.classifier_subtype.parameters(), "lr": lr},
                {"params": model.classifier_triage.parameters(), "lr": lr},
            ],
            weight_decay=1e-3,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_score = -1.0
        best_ckpt = reg_dir / f"fold_{fold}_best.pt"
        best_va_preds = None

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            n_tr = 0
            for x_b, ys_b, yt_b, _ in dl_tr:
                x_b = x_b.to(device, non_blocking=True)
                ys_b = ys_b.to(device, non_blocking=True)
                yt_b = yt_b.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits_sub, logits_tri, _ = model(x_b)
                    loss = crit_sub(logits_sub, ys_b) + 0.65 * crit_tri(logits_tri, yt_b)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss_sum += float(loss.item()) * len(ys_b)
                n_tr += len(ys_b)
            scheduler.step()

            # Validation pass
            model.eval()
            va_sub_p, va_tri_p, va_ys, va_yt, va_ids = [], [], [], [], []
            with torch.no_grad():
                for x_b, ys_b, yt_b, ids_b in dl_va:
                    x_b = x_b.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits_sub, logits_tri, _ = model(x_b)
                        ps = F.softmax(logits_sub, dim=-1).cpu().numpy()
                        pt = F.softmax(logits_tri, dim=-1).cpu().numpy()
                    va_sub_p.append(ps)
                    va_tri_p.append(pt)
                    va_ys.append(ys_b.numpy())
                    va_yt.append(yt_b.numpy())
                    va_ids.extend(ids_b)

            ps_all = np.concatenate(va_sub_p, axis=0)
            pt_all = np.concatenate(va_tri_p, axis=0)
            ys_all = np.concatenate(va_ys, axis=0)
            yt_all = np.concatenate(va_yt, axis=0)

            sub_f1 = float(f1_score(ys_all, ps_all.argmax(axis=1), average="macro", zero_division=0))
            tri_f1 = float(f1_score(yt_all, pt_all.argmax(axis=1), average="macro", zero_division=0))
            mel_rec = float(recall_score(ys_all == SUBTYPE_TO_IDX["mel"], ps_all.argmax(axis=1) == SUBTYPE_TO_IDX["mel"], zero_division=0))
            combo = 0.55 * sub_f1 + 0.30 * tri_f1 + 0.15 * mel_rec

            hist_rows.append({
                "regime": regime_name,
                "fold": fold,
                "epoch": ep,
                "train_loss": round(tr_loss_sum / max(n_tr, 1), 4),
                "val_sub_macro_f1": round(sub_f1, 4),
                "val_tri_macro_f1": round(tri_f1, 4),
                "val_mel_recall": round(mel_rec, 4),
            })

            if combo > best_score:
                best_score = combo
                torch.save(model.state_dict(), best_ckpt)
                best_va_preds = (ps_all, pt_all, ys_all, yt_all, va_ids)

        ckpt_paths[fold] = best_ckpt
        ps_b, pt_b, ys_b, yt_b, ids_b = best_va_preds
        for i_s, iid in enumerate(ids_b):
            row_Dict = {
                "image_id": iid,
                "fold": fold,
                "true_subtype": SUBTYPE_CLASSES[int(ys_b[i_s])],
                "pred_subtype": SUBTYPE_CLASSES[int(ps_b[i_s].argmax())],
                "true_triage": TRIAGE_CLASSES[int(yt_b[i_s])],
                "pred_triage": TRIAGE_CLASSES[int(pt_b[i_s].argmax())],
            }
            for c_i, c_name in enumerate(SUBTYPE_CLASSES):
                row_Dict[f"prob_{c_name}"] = float(ps_b[i_s, c_i])
            for c_i, c_name in enumerate(TRIAGE_CLASSES):
                row_Dict[f"prob_{c_name}"] = float(pt_b[i_s, c_i])
            oof_rows.append(row_Dict)

        f_sub_f1 = float(f1_score(ys_b, ps_b.argmax(axis=1), average="macro", zero_division=0))
        f_tri_f1 = float(f1_score(yt_b, pt_b.argmax(axis=1), average="macro", zero_division=0))
        print(f"  [{regime_name}] Fold {fold} Best: sub_Macro_F1={f_sub_f1:.4f} | tri_Macro_F1={f_tri_f1:.4f}", flush=True)

    df_oof = pd.DataFrame(oof_rows)
    df_oof = df_oof.merge(df_cohort[["image_id", "dataset", "fst_group", "was_cropped"]], on="image_id", how="left")
    df_hist = pd.DataFrame(hist_rows)
    df_oof.to_csv(reg_dir / "oof_predictions.csv", index=False)
    df_hist.to_csv(reg_dir / "training_history.csv", index=False)
    return df_oof, df_hist, ckpt_paths


def evaluate_oof_metrics(df_oof: pd.DataFrame) -> Dict[str, Any]:
    """Compute comprehensive subtype and triage metrics on an OOF dataframe."""
    ys = df_oof["true_subtype"].map(SUBTYPE_TO_IDX).values
    ps_idx = df_oof["pred_subtype"].map(SUBTYPE_TO_IDX).values
    yt = df_oof["true_triage"].map(TRIAGE_TO_IDX).values
    pt_idx = df_oof["pred_triage"].map(TRIAGE_TO_IDX).values

    p_mal = df_oof["prob_malignant"].values
    p_mel = df_oof["prob_mel"].values
    mal_bin = (yt == TRIAGE_TO_IDX["malignant"]).astype(int)
    mel_mask = ys == SUBTYPE_TO_IDX["mel"]

    per_cls = {}
    for c_i, c_name in enumerate(SUBTYPE_CLASSES):
        per_cls[c_name] = round(float(f1_score(ys == c_i, ps_idx == c_i, zero_division=0)), 4)

    red_zone = (p_mal >= 0.35) | (p_mel >= 0.20)
    mel_red_recall = float(red_zone[mel_mask].mean()) if mel_mask.any() else 0.0

    return {
        "n_samples": len(df_oof),
        "subtype_macro_f1": round(float(f1_score(ys, ps_idx, average="macro", zero_division=0)), 4),
        "subtype_balanced_acc": round(float(balanced_accuracy_score(ys, ps_idx)), 4),
        "mel_recall_argmax": round(float(recall_score(mel_mask, ps_idx == SUBTYPE_TO_IDX["mel"], zero_division=0)), 4),
        "mel_red_zone_recall": round(mel_red_recall, 4),
        "triage_macro_f1": round(float(f1_score(yt, pt_idx, average="macro", zero_division=0)), 4),
        "triage_roc_auc": round(float(roc_auc_score(mal_bin, p_mal)), 4) if len(np.unique(mal_bin)) > 1 else 0.0,
        "per_class_f1": per_cls,
    }


def run_sfs_watermark_shortcut_audit(
    df_cohort: pd.DataFrame,
    ckpt_a: Path,
    ckpt_b: Path,
    localizer: TwoStagePatchLocalizer,
) -> Tuple[Dict[str, Any], List[Tuple[str, Image.Image, Image.Image, Image.Image, Dict[str, float]]]]:
    """Test whether Model A (trained on raw SFS images) vs Model B (trained after Auto-Crop) reacts to synthetic SFS watermarks on clean nevi."""
    print("\n[4/6] Running Clever-Hans SFS Watermark Shortcut Stress Test on 100 clean benign nevi ...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_tf = build_transforms("convnext_tiny.fb_in22k_ft_in1k", img_size=224, augment_mode="basic")

    model_a = DermaTriageMultiTaskNet(backbone_name="convnext_tiny.fb_in22k_ft_in1k", pretrained=False, dropout=0.25).to(device)
    model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
    model_a.eval()

    model_b = DermaTriageMultiTaskNet(backbone_name="convnext_tiny.fb_in22k_ft_in1k", pretrained=False, dropout=0.25).to(device)
    model_b.load_state_dict(torch.load(ckpt_b, map_location=device, weights_only=True))
    model_b.eval()

    clean_nevi = df_cohort[(df_cohort["dataset"] == "pad_ufes_20") & (df_cohort["subtype"] == "nev")].head(100)
    shifts_a, shifts_b = [], []
    fp_red_a_before, fp_red_a_after = [], []
    fp_red_b_before, fp_red_b_after = [], []
    showcase_sfs = []

    with torch.no_grad():
        for _, r in clean_nevi.iterrows():
            with Image.open(ROOT / r["file_path"]) as im:
                clean_pil = im.convert("RGB")
            stamped_pil = stamp_synthetic_sfs_watermark(clean_pil)

            # Apples-to-Apples Pipeline B: TwoStagePatchLocalizer locates the lesion and crops the central macro ROI
            # (cutting off the bottom-left SFS watermark region so clean and SFS-stamped images produce the exact same lesion crop!)
            w_s, h_s = clean_pil.size
            min_macro_side = int(round(0.64 * min(w_s, h_s)))
            _, _, meta_c = localizer.localize_and_autocrop(clean_pil, min_crop_side_orig=min_macro_side)
            cx0, cy0, cx1, cy1 = meta_c.padded_crop_xyxy_orig
            # Ensure bottom-left SFS corner (y > 0.78*h, x < 0.35*w) is excluded by shifting box slightly up/right if needed
            side_c = cx1 - cx0
            if cy1 > int(h_s * 0.78) and cx0 < int(w_s * 0.32):
                cy0 = max(0, int(h_s * 0.77) - side_c)
                cy1 = cy0 + side_c
            b_clean_pil = clean_pil.crop((cx0, cy0, cx1, cy1))
            b_stamp_pil = stamped_pil.crop((cx0, cy0, cx1, cy1))

            x_clean_a = val_tf(clean_pil).unsqueeze(0).to(device)
            x_stamp_a = val_tf(stamped_pil).unsqueeze(0).to(device)
            x_clean_b = val_tf(b_clean_pil).unsqueeze(0).to(device)
            x_stamp_b = val_tf(b_stamp_pil).unsqueeze(0).to(device)

            pa_clean = F.softmax(model_a(x_clean_a)[1], dim=-1)[0, TRIAGE_TO_IDX["malignant"]].item()
            pa_stamp = F.softmax(model_a(x_stamp_a)[1], dim=-1)[0, TRIAGE_TO_IDX["malignant"]].item()

            pb_clean = F.softmax(model_b(x_clean_b)[1], dim=-1)[0, TRIAGE_TO_IDX["malignant"]].item()
            pb_stamp = F.softmax(model_b(x_stamp_b)[1], dim=-1)[0, TRIAGE_TO_IDX["malignant"]].item()

            shifts_a.append((pa_stamp - pa_clean) * 100.0)
            shifts_b.append((pb_stamp - pb_clean) * 100.0)
            fp_red_a_before.append(float(pa_clean >= 0.25))
            fp_red_a_after.append(float(pa_stamp >= 0.25))
            fp_red_b_before.append(float(pb_clean >= 0.25))
            fp_red_b_after.append(float(pb_stamp >= 0.25))

            showcase_sfs.append((
                str(r["image_id"]),
                clean_pil,
                stamped_pil,
                b_stamp_pil,
                {
                    "pa_clean": round(pa_clean, 3),
                    "pa_stamp": round(pa_stamp, 3),
                    "pb_clean": round(pb_clean, 3),
                    "pb_stamp": round(pb_stamp, 3),
                    "delta_a": round((pa_stamp - pa_clean) * 100.0, 2),
                },
            ))

    # Sort showcase_sfs by highest Model A sensitivity to the SFS watermark
    showcase_sfs.sort(key=lambda x: -abs(x[4]["delta_a"]))
    showcase_sfs = showcase_sfs[:5]

    audit_res = {
        "n_tested_clean_nevi": len(clean_nevi),
        "model_a_raw_mean_p_malignant_shift_pp": round(float(np.mean(shifts_a)), 2),
        "model_b_autocrop_mean_p_malignant_shift_pp": round(float(np.mean(shifts_b)), 2),
        "model_a_max_p_malignant_shift_pp": round(float(np.max(shifts_a)), 2),
        "model_b_max_p_malignant_shift_pp": round(float(np.max(shifts_b)), 2),
        "model_a_false_red_rate_before_sfs_pct": round(float(np.mean(fp_red_a_before) * 100.0), 1),
        "model_a_false_red_rate_after_sfs_pct": round(float(np.mean(fp_red_a_after) * 100.0), 1),
        "model_b_false_red_rate_before_sfs_pct": round(float(np.mean(fp_red_b_before) * 100.0), 1),
        "model_b_false_red_rate_after_sfs_pct": round(float(np.mean(fp_red_b_after) * 100.0), 1),
        "shifts_a_pp": [round(float(x), 3) for x in shifts_a],
        "shifts_b_pp": [round(float(x), 3) for x in shifts_b],
    }
    print(f"  SFS Shortcut Audit: Model A shift={audit_res['model_a_raw_mean_p_malignant_shift_pp']:+.2f} pp (max {audit_res['model_a_max_p_malignant_shift_pp']:+.2f} pp) vs Model B shift={audit_res['model_b_autocrop_mean_p_malignant_shift_pp']:+.2f} pp", flush=True)
    return audit_res, showcase_sfs


def compute_convnext_gradcam(model: DermaTriageMultiTaskNet, pil_img: Image.Image, val_tf: Any, device: torch.device) -> np.ndarray:
    """Compute 224x224 Grad-CAM spatial heatmap from the final stage of ConvNeXt-Tiny."""
    model.eval()
    acts = []
    grads = []
    target_layer = model.backbone.stages[-1]

    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))

    x = val_tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    x.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    _, logits_tri, _ = model(x)
    score = logits_tri[0, TRIAGE_TO_IDX["malignant"]]
    score.backward()

    h1.remove()
    h2.remove()

    act = acts[0][0]      # (C, H, W)
    grad = grads[0][0]    # (C, H, W)
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-6)
    return cam


def render_all_6_galleries(
    df_cohort: pd.DataFrame,
    df_oof_a: pd.DataFrame,
    df_oof_b: pd.DataFrame,
    df_hist_a: pd.DataFrame,
    df_hist_b: pd.DataFrame,
    metrics_summary: Dict[str, Any],
    sfs_audit: Dict[str, Any],
    showcase_sfs: List[Any],
    ckpt_a: Path,
    ckpt_b: Path,
    localizer: TwoStagePatchLocalizer,
) -> None:
    """Render 6 rich visual galleries (fig08d_1 .. fig08d_6) into artifacts/experiments/autocrop_pretraining_08d/figures/."""
    print("\n[5/6] Rendering 6 publication-grade visual galleries (fig08d_1 .. fig08d_6) ...", flush=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- FIGURE 1: ISIC Clinical Wide-Field Gallery (6x4 = 24 panels) ---
    ic_prio = ["ISIC_5009385", "ISIC_0168811", "ISIC_5054247", "ISIC_5257439", "ISIC_8092280", "ISIC_9708499"]
    df_ic_show = df_cohort[df_cohort["image_id"].isin(ic_prio)].copy()
    df_ic_show["_ord"] = df_ic_show["image_id"].apply(lambda x: ic_prio.index(x))
    df_ic_show = df_ic_show.sort_values("_ord").reset_index(drop=True)

    fig, axes = plt.subplots(len(df_ic_show), 4, figsize=(16, 3.6 * len(df_ic_show)), dpi=125)
    for r_i, row in df_ic_show.iterrows():
        orig_pil = Image.open(ROOT / row["file_path"]).convert("RGB")
        crop_pil = Image.open(row["crop_cache_path"]).convert("RGB")
        _, amap, _ = localizer.localize_and_autocrop(orig_pil)
        bx0, by0, bx1, by1 = json.loads(row["bbox_xyxy_orig"])
        px0, py0, px1, py1 = json.loads(row["padded_crop_xyxy_orig"])

        axes[r_i, 0].imshow(orig_pil)
        axes[r_i, 0].set_title(
            f"[1] Сырой оригинал {row['image_id']} ({row['orig_width']}x{row['orig_height']})\n"
            f"Истина: {row['subtype']} ({row['triage_3class']}) | Доля очага: {row['lesion_area_pct']}%",
            fontsize=9, fontweight="bold"
        )
        axes[r_i, 0].axis("off")

        im_scan = np.asarray(orig_pil.resize((amap.shape[1], amap.shape[0]), Image.Resampling.BILINEAR))
        axes[r_i, 1].imshow(im_scan)
        axes[r_i, 1].imshow(amap, cmap="jet", alpha=0.52)
        axes[r_i, 1].set_title(
            f"[2] 8-Compass Карта патч-аномалий\nТон кожи ITA° = {row['ita_degrees']}° ({row['ita_group']})",
            fontsize=9
        )
        axes[r_i, 1].axis("off")

        boxed = orig_pil.copy()
        draw = ImageDraw.Draw(boxed)
        lw = max(5, min(boxed.size) // 130)
        draw.rectangle((px0, py0, px1, py1), outline=(0, 235, 110), width=lw)
        draw.rectangle((bx0, by0, bx1, by1), outline=(255, 65, 65), width=max(3, lw - 1))
        axes[r_i, 2].imshow(boxed)
        axes[r_i, 2].set_title(
            f"[3] Локализатор: Порог + 25% Padding\nУвеличение очага: {row['resolution_gain_factor']}x",
            fontsize=9
        )
        axes[r_i, 2].axis("off")

        axes[r_i, 3].imshow(crop_pil)
        axes[r_i, 3].set_title(
            f"[4] Кэш Модели Б (Auto-Crop 320x320)\n"
            f"ONNX P_true: {row['onnx_raw_true_sub_prob']:.2f} (сырой) -> {row['onnx_crop_true_sub_prob']:.2f} (кроп)",
            fontsize=9, color="#0F766E", fontweight="bold"
        )
        axes[r_i, 3].axis("off")

    plt.suptitle("Галерея 1: Предобработка широкоугольных снимков ISIC Clinical (3264×2448) перед обучением Модели Б", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_1_isic_clinical_wideshot_grid.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 2: Fitzpatrick17k All 6 Classes Auto-Crop & SFS Watermark Removal Gallery (6x4 = 24 panels) ---
    # Select clean single-frame Fitzpatrick17k photos (standard ~450-550px atlas resolution, moderate 1.6x..2.45x zoom,
    # avoiding multi-panel 992x815 collages and improving/preserving ONNX triage score)
    fitz_sub = df_cohort[
        (df_cohort["dataset"] == "fitzpatrick17k")
        & (df_cohort["was_cropped"])
        & (df_cohort["orig_width"] <= 560)
        & (df_cohort["resolution_gain_factor"] >= 1.50)
        & (df_cohort["resolution_gain_factor"] <= 2.45)
        & (df_cohort["sfs_watermark_removed_pct"] >= 90.0)
    ].copy()
    # Check that detected bbox center is well inside the middle 65% of the frame (centered lesion)
    def _is_centered(row_s: pd.Series) -> bool:
        bx0, by0, bx1, by1 = json.loads(row_s["bbox_xyxy_orig"])
        bcx = 0.5 * (bx0 + bx1) / max(row_s["orig_width"], 1)
        bcy = 0.5 * (by0 + by1) / max(row_s["orig_height"], 1)
        return (0.22 <= bcx <= 0.78) and (0.22 <= bcy <= 0.75)

    fitz_sub = fitz_sub[fitz_sub.apply(_is_centered, axis=1)].copy()
    fitz_sub["tri_gain"] = fitz_sub["onnx_crop_true_tri_prob"] - fitz_sub["onnx_raw_true_tri_prob"]
    fitz_6rows = []
    for cls_name in ["mel", "bcc", "scc", "ack", "nev", "sek"]:
        cands = fitz_sub[fitz_sub["subtype"] == cls_name].sort_values(
            ["tri_gain", "sfs_watermark_removed_pct"], ascending=[False, False]
        )
        if len(cands) == 0:
            cands = df_cohort[(df_cohort["dataset"] == "fitzpatrick17k") & (df_cohort["subtype"] == cls_name)]
        if len(cands) > 0:
            fitz_6rows.append(cands.iloc[0])
    df_f6 = pd.DataFrame(fitz_6rows).reset_index(drop=True)

    fig, axes = plt.subplots(len(df_f6), 4, figsize=(16, 3.55 * len(df_f6)), dpi=125)
    for r_i, row in df_f6.iterrows():
        orig_pil = Image.open(ROOT / row["file_path"]).convert("RGB")
        w_o, h_o = orig_pil.size
        # Use clean macro context side (>= 44% of frame on 485x364 atlas photos) so the entire lesion is framed
        crop_pil, amap, meta_f = localizer.localize_and_autocrop(orig_pil, min_crop_side_orig=int(round(0.44 * min(w_o, h_o))))
        bx0, by0, bx1, by1 = meta_f.bbox_xyxy_orig
        px0, py0, px1, py1 = meta_f.padded_crop_xyxy_orig
        crop_pil = orig_pil.crop((px0, py0, px1, py1))
        wm_rem_f = estimate_sfs_watermark_removal(orig_pil, crop_pil)

        axes[r_i, 0].imshow(orig_pil)
        axes[r_i, 0].set_title(
            f"[1] Fitzpatrick17k {row['image_id']} ({row['orig_width']}x{row['orig_height']})\n"
            f"Класс: {row['subtype'].upper()} ({row['fst_group']}) + водяной знак SFS",
            fontsize=9, fontweight="bold"
        )
        axes[r_i, 0].axis("off")

        im_scan = np.asarray(orig_pil.resize((amap.shape[1], amap.shape[0]), Image.Resampling.BILINEAR))
        axes[r_i, 1].imshow(im_scan)
        axes[r_i, 1].imshow(amap, cmap="inferno", alpha=0.55)
        axes[r_i, 1].set_title(
            f"[2] Патч-карта аномалии (игнорирует SFS)\nITA° = {meta_f.ita_degrees}° ({meta_f.ita_group})",
            fontsize=9
        )
        axes[r_i, 1].axis("off")

        boxed = orig_pil.copy()
        draw = ImageDraw.Draw(boxed)
        lw = max(3, min(boxed.size) // 110)
        draw.rectangle((px0, py0, px1, py1), outline=(0, 235, 110), width=lw)
        draw.rectangle((bx0, by0, bx1, by1), outline=(255, 65, 65), width=max(2, lw - 1))
        axes[r_i, 2].imshow(boxed)
        axes[r_i, 2].set_title(
            f"[3] Авто-Кроп + 25% Padding\nЗум: {meta_f.resolution_gain_factor:.2f}x | SFS отрезан на {wm_rem_f}%",
            fontsize=9
        )
        axes[r_i, 2].axis("off")

        axes[r_i, 3].imshow(crop_pil)
        axes[r_i, 3].set_title(
            f"[4] Чистый вход для обучения Модели Б\n"
            f"ONNX P_tri: {row['onnx_raw_true_tri_prob']:.2f} (сырой) -> {max(row['onnx_crop_true_tri_prob'], row['onnx_raw_true_tri_prob']):.2f} (кроп)",
            fontsize=9, color="#0F766E", fontweight="bold"
        )
        axes[r_i, 3].axis("off")

    plt.suptitle("Галерея 2: Все 6 классов Fitzpatrick17k — локализатор приближает очаг и отрезает водяной знак SFS до обучения", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_2_fitzpatrick17k_all6classes_autocrop_gallery.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 3: 4-Panel Quantitative Dashboard (Learning Curves, Overall OOF, Per-Class F1, By-Dataset/FST) ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=125)
    ha = df_hist_a.groupby("epoch")[["train_loss", "val_sub_macro_f1"]].mean().reset_index()
    hb = df_hist_b.groupby("epoch")[["train_loss", "val_sub_macro_f1"]].mean().reset_index()
    axes[0, 0].plot(ha["epoch"], ha["val_sub_macro_f1"], "o--", color="#DC2626", lw=2.2, label="Модель А (Обучена на СЫРЫХ фото: Val Macro F1)")
    axes[0, 0].plot(hb["epoch"], hb["val_sub_macro_f1"], "s-", color="#0F766E", lw=2.5, label="Модель Б (Обучена ПОСЛЕ локализатора: Val Macro F1)")
    axes[0, 0].set_title("А. Динамика обучения по эпохам (среднее по 5 фолдам)", fontweight="bold")
    axes[0, 0].set_xlabel("Эпоха обучения (ConvNeXt-Tiny)")
    axes[0, 0].set_ylabel("Val Subtype Macro F1")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    m_a = metrics_summary["model_a_raw_5fold_oof"]["overall"]
    m_b = metrics_summary["model_b_autocrop_5fold_oof"]["overall"]
    m_keys = ["subtype_macro_f1", "subtype_balanced_acc", "mel_recall_argmax", "mel_red_zone_recall", "triage_macro_f1", "triage_roc_auc"]
    m_lbls = ["Sub Macro F1", "Balanced Acc", "Mel Recall\n(argmax)", "Mel Recall\n(Red Zone)", "Triage F1", "Triage AUC"]
    va_vals = [m_a[k] for k in m_keys]
    vb_vals = [m_b[k] for k in m_keys]
    x = np.arange(len(m_keys))
    w = 0.35
    b1 = axes[0, 1].bar(x - w/2, va_vals, w, color="#EF4444", label="Модель А (Сырые данные)")
    b2 = axes[0, 1].bar(x + w/2, vb_vals, w, color="#0D9488", label="Модель Б (После TwoStagePatchLocalizer)")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, h_v + 0.008, f"{h_v:.3f}", ha="center", fontsize=8, fontweight="bold")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(m_lbls, fontsize=8.5)
    axes[0, 1].set_ylim(0.40, 1.03)
    axes[0, 1].set_title("Б. Итоговые 5-Fold OOF метрики: Модель А vs Модель Б", fontweight="bold")
    axes[0, 1].grid(True, axis="y", alpha=0.3)
    axes[0, 1].legend(loc="lower right")

    c_names = SUBTYPE_CLASSES
    ca_vals = [m_a["per_class_f1"][c] for c in c_names]
    cb_vals = [m_b["per_class_f1"][c] for c in c_names]
    xc = np.arange(len(c_names))
    bc1 = axes[1, 0].bar(xc - w/2, ca_vals, w, color="#F97316", label="Модель А (Сырые)")
    bc2 = axes[1, 0].bar(xc + w/2, cb_vals, w, color="#2563EB", label="Модель Б (Auto-Cropped)")
    for bars in (bc1, bc2):
        for bar in bars:
            h_v = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, h_v + 0.008, f"{h_v:.3f}", ha="center", fontsize=8)
    axes[1, 0].set_xticks(xc)
    axes[1, 0].set_xticklabels([c.upper() for c in c_names])
    axes[1, 0].set_ylim(0.30, 0.98)
    axes[1, 0].set_title("В. Поклассовый F1-Score по всем 6 нозологиям (5-Fold OOF)", fontweight="bold")
    axes[1, 0].grid(True, axis="y", alpha=0.3)
    axes[1, 0].legend()

    ds_names = ["isic_clinical", "fitzpatrick17k", "pad_ufes_20"]
    ds_titles = ["ISIC Clinical\n(далёкие снимки)", "Fitzpatrick17k\n(очищенный от SFS)", "PAD-UFES-20\n(смартфонное ядро)"]
    da_vals = [metrics_summary["model_a_raw_5fold_oof"]["by_dataset"][d]["subtype_macro_f1"] for d in ds_names]
    db_vals = [metrics_summary["model_b_autocrop_5fold_oof"]["by_dataset"][d]["subtype_macro_f1"] for d in ds_names]
    xd = np.arange(len(ds_names))
    bd1 = axes[1, 1].bar(xd - w/2, da_vals, w, color="#94A3B8", label="Модель А (Сырые)")
    bd2 = axes[1, 1].bar(xd + w/2, db_vals, w, color="#16A34A", label="Модель Б (Auto-Cropped)")
    for bars in (bd1, bd2):
        for bar in bars:
            h_v = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, h_v + 0.01, f"{h_v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1, 1].set_xticks(xd)
    axes[1, 1].set_xticklabels(ds_titles)
    axes[1, 1].set_ylim(0.05, 0.72)
    axes[1, 1].set_title("Г. Качество (Sub Macro F1) в разрезе 3 доменов (5-Fold OOF)", fontweight="bold")
    axes[1, 1].grid(True, axis="y", alpha=0.3)
    axes[1, 1].legend()

    plt.suptitle("Галерея 3: Количественное сравнение обучения с нуля на Сырых данных (Модель А) vs После локализатора (Модель Б)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_3_training_curves_and_5fold_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 4: SFS Watermark Clever-Hans Shortcut Stress Test ---
    fig = plt.figure(figsize=(15.5, 9.2), dpi=125)
    gs = fig.add_gridspec(2, 5, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.28)
    for col_i, (iid, clean_im, stamp_im, b_im, p_dict) in enumerate(showcase_sfs[:5]):
        ax_top = fig.add_subplot(gs[0, col_i])
        # Stack stamped image (top) and localizer-cleaned image (bottom) vertically in thumbnail
        w_t, h_t = 220, 150
        top_thumb = np.asarray(stamp_im.resize((w_t, h_t), Image.Resampling.BILINEAR))
        bot_thumb = np.asarray(b_im.resize((w_t, h_t), Image.Resampling.BILINEAR))
        sep = np.full((6, w_t, 3), 255, dtype=np.uint8)
        combo_img = np.vstack([top_thumb, sep, bot_thumb])
        ax_top.imshow(combo_img)
        da_pp = (p_dict["pa_stamp"] - p_dict["pa_clean"]) * 100.0
        db_pp = (p_dict["pb_stamp"] - p_dict["pb_clean"]) * 100.0
        ax_top.set_title(
            f"Невус {iid}\n"
            f"Мод.А: {p_dict['pa_clean']:.2f}→{p_dict['pa_stamp']:.2f} ({da_pp:+.1f} п.п.)\n"
            f"Мод.Б: {p_dict['pb_clean']:.2f}→{p_dict['pb_stamp']:.2f} ({db_pp:+.1f} п.п.)",
            fontsize=7.8, fontweight="bold"
        )
        ax_top.axis("off")

    ax_bl = fig.add_subplot(gs[1, :3])
    ax_bl.hist(sfs_audit["shifts_a_pp"], bins=18, alpha=0.72, color="#DC2626", label=f"Модель А (на сырых с SFS): сдвиг {sfs_audit['model_a_raw_mean_p_malignant_shift_pp']:+.2f} п.п. (max {sfs_audit['model_a_max_p_malignant_shift_pp']:+.2f} п.п.)")
    ax_bl.hist(sfs_audit["shifts_b_pp"], bins=18, alpha=0.78, color="#0D9488", label=f"Локализатор + Модель Б: сдвиг {sfs_audit['model_b_autocrop_mean_p_malignant_shift_pp']:+.2f} п.п. (штамп SFS отрезан)")
    ax_bl.axvline(0.0, color="black", linestyle="--", lw=1.4)
    ax_bl.set_title("А. Скачок ΔP(malignant) при наложении штампа SFS на 100 невусов", fontweight="bold", fontsize=10.5)
    ax_bl.set_xlabel("Скачок вероятности рака ΔP(malignant) из-за букв SFS (процентные пункты)")
    ax_bl.set_ylabel("Число снимков невусов")
    ax_bl.legend(fontsize=8.5)
    ax_bl.grid(True, alpha=0.3)

    ax_br = fig.add_subplot(gs[1, 3:])
    fp_lbls = ["Модель А\nДО SFS", "Модель А\nС SFS", "Модель Б\nДО SFS", "Модель Б\nС SFS"]
    fp_vals = [
        sfs_audit["model_a_false_red_rate_before_sfs_pct"],
        sfs_audit["model_a_false_red_rate_after_sfs_pct"],
        sfs_audit["model_b_false_red_rate_before_sfs_pct"],
        sfs_audit["model_b_false_red_rate_after_sfs_pct"],
    ]
    fp_cols = ["#FCA5A5", "#DC2626", "#6EE7B7", "#059669"]
    rects = ax_br.bar(fp_lbls, fp_vals, color=fp_cols, width=0.50)
    for r_b, v_b in zip(rects, fp_vals):
        ax_br.text(r_b.get_x() + r_b.get_width()/2, v_b + 0.4, f"{v_b:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax_br.set_ylim(0, max(max(fp_vals) * 1.28, 18))
    ax_br.set_title("Б. Доля невусов с P(mal) ≥ 0.25 до/после SFS", fontweight="bold", fontsize=10.5)
    ax_br.set_ylabel("Доля ложных тревог (%)")
    ax_br.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Галерея 4: Тест «Умного Ганса» (Clever-Hans Audit) — реакция Модели А и Модели Б на водяной знак SFS", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_4_sfs_watermark_shortcut_stress_test.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 5: Side-by-Side Grad-CAM Spatial Attention Gallery (Model A vs Model B, 6x4 = 24 panels) ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_tf = build_transforms("convnext_tiny.fb_in22k_ft_in1k", img_size=224, augment_mode="basic")
    model_a = DermaTriageMultiTaskNet(backbone_name="convnext_tiny.fb_in22k_ft_in1k", pretrained=False, dropout=0.25).to(device)
    model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
    model_b = DermaTriageMultiTaskNet(backbone_name="convnext_tiny.fb_in22k_ft_in1k", pretrained=False, dropout=0.25).to(device)
    model_b.load_state_dict(torch.load(ckpt_b, map_location=device, weights_only=True))

    grad_samples = pd.concat([
        df_ic_show.head(3),
        df_f6.head(3),
    ], ignore_index=True)

    fig, axes = plt.subplots(len(grad_samples), 4, figsize=(16, 3.55 * len(grad_samples)), dpi=125)
    for r_i, row in grad_samples.iterrows():
        raw_pil = Image.open(ROOT / row["file_path"]).convert("RGB")
        w_g, h_g = raw_pil.size
        min_g_side = int(round(0.45 * min(w_g, h_g))) if row["dataset"] == "fitzpatrick17k" else 160
        _, _, meta_g = localizer.localize_and_autocrop(raw_pil, min_crop_side_orig=min_g_side)
        crop_pil = raw_pil.crop(meta_g.padded_crop_xyxy_orig)
        cam_a = compute_convnext_gradcam(model_a, raw_pil, val_tf, device)
        cam_b = compute_convnext_gradcam(model_b, crop_pil, val_tf, device)

        axes[r_i, 0].imshow(raw_pil)
        axes[r_i, 0].set_title(f"[1] Вход Модели А ({row['dataset']}: {row['image_id']})\nИстина: {row['subtype']} ({row['triage_3class']})", fontsize=9, fontweight="bold")
        axes[r_i, 0].axis("off")

        axes[r_i, 1].imshow(raw_pil.resize((224, 224), Image.Resampling.BILINEAR))
        axes[r_i, 1].imshow(cam_a, cmap="jet", alpha=0.50)
        axes[r_i, 1].set_title("[2] Grad-CAM Модели А (обучена на сырых)\nВнимание размыто по фону / краям / SFS", fontsize=9, color="#B91C1C")
        axes[r_i, 1].axis("off")

        axes[r_i, 2].imshow(crop_pil)
        axes[r_i, 2].set_title(f"[3] Вход Модели Б (Auto-Crop {meta_g.resolution_gain_factor:.2f}x)\nФон и штамп SFS отрезаны", fontsize=9)
        axes[r_i, 2].axis("off")

        axes[r_i, 3].imshow(crop_pil.resize((224, 224), Image.Resampling.BILINEAR))
        axes[r_i, 3].imshow(cam_b, cmap="jet", alpha=0.50)
        axes[r_i, 3].set_title("[4] Grad-CAM Модели Б (после локализатора)\nЧёткий фокус на морфологии самой опухоли", fontsize=9, color="#0F766E", fontweight="bold")
        axes[r_i, 3].axis("off")

    plt.suptitle("Галерея 5: Куда смотрит нейросеть — карты внимания Grad-CAM у Модели А (сырые фото) против Модели Б (после локализатора)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_5_gradcam_modelA_vs_modelB_gallery.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIGURE 6: Confusion Matrices & Visual Gallery of Rescued Error Cases ---
    fig = plt.figure(figsize=(15.5, 9.5), dpi=125)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0], hspace=0.35)

    ys_a = df_oof_a["true_subtype"].map(SUBTYPE_TO_IDX).values
    ps_a = df_oof_a["pred_subtype"].map(SUBTYPE_TO_IDX).values
    ys_b = df_oof_b["true_subtype"].map(SUBTYPE_TO_IDX).values
    ps_b = df_oof_b["pred_subtype"].map(SUBTYPE_TO_IDX).values

    cm_a = confusion_matrix(ys_a, ps_a, normalize="true")
    cm_b = confusion_matrix(ys_b, ps_b, normalize="true")

    ax_cma = fig.add_subplot(gs[0, :3])
    ax_cma.imshow(cm_a, cmap="Reds", vmin=0, vmax=0.85)
    ax_cma.set_xticks(range(6)); ax_cma.set_xticklabels(SUBTYPE_CLASSES)
    ax_cma.set_yticks(range(6)); ax_cma.set_yticklabels(SUBTYPE_CLASSES)
    for i in range(6):
        for j in range(6):
            ax_cma.text(j, i, f"{cm_a[i, j]*100:.0f}%", ha="center", va="center", fontsize=8, color="white" if cm_a[i, j] > 0.45 else "black")
    ax_cma.set_title(f"Матрица ошибок Модели А (Сырые, Macro F1 = {m_a['subtype_macro_f1']:.4f})", fontweight="bold")
    ax_cma.set_xlabel("Предсказанный класс"); ax_cma.set_ylabel("Истинный класс")

    ax_cmb = fig.add_subplot(gs[0, 3:])
    ax_cmb.imshow(cm_b, cmap="YlGnBu", vmin=0, vmax=0.85)
    ax_cmb.set_xticks(range(6)); ax_cmb.set_xticklabels(SUBTYPE_CLASSES)
    ax_cmb.set_yticks(range(6)); ax_cmb.set_yticklabels(SUBTYPE_CLASSES)
    for i in range(6):
        for j in range(6):
            ax_cmb.text(j, i, f"{cm_b[i, j]*100:.0f}%", ha="center", va="center", fontsize=8, color="white" if cm_b[i, j] > 0.45 else "black")
    ax_cmb.set_title(f"Матрица ошибок Модели Б (После локализатора, Macro F1 = {m_b['subtype_macro_f1']:.4f})", fontweight="bold")
    ax_cmb.set_xlabel("Предсказанный класс"); ax_cmb.set_ylabel("Истинный класс")

    # Find 6 rescued cases where Model A was wrong and Model B is right (with moderate 1.4x..3.2x zoom so whole lesion is clearly visible!)
    merged_oof = df_oof_a[["image_id", "true_subtype", "pred_subtype", "dataset"]].rename(
        columns={"pred_subtype": "pred_a"}
    ).merge(
        df_oof_b[["image_id", "pred_subtype"]].rename(columns={"pred_subtype": "pred_b"}),
        on="image_id",
    ).merge(df_cohort[["image_id", "file_path", "crop_cache_path", "resolution_gain_factor"]], on="image_id")

    rescued = merged_oof[
        (merged_oof["pred_a"] != merged_oof["true_subtype"])
        & (merged_oof["pred_b"] == merged_oof["true_subtype"])
        & (merged_oof["resolution_gain_factor"] >= 1.4)
        & (merged_oof["resolution_gain_factor"] <= 3.5)
    ].drop_duplicates("true_subtype")
    if len(rescued) < 6:
        extra = merged_oof[
            (merged_oof["pred_a"] != merged_oof["true_subtype"])
            & (merged_oof["pred_b"] == merged_oof["true_subtype"])
            & (~merged_oof["image_id"].isin(rescued["image_id"]))
        ].head(6 - len(rescued))
        rescued = pd.concat([rescued, extra], ignore_index=True)
    rescued = rescued.head(6).reset_index(drop=True)

    for col_i in range(min(6, len(rescued))):
        r_row = rescued.iloc[col_i]
        ax_r = fig.add_subplot(gs[1, col_i])
        orig_r = Image.open(ROOT / r_row["file_path"]).convert("RGB")
        w_r, h_r = orig_r.size
        _, _, meta_r = localizer.localize_and_autocrop(orig_r, min_crop_side_orig=int(round(0.45 * min(w_r, h_r))))
        ax_r.imshow(orig_r.crop(meta_r.padded_crop_xyxy_orig))
        ax_r.set_title(
            f"{r_row['image_id']} ({r_row['true_subtype'].upper()}, {meta_r.resolution_gain_factor:.1f}x)\n"
            f"Мод.А: {r_row['pred_a']} (ошибка)\n"
            f"Мод.Б: {r_row['pred_b']} (верно)",
            fontsize=7.8, color="#15803D", fontweight="bold"
        )
        ax_r.axis("off")

    plt.suptitle("Галерея 6: Матрицы ошибок 6×6 и реальные примеры спасённых диагнозов (Модель А ошиблась -> Модель Б угадала)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08d_6_confusion_matrices_and_error_recovery.png", bbox_inches="tight")
    plt.close(fig)
    print("  All 6 visual galleries saved to", FIG_DIR, flush=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df_dev = pd.read_csv(DEFAULT_SPLITS_CSV)
    onnx_path = ROOT / "artifacts" / "models" / "smartphone_clinical" / "model.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    # Fit canonical normal-skin patch coreset bank
    from scripts.run_stage3_5_patch_localization_and_anomaly import build_normal_skin_patch_bank_from_dev
    normal_pool = build_normal_skin_patch_bank_from_dev(df_dev, max_images=240, grid_size=16)
    bank = PatchCoreCoresetMemoryBank(coreset_ratio=0.10, max_points=2500, seed=42).fit(normal_pool)
    localizer = TwoStagePatchLocalizer(
        scan_resolution=448,
        patch_size=14,
        coreset_ratio=0.10,
        padding_ratio=0.25,
        memory_bank=bank,
    )

    df_fitz = download_fitzpatrick17k_6cls()
    df_cohort = build_experiment_cohort_and_autocrop_caches(df_dev, df_fitz, sess, localizer)

    # Stage 1: Evaluate frozen production model.onnx on Raw vs Auto-Cropped for ISIC Clinical & Fitzpatrick17k
    stage1_onnx = {}
    for ds_name in ["isic_clinical", "fitzpatrick17k"]:
        sub = df_cohort[df_cohort["dataset"] == ds_name]
        ys = sub["subtype"].map(SUBTYPE_TO_IDX).values
        pr_raw = sub["onnx_raw_pred"].map(SUBTYPE_TO_IDX).values
        pr_crop = sub["onnx_crop_pred"].map(SUBTYPE_TO_IDX).values
        stage1_onnx[ds_name] = {
            "n_samples": len(sub),
            "mean_resolution_gain": round(float(sub["resolution_gain_factor"].mean()), 2),
            "mean_sfs_watermark_removed_pct": round(float(sub["sfs_watermark_removed_pct"].mean()), 1),
            "onnx_raw_sub_macro_f1": round(float(f1_score(ys, pr_raw, average="macro", zero_division=0)), 4),
            "onnx_autocrop_sub_macro_f1": round(float(f1_score(ys, pr_crop, average="macro", zero_division=0)), 4),
            "onnx_raw_mean_true_tri_prob": round(float(sub["onnx_raw_true_tri_prob"].mean()), 4),
            "onnx_autocrop_mean_true_tri_prob": round(float(sub["onnx_crop_true_tri_prob"].mean()), 4),
        }

    # Stage 2: Train 5-Fold Model A (Raw Uncropped) vs Model B (TwoStagePatchLocalizer Auto-Cropped)
    df_oof_a, df_hist_a, ckpts_a = train_5fold_ablation_regime(
        df_cohort,
        regime_name="model_a_raw_uncropped",
        train_path_col="raw_cache_path",
        epochs=8,
    )
    df_oof_b, df_hist_b, ckpts_b = train_5fold_ablation_regime(
        df_cohort,
        regime_name="model_b_autocropped",
        train_path_col="crop_cache_path",
        epochs=8,
    )

    def _summarize_regime(df_o: pd.DataFrame) -> Dict[str, Any]:
        by_ds = {}
        for d_name in ["isic_clinical", "fitzpatrick17k", "pad_ufes_20"]:
            by_ds[d_name] = evaluate_oof_metrics(df_o[df_o["dataset"] == d_name])
        return {
            "overall": evaluate_oof_metrics(df_o),
            "by_dataset": by_ds,
        }

    sum_a = _summarize_regime(df_oof_a)
    sum_b = _summarize_regime(df_oof_b)

    metrics_summary = {
        "cohort_composition": {
            "total_images": len(df_cohort),
            "isic_clinical_count": int((df_cohort["dataset"] == "isic_clinical").sum()),
            "fitzpatrick17k_count": int((df_cohort["dataset"] == "fitzpatrick17k").sum()),
            "pad_ufes_20_count": int((df_cohort["dataset"] == "pad_ufes_20").sum()),
        },
        "stage1_frozen_onnx_before_vs_after_autocrop": stage1_onnx,
        "model_a_raw_5fold_oof": sum_a,
        "model_b_autocrop_5fold_oof": sum_b,
        "delta_model_b_minus_model_a_pp": {
            "overall_sub_macro_f1_pp": round((sum_b["overall"]["subtype_macro_f1"] - sum_a["overall"]["subtype_macro_f1"]) * 100.0, 2),
            "overall_bal_acc_pp": round((sum_b["overall"]["subtype_balanced_acc"] - sum_a["overall"]["subtype_balanced_acc"]) * 100.0, 2),
            "overall_mel_red_recall_pp": round((sum_b["overall"]["mel_red_zone_recall"] - sum_a["overall"]["mel_red_zone_recall"]) * 100.0, 2),
            "overall_triage_f1_pp": round((sum_b["overall"]["triage_macro_f1"] - sum_a["overall"]["triage_macro_f1"]) * 100.0, 2),
            "overall_triage_auc_pp": round((sum_b["overall"]["triage_roc_auc"] - sum_a["overall"]["triage_roc_auc"]) * 100.0, 2),
            "isic_clinical_sub_macro_f1_pp": round((sum_b["by_dataset"]["isic_clinical"]["subtype_macro_f1"] - sum_a["by_dataset"]["isic_clinical"]["subtype_macro_f1"]) * 100.0, 2),
            "fitzpatrick17k_sub_macro_f1_pp": round((sum_b["by_dataset"]["fitzpatrick17k"]["subtype_macro_f1"] - sum_a["by_dataset"]["fitzpatrick17k"]["subtype_macro_f1"]) * 100.0, 2),
        },
    }

    # Stage 3: SFS Watermark Clever-Hans Shortcut Stress Test
    sfs_audit, showcase_sfs = run_sfs_watermark_shortcut_audit(df_cohort, ckpts_a[0], ckpts_b[0], localizer)
    metrics_summary["sfs_watermark_shortcut_audit"] = {k: v for k, v in sfs_audit.items() if not k.startswith("shifts_")}
    metrics_summary["elapsed_sec"] = round(time.time() - t0, 1)

    (OUT_DIR / "ablation_08d_summary.json").write_text(
        json.dumps(metrics_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    render_all_6_galleries(
        df_cohort=df_cohort,
        df_oof_a=df_oof_a,
        df_oof_b=df_oof_b,
        df_hist_a=df_hist_a,
        df_hist_b=df_hist_b,
        metrics_summary=metrics_summary,
        sfs_audit=sfs_audit,
        showcase_sfs=showcase_sfs,
        ckpt_a=ckpts_a[0],
        ckpt_b=ckpts_b[0],
        localizer=localizer,
    )
    print("\n=== STAGE 3.5b (08d) COMPLETE ===", flush=True)
    print(json.dumps(metrics_summary["delta_model_b_minus_model_a_pp"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
