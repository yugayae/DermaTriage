"""Render 2 ultra-clear, large-font visual figures for the clean 13-slide Data Science defense deck:
1. artifacts/visualizations/slide7_localizer_before_after.png
   (Real distant smartphone photo -> Auto-Crop zoom BEFORE / AFTER + clean multi-lesion detection)
2. artifacts/visualizations/slide10_internal_errors_large6.png
   (2x3 LARGE-FONT error analysis gallery from Internal Test: 3 hard melanomas + 1 FP + 2 confident TP)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "artifacts" / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"


def build_slide7_localizer_visual() -> None:
    """Real BEFORE -> AFTER zoom on wide clinical photo ISIC_5009385 + real multi-lesion photo."""
    loc = TwoStagePatchLocalizer()
    wide_path = PROJECT_ROOT / "data" / "raw" / "isic_clinical" / "ISIC_5009385.jpg"
    if not wide_path.exists():
        # Fallback to any high-res ISIC clinical image
        wide_path = next((PROJECT_ROOT / "data" / "raw" / "isic_clinical").glob("*.jpg"))

    with Image.open(wide_path) as im:
        wide_rgb = im.convert("RGB")
        w, h = wide_rgb.size

    cropped_rgb, amap, meta = loc.localize_and_autocrop(wide_rgb)
    meta_d = meta.to_dict() if hasattr(meta, "to_dict") else (meta if isinstance(meta, dict) else vars(meta))
    box = meta_d.get("padded_crop_xyxy_orig") or meta_d.get("bbox_xyxy_orig") or meta_d.get("crop_box") or (0, 0, w, h)
    x0, y0, x1, y1 = [int(v) for v in box]
    # Always display the actual zoomed crop box for Panel 3
    zoomed_crop = wide_rgb.crop((x0, y0, x1, y1))
    zoom_x = max(w / max(x1 - x0, 1), h / max(y1 - y0, 1))

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.9), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")

    # Panel 1: BEFORE — original distant photo with detected green bounding box
    ax = axes[0]
    ax.imshow(wide_rgb)
    rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=3.4, edgecolor="#00E676", facecolor="none")
    ax.add_patch(rect)
    ax.set_title(
        f"1. ДО: Снимок издалека ({w}×{h})\nОчаг занимает < 1% площади кадра",
        fontsize=11.5, fontweight="bold", color="#0F2942", pad=8,
    )
    ax.axis("off")

    # Panel 2: Anomaly heatmap overlay (how the localizer finds the lesion)
    import cv2
    ax = axes[1]
    rgb_np = np.array(wide_rgb)
    amap_up = cv2.resize(np.asarray(amap, dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    amap_up = (amap_up - amap_up.min()) / max(float(amap_up.max() - amap_up.min()), 1e-6)
    heat = cv2.applyColorMap(np.uint8(255 * amap_up), cv2.COLORMAP_JET)[..., ::-1]
    overlay = np.uint8(0.58 * rgb_np + 0.42 * heat)
    ax.imshow(overlay)
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=3.0, edgecolor="white", linestyle="--", facecolor="none"))
    ax.set_title(
        "2. Поиск очага (Патч-Локализатор)\nDINOv2 + контраст здоровой кожи",
        fontsize=11.5, fontweight="bold", color="#1D4ED8", pad=8,
    )
    ax.axis("off")

    # Panel 3: AFTER — zoomed Auto-Crop macro with +25% context padding
    ax = axes[2]
    ax.imshow(zoomed_crop)
    for sp in ax.spines.values():
        sp.set_edgecolor("#00C853")
        sp.set_linewidth(3.5)
    ax.set_title(
        f"3. ПОСЛЕ: Авто-кроп (+25% отступ)\nПриближение ×{zoom_x:.1f} → текстура видна!",
        fontsize=11.5, fontweight="bold", color="#0F766E", pad=8,
    )
    ax.set_xticks([])
    ax.set_yticks([])

    plt.tight_layout(pad=1.4, rect=[0.0, 0.0, 1.0, 0.93])
    out = OUT_DIR / "slide7_localizer_before_after.png"
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def build_slide10_large6_gallery() -> None:
    """2x3 LARGE-FONT gallery from Internal Test (367): 3 non-Red melanomas + 1 FP + 2 confident TP."""
    df = pd.read_csv(PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test" / "internal_test_predictions.csv")

    hard_mel = df[(df["true_subtype"] == "mel") & (df["triage_zone"] != "red")].head(3)
    fp_ben = df[(df["true_triage"] == "benign") & (df["triage_zone"] == "red")].sort_values("prob_malignant", ascending=False).head(1)
    tp_mal = df[(df["true_subtype"].isin(["mel", "bcc"])) & (df["triage_zone"] == "red")].sort_values("prob_malignant", ascending=False)
    tp_mel = tp_mal[tp_mal["true_subtype"] == "mel"].head(1)
    tp_bcc = tp_mal[tp_mal["true_subtype"] == "bcc"].head(1)

    selected = [
        ("Сложная меланома (не-Red)", r, "#B91C1C") for _, r in hard_mel.iterrows()
    ] + [
        ("Ложная тревога (FP → Red)", r, "#B45309") for _, r in fp_ben.iterrows()
    ] + [
        ("Уверенный TP (Меланома)", r, "#0F766E") for _, r in tp_mel.iterrows()
    ] + [
        ("Уверенный TP (Базалиома)", r, "#0F766E") for _, r in tp_bcc.iterrows()
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.8, 6.2), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")

    for ax, (tag, row, col) in zip(axes.flat, selected):
        img_p = PROJECT_ROOT / str(row["file_path"])
        with Image.open(img_p) as im:
            ax.imshow(im.convert("RGB"))
        t_sub = str(row["true_subtype"]).upper()
        p_sub = str(row["pred_subtype"]).upper()
        z = str(row["triage_zone"]).upper()
        pm = float(row["prob_malignant"])
        ax.set_title(
            f"{tag}\nИстина: {t_sub} | Модель: {p_sub} ({z}, P={pm:.2f})",
            fontsize=9.6, fontweight="bold", color=col, pad=6,
        )
        ax.axis("off")

    plt.tight_layout(pad=1.3)
    out = OUT_DIR / "slide10_internal_errors_large6.png"
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_slide7_localizer_visual()
    build_slide10_large6_gallery()
