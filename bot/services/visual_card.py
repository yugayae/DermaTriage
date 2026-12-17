"""In-memory PNG visual summary card for Telegram bot replies.

Renders:
1. Two-Stage Patch-Anomaly Localization preview (Original with ROI box -> Zoomed Macro Crop
   when distant_auto_cropped, or macro framing badge when already close-up).
2. Horizontal bar chart of calibrated 6-class model visual-similarity scores
   (strictly non-diagnostic wording).
"""

from __future__ import annotations

import io
import logging
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

logger = logging.getLogger("dermatriage.bot.visual_card")

CLASS_LABELS: Dict[str, Dict[str, str]] = {
    "ru": {
        "mel": "Меланома (MEL)",
        "bcc": "Базалиома (BCC)",
        "scc": "Плоскокл. рак (SCC)",
        "ack": "Акт. кератоз (ACK)",
        "sek": "Себ. кератоз (SEK)",
        "nev": "Невус / родинка (NEV)",
    },
    "en": {
        "mel": "Melanoma (MEL)",
        "bcc": "Basal Cell Carc. (BCC)",
        "scc": "Squamous Cell Carc. (SCC)",
        "ack": "Actinic Keratosis (ACK)",
        "sek": "Seborrheic Ker. (SEK)",
        "nev": "Benign Nevus (NEV)",
    },
    "ko": {
        "mel": "흑색종 (MEL)",
        "bcc": "기저세포암 (BCC)",
        "scc": "편평세포암 (SCC)",
        "ack": "광선각화증 (ACK)",
        "sek": "지루각화증 (SEK)",
        "nev": "모반 / 점 (NEV)",
    },
}

CLASS_COLORS: Dict[str, str] = {
    "mel": "#DC2626",  # Malignant (Red)
    "bcc": "#E11D48",  # Malignant (Red)
    "scc": "#EA580C",  # Malignant (Deep Orange-Red)
    "ack": "#D97706",  # Precancer (Amber)
    "sek": "#0D9488",  # Benign (Teal)
    "nev": "#0F766E",  # Benign (Green-Teal)
}

CARD_TEXTS: Dict[str, Dict[str, str]] = {
    "ru": {
        "orig_roi": "1. Локализация очага (оригинал)",
        "zoom_crop": "2. Увеличение очага ({zoom:.1f}× → в модель)",
        "macro_ok": "Макроснимок (доп. приближение не требовалось)",
        "bar_title": "Модельная оценка визуального сходства (6 классов)",
        "bar_xlabel": "Оценка модели (%)",
        "footnote": "DermaTriage • Экспериментальная модельная оценка (не является медицинским диагнозом)",
    },
    "en": {
        "orig_roi": "1. Lesion Localization (Original)",
        "zoom_crop": "2. Auto-Zoom Macro Crop ({zoom:.1f}× → Model)",
        "macro_ok": "Close-up Macro Shot (No Auto-Zoom Needed)",
        "bar_title": "Model Visual-Similarity Scores (6 Classes)",
        "bar_xlabel": "Model Score (%)",
        "footnote": "DermaTriage • Experimental Model Score (Not a Medical Diagnosis)",
    },
    "ko": {
        "orig_roi": "1. 병변 위치 탐지 (원본)",
        "zoom_crop": "2. 병변 자동 확대 ({zoom:.1f}× → 모델 입력)",
        "macro_ok": "근접 매크로 사진 (추가 확대 불필요)",
        "bar_title": "모델 시각적 유사도 점수 (6개 클래스)",
        "bar_xlabel": "모델 점수 (%)",
        "footnote": "DermaTriage • 연구용 모델 평가 (의학적 진단 아님)",
    },
}


def render_analysis_visual_card(
    image_bytes: bytes,
    prediction_resp: Dict[str, Any],
    lang: str = "ru",
) -> Optional[bytes]:
    """Render in-memory PNG visual card combining Auto-ROI localization and 6-class bar chart."""
    try:
        lang_key = lang if lang in CARD_TEXTS else "en"
        txt = CARD_TEXTS[lang_key]
        labels_map = CLASS_LABELS[lang_key]

        probs: Dict[str, float] = prediction_resp.get("class_probabilities") or {}
        if not probs:
            return None

        loc: Dict[str, Any] = prediction_resp.get("localization") or {}
        multi: Dict[str, Any] = prediction_resp.get("multi_lesion_analysis") or {}
        multi_lesions = multi.get("lesions") or []
        regime = str(loc.get("regime", ""))
        is_cropped = (
            (regime == "distant_auto_cropped" and bool(loc.get("padded_crop_xyxy_orig")))
            or len(multi_lesions) >= 2
        )

        pil_orig = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_w, orig_h = pil_orig.size

        # Configure font for Cyrillic/Latin/Korean
        if lang_key == "ko":
            plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "DejaVu Sans", "Arial"]
        else:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

        if is_cropped:
            fig = plt.figure(figsize=(8.4, 6.8), dpi=150, facecolor="white")
            gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.14)
            ax_orig = fig.add_subplot(gs[0, 0])
            ax_crop = fig.add_subplot(gs[0, 1])
            ax_bar = fig.add_subplot(gs[1, :])

            # Draw ROI boxes on copy of original (multi-lesion numbered map if >=2 detected)
            boxed = pil_orig.copy()
            draw = ImageDraw.Draw(boxed)
            lw = max(2, int(round(min(orig_w, orig_h) * 0.008)))
            primary_box = loc.get("padded_crop_xyxy_orig") or (
                multi_lesions[0]["padded_crop_xyxy_orig"] if multi_lesions else [0, 0, orig_w, orig_h]
            )
            px0, py0, px1, py1 = [int(v) for v in primary_box]
            if len(multi_lesions) >= 2:
                for entry in multi_lesions:
                    ex0, ey0, ex1, ey1 = [int(v) for v in entry["padded_crop_xyxy_orig"]]
                    is_ud = bool(entry.get("is_ugly_duckling"))
                    col = (220, 38, 38) if is_ud else (16, 185, 129)
                    draw.rectangle((ex0, ey0, ex1, ey1), outline=col, width=lw + (1 if is_ud else 0))
            else:
                draw.rectangle((px0, py0, px1, py1), outline=(16, 185, 129), width=lw)
                if loc.get("bbox_xyxy_orig"):
                    bx0, by0, bx1, by1 = [int(v) for v in loc["bbox_xyxy_orig"]]
                    draw.rectangle((bx0, by0, bx1, by1), outline=(239, 68, 68), width=max(2, lw - 1))

            ax_orig.imshow(boxed)
            if len(multi_lesions) >= 2:
                for entry in multi_lesions:
                    ex0, ey0, _, _ = [int(v) for v in entry["padded_crop_xyxy_orig"]]
                    rid = entry["roi_id"]
                    is_ud = bool(entry.get("is_ugly_duckling"))
                    tag = f"#{rid}★" if is_ud else f"#{rid}"
                    ax_orig.text(
                        ex0 + 4,
                        max(14, ey0 + 14),
                        tag,
                        color="white",
                        fontsize=8.5,
                        fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="#DC2626" if is_ud else "#0F766E", ec="none", alpha=0.9),
                    )
            ax_orig.set_title(txt["orig_roi"], fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
            ax_orig.axis("off")

            px0_c = max(0, min(px0, orig_w - 1))
            py0_c = max(0, min(py0, orig_h - 1))
            px1_c = max(px0_c + 1, min(px1, orig_w))
            py1_c = max(py0_c + 1, min(py1, orig_h))
            cropped = pil_orig.crop((px0_c, py0_c, px1_c, py1_c))
            zoom = float(loc.get("resolution_gain_factor", 1.0))
            if zoom <= 1.0 and multi_lesions:
                zoom = float(multi_lesions[0].get("resolution_gain_factor", 1.0))

            ax_crop.imshow(cropped)
            ax_crop.set_title(
                txt["zoom_crop"].format(zoom=zoom),
                fontsize=9.8,
                fontweight="bold",
                color="#0F766E",
                pad=6,
            )
            ax_crop.axis("off")
        else:
            fig = plt.figure(figsize=(8.4, 4.4), dpi=150, facecolor="white")
            gs = fig.add_gridspec(1, 2, width_ratios=[0.78, 1.45], wspace=0.22)
            ax_orig = fig.add_subplot(gs[0, 0])
            ax_bar = fig.add_subplot(gs[0, 1])

            ax_orig.imshow(pil_orig)
            ax_orig.set_title(txt["macro_ok"], fontsize=8.8, fontweight="bold", color="#334155", pad=6)
            ax_orig.axis("off")

        # Horizontal bar chart of 6-class model probabilities (sorted ascending so top class is at top)
        items = sorted(probs.items(), key=lambda kv: float(kv[1]))
        y_pos = np.arange(len(items))
        bar_labels = [labels_map.get(k, k.upper()) for k, _ in items]
        bar_vals = [float(v) * 100.0 for _, v in items]
        bar_cols = [CLASS_COLORS.get(k, "#64748B") for k, _ in items]

        bars = ax_bar.barh(y_pos, bar_vals, color=bar_cols, height=0.62, alpha=0.92)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(bar_labels, fontsize=8.8, color="#1E293B")
        ax_bar.set_xlim(0, max(105.0, max(bar_vals, default=50.0) * 1.18))
        ax_bar.set_xlabel(txt["bar_xlabel"], fontsize=8.5, color="#475569")
        ax_bar.set_title(txt["bar_title"], fontsize=10.0, fontweight="bold", color="#0F172A", pad=8)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)

        for rect, val in zip(bars, bar_vals):
            ax_bar.text(
                val + 1.5,
                rect.get_y() + rect.get_height() / 2.0,
                f"{val:.1f}%",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold" if val == max(bar_vals) else "normal",
                color="#0F172A",
            )

        fig.text(
            0.5,
            0.012,
            txt["footnote"],
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#64748B",
            style="italic",
        )
        fig.subplots_adjust(bottom=0.13, top=0.90, left=0.04 if not is_cropped else 0.24, right=0.96)
        if not is_cropped:
            fig.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.88, wspace=0.48)

        buf = io.BytesIO()
        fig.savefig(buf, format="PNG", bbox_inches="tight", pad_inches=0.18)
        plt.close(fig)
        return buf.getvalue()
    except Exception as exc:
        logger.warning(f"Failed to render Telegram visual card: {exc}")
        return None
