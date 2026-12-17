"""Adaptive Capture Advisor: actionable post-capture quality diagnostics and retake tips.

Evaluates smartphone photo focus (Laplacian variance), exposure (under/overexposure, glare),
resolution, and lesion distance/framing, producing localized (RU/EN/KO) concrete instructions
without blocking urgent Glasgow >= 3 escalations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

TIPS_BY_ISSUE: Dict[str, Dict[str, str]] = {
    "blur": {
        "ru": "Фото размыто — зафиксируйте руку, коснитесь экрана для фокусировки на образовании и переснимите.",
        "en": "Photo is blurry — steady your hand, tap the screen to focus on the lesion, and retake.",
        "ko": "사진이 흐립니다 — 손을 고정하고 화면의 병변을 터치해 초점을 맞춘 뒤 다시 촬영하세요.",
    },
    "soft_focus": {
        "ru": "Резкость чуть снижена — при повторной съёмке держите телефон неподвижно для лучшей детализации.",
        "en": "Focus is slightly soft — hold the phone steady on retake for sharper lesion detail.",
        "ko": "초점이 다소 약합니다 — 재촬영 시 스마트폰을 안정적으로 고정해 주세요.",
    },
    "underexposed": {
        "ru": "Недостаточно света — перейдите к окну или включите ровный рассеянный свет (без резких теней).",
        "en": "Too dark — move near a window or use even diffuse lighting without harsh shadows.",
        "ko": "조명이 너무 어둡습니다 — 창가나 그림자가 적은 밝은 곳에서 촬영하세요.",
    },
    "overexposed": {
        "ru": "Слишком яркий свет или блик вспышки — выключите вспышку и снимайте при мягком дневном свете.",
        "en": "Overexposed or flash glare — turn off the flash and use soft natural light.",
        "ko": "빛이 너무 강하거나 플래시 반사가 있습니다 — 플래시를 끄고 부드러운 자연광에서 촬영하세요.",
    },
    "too_far": {
        "ru": "Образование снято издалека — авто-кроп приблизил его, но для лучшей точности снимите ближе (15–20 см).",
        "en": "Lesion was captured from far away — auto-crop zoomed in, but retaking at 15–20 cm improves clarity.",
        "ko": "병변이 멀리서 촬영되었습니다 — 자동 확대가 적용되었지만 15~20cm 거리에서 다시 찍으면 더 정확합니다.",
    },
    "low_resolution": {
        "ru": "Низкое разрешение файла — отправляйте исходное фото без сильного сжатия.",
        "en": "Low image resolution — send the original photo without heavy compression.",
        "ko": "해상도가 낮습니다 — 압축되지 않은 원본 사진을 보내 주세요.",
    },
}


class AdaptiveCaptureAdvisor:
    """Evaluates smartphone photo capture quality and generates localized corrective tips."""

    @staticmethod
    def evaluate(
        pil_img: Image.Image,
        localization: Optional[Dict[str, Any]] = None,
        blur_retake_thresh: float = 25.0,
        blur_soft_thresh: float = 65.0,
        dark_thresh: float = 55.0,
        bright_thresh: float = 232.0,
        glare_ratio_thresh: float = 0.18,
    ) -> Dict[str, Any]:
        """Evaluate blur, exposure, glare, and lesion framing, returning localized capture tips."""
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        min_dim = min(h, w)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Normalize blur measurement at a canonical 320px scale so high-res noise doesn't skew Laplacian
        if min_dim > 320:
            scale = 320.0 / float(min_dim)
            gray_eval = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            gray_eval = gray

        blur_var = float(cv2.Laplacian(gray_eval, cv2.CV_64F).var())
        mean_brightness = float(np.mean(gray_eval))
        glare_ratio = float(np.mean(gray_eval >= 245))

        issues: List[str] = []
        retake_flags = 0

        if blur_var < blur_retake_thresh:
            issues.append("blur")
            retake_flags += 1
        elif blur_var < blur_soft_thresh:
            issues.append("soft_focus")

        if mean_brightness < dark_thresh:
            issues.append("underexposed")
            if mean_brightness < 38.0:
                retake_flags += 1

        if mean_brightness > bright_thresh or glare_ratio > glare_ratio_thresh:
            issues.append("overexposed")
            if glare_ratio > 0.30:
                retake_flags += 1

        if min_dim < 224:
            issues.append("low_resolution")

        loc = localization or {}
        if loc.get("regime") == "distant_auto_cropped" and float(loc.get("resolution_gain_factor", 1.0)) >= 3.0:
            issues.append("too_far")

        if retake_flags > 0:
            quality_level = "retake_recommended"
        elif issues:
            quality_level = "acceptable_with_tips"
        else:
            quality_level = "good"

        return {
            "capture_quality": quality_level,
            "issues": issues,
            "metrics": {
                "blur_laplacian_320": round(blur_var, 2),
                "mean_brightness": round(mean_brightness, 1),
                "glare_ratio_pct": round(glare_ratio * 100.0, 2),
                "min_dimension_px": int(min_dim),
            },
            "tips_ru": [TIPS_BY_ISSUE[k]["ru"] for k in issues if k in TIPS_BY_ISSUE],
            "tips_en": [TIPS_BY_ISSUE[k]["en"] for k in issues if k in TIPS_BY_ISSUE],
            "tips_ko": [TIPS_BY_ISSUE[k]["ko"] for k in issues if k in TIPS_BY_ISSUE],
        }
