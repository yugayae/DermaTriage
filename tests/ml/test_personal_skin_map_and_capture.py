"""Unit tests for Stage 3.5d: Multi-ROI Personal Skin Map, Ink/Crease Filtering, and Adaptive Capture Advisor."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer, compute_personal_outlier_scores
from ml.inference.capture_advisor import AdaptiveCaptureAdvisor


def test_personal_outlier_scores_flags_ugly_duckling():
    """Verify leave-one-out 1920D cosine outlier scoring flags the single distinct lesion among 4."""
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=(1, 64)).astype(np.float32)
    # 3 very similar benign nevi + 1 visually distinct outlier
    embs = np.vstack([
        base + 0.05 * rng.normal(size=(1, 64)),
        base + 0.05 * rng.normal(size=(1, 64)),
        base + 0.05 * rng.normal(size=(1, 64)),
        -base + 0.05 * rng.normal(size=(1, 64)),
    ]).astype(np.float32)
    pop_probs = np.array([0.08, 0.10, 0.09, 0.65], dtype=np.float32)

    res = compute_personal_outlier_scores(embs, population_malignant_probs=pop_probs)
    assert len(res) == 4
    assert res[3]["is_ugly_duckling"] is True
    assert not any(r["is_ugly_duckling"] for r in res[:3])
    assert res[3]["personal_outlier_score"] > res[0]["personal_outlier_score"]
    assert res[3]["combined_priority_score"] >= 0.65


def test_multi_lesion_localizer_detects_lesions_and_suppresses_blue_ink():
    """Verify Multi-ROI Top-K detects multiple brown lesions while ignoring a cool blue pen dot."""
    # Warm skin canvas
    canvas = np.full((640, 640, 3), (212, 168, 142), dtype=np.uint8)
    # Two warm-brown biological lesions
    cv2.circle(canvas, (180, 180), 28, (110, 62, 48), -1)
    cv2.circle(canvas, (450, 420), 30, (125, 68, 52), -1)
    # Cool blue pen ink dot (should be suppressed by CIE L*a*b* cool-ink gate)
    cv2.circle(canvas, (460, 170), 16, (25, 45, 190), -1)
    canvas = cv2.GaussianBlur(canvas, (5, 5), 0)

    loc = TwoStagePatchLocalizer(scan_resolution=224, patch_size=14, padding_ratio=0.25)
    crops, _, cands, _ = loc.localize_multi_lesion_rois(Image.fromarray(canvas), max_rois=4, min_crop_side_orig=120)

    assert len(crops) == len(cands)
    assert len(cands) >= 2
    # Blue ink dot at (460, 170) should NOT be the top-1 tight bbox
    bx0, by0, bx1, by1 = cands[0]["bbox_xyxy_orig"]
    assert not (bx0 <= 460 <= bx1 and by0 <= 170 <= by1)


def test_single_large_heterogeneous_lesion_not_oversegmented():
    """Verify a single large macro lesion with internal crust/sub-peaks is NOT split into 4 ROIs."""
    canvas = np.full((640, 640, 3), (210, 165, 140), dtype=np.uint8)
    # One large erythematous lesion centered at (320, 320) with two dark sub-crusts inside it
    cv2.circle(canvas, (320, 320), 95, (185, 105, 95), -1)
    cv2.circle(canvas, (295, 305), 18, (115, 55, 45), -1)
    cv2.circle(canvas, (345, 335), 16, (105, 50, 42), -1)
    canvas = cv2.GaussianBlur(canvas, (7, 7), 0)

    loc = TwoStagePatchLocalizer(scan_resolution=224, patch_size=14, padding_ratio=0.25)
    _, _, cands, _ = loc.localize_multi_lesion_rois(Image.fromarray(canvas), max_rois=4, min_crop_side_orig=140)
    assert len(cands) == 1


def test_adaptive_capture_advisor_detects_blur_dark_and_distance():
    """Verify AdaptiveCaptureAdvisor flags severe blur, underexposure, and distant framing."""
    rng = np.random.default_rng(42)
    # Textured sharp well-lit image
    sharp = np.clip(140 + rng.normal(0, 28, size=(320, 320, 3)), 0, 255).astype(np.uint8)
    res_good = AdaptiveCaptureAdvisor.evaluate(Image.fromarray(sharp))
    assert res_good["capture_quality"] == "good"
    assert res_good["issues"] == []

    # Severe blur
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6.0)
    res_blur = AdaptiveCaptureAdvisor.evaluate(Image.fromarray(blurred))
    assert "blur" in res_blur["issues"]
    assert res_blur["capture_quality"] == "retake_recommended"
    assert len(res_blur["tips_ru"]) >= 1

    # Severe underexposure
    dark = np.full((320, 320, 3), 25, dtype=np.uint8)
    res_dark = AdaptiveCaptureAdvisor.evaluate(Image.fromarray(dark))
    assert "underexposed" in res_dark["issues"]
    assert res_dark["capture_quality"] == "retake_recommended"

    # Distant auto-cropped framing tip
    res_far = AdaptiveCaptureAdvisor.evaluate(
        Image.fromarray(sharp),
        localization={"regime": "distant_auto_cropped", "resolution_gain_factor": 3.6},
    )
    assert "too_far" in res_far["issues"]
    assert res_far["capture_quality"] == "acceptable_with_tips"
