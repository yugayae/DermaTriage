"""Unit tests for Two-Stage Patch-Anomaly Localizer, Greedy Coreset, ITA°, and Conformal OOD Detector."""

import numpy as np
from PIL import Image, ImageDraw

from ml.anomaly.patch_localizer import (
    OpenSetSemanticAnomalyDetector,
    PatchCoreCoresetMemoryBank,
    TwoStagePatchLocalizer,
    compute_pixel_auroc,
    compute_skin_ita_angle,
    select_greedy_coreset,
)


def make_synthetic_distant_limb_photo(width: int = 800, height: int = 600, lesion_xy: tuple[int, int] = (520, 260)) -> tuple[Image.Image, np.ndarray]:
    """Create a synthetic wide-shot photo of a skin limb with a small off-center pigmented lesion and GT mask."""
    rng = np.random.default_rng(42)
    # Warm human skin background (RGB ~ 215, 175, 155) with subtle texture
    skin = np.zeros((height, width, 3), dtype=np.uint8)
    skin[..., 0] = np.clip(215 + rng.normal(0, 4, (height, width)), 180, 245).astype(np.uint8)
    skin[..., 1] = np.clip(175 + rng.normal(0, 4, (height, width)), 140, 210).astype(np.uint8)
    skin[..., 2] = np.clip(155 + rng.normal(0, 4, (height, width)), 120, 195).astype(np.uint8)

    pil_img = Image.fromarray(skin)
    draw = ImageDraw.Draw(pil_img)
    lx, ly = lesion_xy
    r = 24  # small lesion (~48x48 px on 800x600 frame -> ~0.4% area)
    draw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=(62, 34, 25))
    draw.ellipse((lx - r // 2, ly - r // 2, lx + r // 2, ly + r // 2), fill=(38, 20, 15))

    gt_mask = np.zeros((height, width), dtype=bool)
    yy, xx = np.mgrid[0:height, 0:width]
    gt_mask[((xx - lx) ** 2 + (yy - ly) ** 2) <= r ** 2] = True
    return pil_img, gt_mask


def test_greedy_coreset_subsampling_deterministic():
    """Verify k-Center Greedy Coreset selects exact percentage of maximally diverse unit vectors."""
    rng = np.random.default_rng(42)
    feats = rng.normal(size=(300, 32)).astype(np.float32)
    coreset_10, idx_10 = select_greedy_coreset(feats, coreset_ratio=0.10, seed=42)
    assert coreset_10.shape == (30, 32)
    assert len(np.unique(idx_10)) == 30
    norms = np.linalg.norm(coreset_10, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_patchcore_memory_bank_and_two_stage_autocrop_on_distant_photo():
    """Verify TwoStagePatchLocalizer locates off-center small lesion on a wide shot and crops high-res ROI."""
    pil_img, gt_mask = make_synthetic_distant_limb_photo(width=800, height=600, lesion_xy=(520, 260))
    localizer = TwoStagePatchLocalizer(scan_resolution=336, patch_size=14, coreset_ratio=0.10, padding_ratio=0.25)

    cropped_pil, amap, meta = localizer.localize_and_autocrop(pil_img)
    assert meta.regime == "distant_auto_cropped"
    assert meta.resolution_gain_factor > 1.5
    assert isinstance(meta.ita_degrees, float)
    assert len(meta.ita_group) > 0

    # Verify the padded auto-crop box contains the true lesion center (520, 260)
    px0, py0, px1, py1 = meta.padded_crop_xyxy_orig
    assert px0 <= 520 <= px1
    assert py0 <= 260 <= py1
    assert cropped_pil.size[0] == cropped_pil.size[1]

    # Verify high Pixel AUROC on the spatial anomaly heatmap
    gt_resized = np.array(Image.fromarray(gt_mask.astype(np.uint8) * 255).resize(amap.shape[::-1])) > 127
    p_auroc = compute_pixel_auroc(amap, gt_resized)
    assert p_auroc > 0.90


def test_two_stage_localizer_preserves_macro_closeup_untouched():
    """Verify TwoStagePatchLocalizer leaves already-centered macro lesions untouched."""
    rng = np.random.default_rng(123)
    w, h = 600, 600
    skin = np.zeros((h, w, 3), dtype=np.uint8)
    skin[..., 0] = np.clip(215 + rng.normal(0, 4, (h, w)), 180, 245).astype(np.uint8)
    skin[..., 1] = np.clip(175 + rng.normal(0, 4, (h, w)), 140, 210).astype(np.uint8)
    skin[..., 2] = np.clip(155 + rng.normal(0, 4, (h, w)), 120, 195).astype(np.uint8)
    pil_img = Image.fromarray(skin)
    draw = ImageDraw.Draw(pil_img)
    r = 155  # large macro lesion (~21% area, ~52% diameter)
    draw.ellipse((300 - r, 300 - r, 300 + r, 300 + r), fill=(85, 48, 36))
    draw.ellipse((300 - r // 2, 300 - r // 2, 300 + r // 2, 300 + r // 2), fill=(52, 28, 22))

    localizer = TwoStagePatchLocalizer(scan_resolution=336, patch_size=14, coreset_ratio=0.10, padding_ratio=0.25)
    cropped_pil, _, meta = localizer.localize_and_autocrop(pil_img)
    assert meta.regime == "macro_already_centered"
    assert cropped_pil.size == pil_img.size
    assert meta.lesion_area_ratio > 0.10


def test_open_set_semantic_anomaly_detector_and_conformal_sets():
    """Verify OpenSetSemanticAnomalyDetector separates OOD embeddings and builds 95% conformal sets."""
    rng = np.random.default_rng(42)
    # 6 known clusters in 64D
    n_id = 240
    y_id = np.repeat(np.arange(6), n_id // 6)
    centers = rng.normal(0, 2.0, size=(6, 64)).astype(np.float32)
    embs_id = centers[y_id] + rng.normal(0, 0.25, size=(n_id, 64)).astype(np.float32)

    logits_id = embs_id @ centers.T
    exp_l = np.exp(logits_id - logits_id.max(axis=1, keepdims=True))
    probs_id = exp_l / exp_l.sum(axis=1, keepdims=True)

    detector = OpenSetSemanticAnomalyDetector(coreset_ratio=0.20, alpha=0.05, seed=42)
    detector.fit(embs_id, probs_id, y_id)

    # Out-of-distribution embeddings far from the 6 centers
    embs_ood = rng.normal(4.0, 1.5, size=(60, 64)).astype(np.float32)
    probs_ood = np.full((60, 6), 1.0 / 6.0, dtype=np.float64)

    scores_id = detector.score_embeddings(embs_id, probs_id)
    scores_ood = detector.score_embeddings(embs_ood, probs_ood)
    assert float(np.mean(scores_ood)) > float(np.mean(scores_id))

    conf_res = detector.predict_conformal_sets(probs_id)
    empirical_cov = float(np.mean(conf_res["include_mask"][np.arange(n_id), y_id]))
    assert empirical_cov >= 0.94
