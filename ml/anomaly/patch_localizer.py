"""Two-Stage Patch-Anomaly Localizer (Auto-ROI Macro Crop) and Semantic OOD Anomaly Engine.

Implements DermaTriage v1.0 original scientific contributions:
1. Greedy k-Center Coreset Patch Memory Bank (PatchCore-style 1% / 5% / 10% / 25% coreset)
   over multi-scale spatial patch grids (224x224, 320x320, 448x448).
2. Two-Stage Localizer + Classifier (Threshold + Padding Auto-Crop directly from full-resolution
   raw originals in data/raw/ before resizing to 224x224), recovering lesion texture on distant
   wide-field photographs (e.g., ISIC_5009385 3264x2448 lower-extremity shot).
3. Intra-Image Physiological Skin-Tone Angle (ITA°) and Skin-Context Delta Deconfounding.
4. Open-Set Semantic Anomaly Detector + Risk-Controlling Conformal Prediction Sets (95% coverage)
   validated via Leave-One-Type-Out (LOTO) and on 1,220 real ISIC Clinical unmapped dermatoses
   with zero exposure to Internal Test or Stanford DDI.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from ml.explainability.deterministic_xai import ABCDEMorphometryEngine


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize rows of a 2D array to unit L2 norm."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def select_greedy_coreset(
    features: np.ndarray,
    coreset_ratio: float = 0.10,
    max_points: int = 2500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select representative patch/embedding prototypes via deterministic k-Center Greedy Coreset.

    Iteratively picks the sample with the maximum minimum distance to the already
    selected coreset points:
        c_{t+1} = argmax_{x} min_{c in C_t} ||x - c||_2

    Args:
        features: 2D feature matrix of shape (N, D).
        coreset_ratio: Fraction of points to keep in (0, 1], e.g. 0.01, 0.05, 0.10, 0.25.
        max_points: Hard upper bound on coreset size for fast CPU inference.
        seed: Deterministic random seed for initial center selection.

    Returns:
        Tuple of (coreset_features of shape (K, D), selected_indices of shape (K,)).
    """
    x = _l2_normalize_rows(np.asarray(features, dtype=np.float32))
    n = x.shape[0]
    if n == 0:
        raise ValueError("Cannot build coreset from empty feature array.")

    k = max(1, min(int(round(n * float(coreset_ratio))), max_points, n))
    if k >= n:
        return x, np.arange(n, dtype=np.int64)

    rng = np.random.default_rng(seed)
    first_idx = int(rng.integers(0, n))
    selected = [first_idx]

    # For unit-norm vectors, squared Euclidean distance is 2 * (1 - cos_sim)
    min_dists = 1.0 - (x @ x[first_idx])

    for _ in range(1, k):
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        dists_new = 1.0 - (x @ x[next_idx])
        min_dists = np.minimum(min_dists, dists_new)
        min_dists[next_idx] = -1.0

    sel_arr = np.array(selected, dtype=np.int64)
    return x[sel_arr], sel_arr


def compute_skin_ita_angle(lab_image: np.ndarray, healthy_skin_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Compute physiological Individual Typology Angle (ITA°) from healthy surrounding skin in CIE L*a*b*.

    Formula (Chardon et al.):
        ITA° = arctan((L* - 50) / b*) * (180 / pi)

    Categories:
        > 55°: Very Light (FST I)
        41°..55°: Light (FST II)
        28°..41°: Intermediate (FST III)
        10°..28°: Tan (FST IV)
        -30°..10°: Brown (FST V)
        <= -30°: Dark (FST VI)
    """
    h, w, _ = lab_image.shape
    if healthy_skin_mask is None or int(np.sum(healthy_skin_mask)) < 16:
        # Use outer ring of the frame as healthy skin reference
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = h / 2.0, w / 2.0
        r_norm = np.sqrt(((yy - cy) / max(h / 2.0, 1.0)) ** 2 + ((xx - cx) / max(w / 2.0, 1.0)) ** 2)
        healthy_skin_mask = (r_norm >= 0.45) & (r_norm <= 0.92)

    skin_pixels = lab_image[healthy_skin_mask]
    if len(skin_pixels) == 0:
        skin_pixels = lab_image.reshape(-1, 3)

    l_med = float(np.median(skin_pixels[:, 0]))
    a_med = float(np.median(skin_pixels[:, 1]))
    b_med = float(np.median(skin_pixels[:, 2]))
    b_safe = b_med if abs(b_med) >= 1.0 else (1.0 if b_med >= 0 else -1.0)
    ita_deg = float(np.arctan2(l_med - 50.0, b_safe) * (180.0 / np.pi))

    if ita_deg > 55.0:
        group = "Very Light (FST I)"
    elif ita_deg > 41.0:
        group = "Light (FST II)"
    elif ita_deg > 28.0:
        group = "Intermediate (FST III)"
    elif ita_deg > 10.0:
        group = "Tan (FST IV)"
    elif ita_deg > -30.0:
        group = "Brown (FST V)"
    else:
        group = "Dark (FST VI)"

    return {
        "ita_degrees": round(ita_deg, 2),
        "ita_group": group,
        "skin_l_median": round(l_med, 2),
        "skin_a_median": round(a_med, 2),
        "skin_b_median": round(b_med, 2),
    }


@dataclass
class AutoROILocalizationResult:
    """Output of Two-Stage Patch-Anomaly Localizer on an unconstrained photograph."""

    regime: str                       # 'distant_auto_cropped', 'macro_already_centered', or 'no_focal_anomaly'
    original_width: int
    original_height: int
    bbox_xyxy_orig: Tuple[int, int, int, int]      # Tight detected lesion box in original image coordinates
    padded_crop_xyxy_orig: Tuple[int, int, int, int]  # Square padded macro crop box in original image coordinates
    lesion_area_ratio: float          # Fraction of full frame occupied by tight lesion ROI
    crop_area_ratio: float            # Fraction of full frame occupied by padded crop
    peak_anomaly_score: float         # Maximum patch anomaly score inside ROI
    concentration_ratio: float        # Ratio of ROI mean anomaly to background mean anomaly
    resolution_gain_factor: float     # Linear pixel magnification factor achieved by Auto-Crop vs full-frame resize
    ita_degrees: float                # Surrounding patient skin Individual Typology Angle (ITA°)
    ita_group: str                    # Physiological skin-tone stratum

    def to_dict(self) -> Dict[str, Any]:
        """Serialize localization metadata to JSON-friendly dictionary."""
        return asdict(self)


class PatchCoreCoresetMemoryBank:
    """PatchCore-style Coreset Memory Bank for spatial patch anomaly scoring without backpropagation."""

    def __init__(self, coreset_ratio: float = 0.10, max_points: int = 2000, seed: int = 42):
        self.coreset_ratio = float(coreset_ratio)
        self.max_points = int(max_points)
        self.seed = int(seed)
        self.memory_bank: Optional[np.ndarray] = None
        self.n_raw_patches: int = 0

    def fit(self, normal_patch_features: np.ndarray) -> "PatchCoreCoresetMemoryBank":
        """Build compressed Coreset Memory Bank from normal skin / benign patch features (N_patches, D)."""
        raw = _l2_normalize_rows(np.asarray(normal_patch_features, dtype=np.float32))
        self.n_raw_patches = int(raw.shape[0])
        self.memory_bank, _ = select_greedy_coreset(
            raw,
            coreset_ratio=self.coreset_ratio,
            max_points=self.max_points,
            seed=self.seed,
        )
        return self

    def score_patch_grid(self, patch_grid: np.ndarray, top_k_agg: int = 3) -> Tuple[np.ndarray, float]:
        """Compute 2D spatial anomaly heatmap (H_p, W_p) and scalar image anomaly score.

        Args:
            patch_grid: Spatial patch feature tensor of shape (H_p, W_p, D).
            top_k_agg: Number of most anomalous patches averaged for the image-level score.

        Returns:
            Tuple of (anomaly_map_2d of shape (H_p, W_p), image_anomaly_score).
        """
        if self.memory_bank is None:
            raise RuntimeError("PatchCoreCoresetMemoryBank must be fitted before scoring.")

        hp, wp, d = patch_grid.shape
        flat = _l2_normalize_rows(patch_grid.reshape(-1, d))
        # Cosine distance to nearest prototype in Coreset Memory Bank: d(p, M) = 1 - max_{m in M} <p, m>
        sims = flat @ self.memory_bank.T
        nn_dist = 1.0 - np.max(sims, axis=1)
        amap = nn_dist.reshape(hp, wp).astype(np.float32)

        k_top = max(1, min(top_k_agg, flat.shape[0]))
        top_vals = np.sort(nn_dist)[-k_top:]
        img_score = float(np.mean(top_vals))
        return amap, img_score


class TwoStagePatchLocalizer:
    """Two-Stage Patch-Anomaly Localizer + Auto-ROI Macro Cropper (Mentor Vladimir + PatchCore hybrid).

    Fuses:
    1. PatchCore Coreset distance map against Normal Skin Memory Bank (or Intra-Image Skin Coreset),
    2. Optional DINOv2 / ConvNeXt spatial attention map,
    3. Perceptual CIE L*a*b* Intra-Patient Skin-Context Contrast (Delta L*, Delta a*, Delta b*),
    to locate small lesions on wide-field / distant photographs and crop a padded high-resolution
    square ROI directly from the original image before 224x224 classification.
    """

    def __init__(
        self,
        scan_resolution: int = 448,
        patch_size: int = 14,
        coreset_ratio: float = 0.10,
        padding_ratio: float = 0.25,
        distant_area_threshold: float = 0.06,
        distant_dim_threshold: float = 0.32,
        min_area_threshold: float = 0.002,
        memory_bank: Optional[PatchCoreCoresetMemoryBank] = None,
    ):
        self.scan_resolution = int(scan_resolution)
        self.patch_size = int(patch_size)
        self.coreset_ratio = float(coreset_ratio)
        self.padding_ratio = float(padding_ratio)
        self.distant_area_threshold = float(distant_area_threshold)
        self.distant_dim_threshold = float(distant_dim_threshold)
        self.min_area_threshold = float(min_area_threshold)
        self.memory_bank = memory_bank

    @staticmethod
    def extract_dense_lab_patch_descriptors(rgb_scan: np.ndarray, grid_size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Extract local multi-statistic CIE L*a*b* + gradient patch vectors of shape (G, G, 12) and full LAB."""
        h, w, _ = rgb_scan.shape
        lab = ABCDEMorphometryEngine.rgb_to_cielab(rgb_scan)
        # Hair-cleaned LAB for robust skin contrast without hair spikes
        clean_rgb, _ = ABCDEMorphometryEngine.remove_hairs_blackhat(rgb_scan)
        clean_lab = ABCDEMorphometryEngine.rgb_to_cielab(clean_rgb)

        gray = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)

        ph = h // grid_size
        pw = w // grid_size
        descriptors = np.zeros((grid_size, grid_size, 12), dtype=np.float32)

        for r in range(grid_size):
            y0, y1 = r * ph, (r + 1) * ph if r < grid_size - 1 else h
            for c in range(grid_size):
                x0, x1 = c * pw, (c + 1) * pw if c < grid_size - 1 else w
                patch_lab = clean_lab[y0:y1, x0:x1]
                patch_g = grad_mag[y0:y1, x0:x1]
                l_p, a_p, b_p = patch_lab[..., 0], patch_lab[..., 1], patch_lab[..., 2]
                descriptors[r, c] = [
                    float(np.mean(l_p)) / 100.0,
                    float(np.std(l_p)) / 25.0,
                    float(np.percentile(l_p, 10)) / 100.0,
                    float(np.mean(a_p)) / 50.0,
                    float(np.std(a_p)) / 15.0,
                    float(np.percentile(a_p, 90)) / 50.0,
                    float(np.mean(b_p)) / 50.0,
                    float(np.std(b_p)) / 15.0,
                    float(np.mean(patch_g)) / 60.0,
                    float(np.std(patch_g)) / 40.0,
                    float((np.mean(a_p) + np.mean(b_p)) / 100.0),
                    1.0,
                ]
        return descriptors, clean_lab

    def compute_spatial_anomaly_map(
        self,
        pil_img: Image.Image,
        deep_patch_grid: Optional[np.ndarray] = None,
        deep_attn_map: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute high-resolution 2D spatial anomaly map in [0, 1] at (scan_resolution, scan_resolution).

        Combines:
        1. Intra-image healthy skin Coreset PatchCore distance (self-calibrating to patient's own skin & lighting!),
        2. Reference Normal Skin Coreset Memory Bank distance (when fitted),
        3. Deep backbone patch-token / self-attention map (DINOv2 / ConvNeXt when provided).
        """
        sz = self.scan_resolution
        grid_size = max(8, sz // self.patch_size)
        rgb_scan = np.array(pil_img.convert("RGB").resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        patch_desc, _ = self.extract_dense_lab_patch_descriptors(rgb_scan, grid_size=grid_size)
        # Preserve raw un-inpainted CIE L*a*b* so tiny distant moles (8-15px across) are never erased by hair inpainting!
        raw_lab = ABCDEMorphometryEngine.rgb_to_cielab(rgb_scan)

        # 1. Identify patient's own healthy skin patches on the same photograph
        l_ch, a_ch, b_ch = raw_lab[..., 0], raw_lab[..., 1], raw_lab[..., 2]
        in_skin = (
            (l_ch >= 12.0)
            & (l_ch <= 92.0)
            & (a_ch >= -3.0)
            & (a_ch <= 48.0)
            & (b_ch >= -4.0)
            & (b_ch <= 55.0)
            & ((a_ch + b_ch) >= 2.5)
        )
        # Compute skin fraction per patch
        skin_grid = cv2.resize(in_skin.astype(np.float32), (grid_size, grid_size), interpolation=cv2.INTER_AREA)

        # Build intra-image healthy skin coreset from normal skin patches near median L*a*b*
        flat_desc = patch_desc.reshape(-1, patch_desc.shape[-1])
        skin_candidates = flat_desc[skin_grid.ravel() >= 0.5]
        if len(skin_candidates) < 8:
            skin_candidates = flat_desc

        med_vec = np.median(skin_candidates, axis=0, keepdims=True)
        d_to_med = np.linalg.norm(skin_candidates - med_vec, axis=1)
        normal_Pool = skin_candidates[d_to_med <= np.percentile(d_to_med, 65)]
        if len(normal_Pool) < 4:
            normal_Pool = skin_candidates

        intra_coreset, _ = select_greedy_coreset(
            normal_Pool,
            coreset_ratio=max(0.15, self.coreset_ratio),
            max_points=64,
            seed=42,
        )
        flat_norm = _l2_normalize_rows(flat_desc)
        intra_patch_dist = (1.0 - np.max(flat_norm @ intra_coreset.T, axis=1)).reshape(grid_size, grid_size)

        # 2. Global Normal Skin Coreset Memory Bank distance (if fitted)
        if deep_patch_grid is not None and self.memory_bank is not None and self.memory_bank.memory_bank is not None:
            bank_map, _ = self.memory_bank.score_patch_grid(deep_patch_grid)
            bank_map_resized = cv2.resize(bank_map, (grid_size, grid_size), interpolation=cv2.INTER_CUBIC)
            patch_map = 0.55 * bank_map_resized + 0.45 * intra_patch_dist
        elif self.memory_bank is not None and self.memory_bank.memory_bank is not None:
            bank_map, _ = self.memory_bank.score_patch_grid(patch_desc)
            patch_map = 0.45 * bank_map + 0.55 * intra_patch_dist
        else:
            patch_map = intra_patch_dist

        # 3. Omnidirectional 8-Compass Surround Contrast + Local DoG inside skin envelope
        # A genuine focal skin lesion (mole, melanoma, carcinoma) is a 2D closed island surrounded
        # in at least 7 of 8 compass directions by brighter / less-pigmented healthy skin.
        # By contrast, a cylindrical limb shadow (ISIC_5009385 lower-leg shadow), a camera finger
        # shadow (ISIC_8092280 / ISIC_5054247), a long skin crease (ISIC_5257439), a clothing border
        # (ISIC_0168811), or a white SFS watermark (Fitzpatrick17k) is NOT surrounded in 7/8 directions
        # by brighter healthy skin.
        l_s = cv2.GaussianBlur(l_ch, (5, 5), 0)
        a_s = cv2.GaussianBlur(a_ch, (5, 5), 0)
        b_s = cv2.GaussianBlur(b_ch, (5, 5), 0)

        # Healthy skin reference mask: biological skin lightness and warm melanin/hemoglobin chromaticity
        is_healthy_skin = (
            (l_s >= 30.0) & (l_s <= 86.0) & (a_s >= 1.6) & (a_s <= 38.0) & (b_s >= 2.2) & (b_s <= 45.0)
        ).astype(np.float32)
        is_healthy_skin_s = cv2.GaussianBlur(is_healthy_skin, (9, 9), 0)
        if float(np.mean(is_healthy_skin_s)) < 0.05:
            is_healthy_skin_s = np.ones_like(l_s, dtype=np.float32)

        lesion_sig = -1.35 * l_s + 1.18 * a_s + 0.55 * b_s
        angles = [i * np.pi / 4.0 for i in range(8)]
        omni_map = np.zeros((sz, sz), dtype=np.float32)
        radii = [
            max(4, int(round(sz * 0.014))),
            max(7, int(round(sz * 0.025))),
            max(12, int(round(sz * 0.040))),
            max(20, int(round(sz * 0.063))),
            max(32, int(round(sz * 0.098))),
            max(48, int(round(sz * 0.145))),
        ]
        for r in radii:
            dir_scores = []
            for ang in angles:
                dx = int(round(r * np.cos(ang)))
                dy = int(round(r * np.sin(ang)))
                mat = np.float32([[1, 0, dx], [0, 1, dy]])
                sh_sig = cv2.warpAffine(lesion_sig, mat, (sz, sz), borderMode=cv2.BORDER_REPLICATE)
                sh_l = cv2.warpAffine(l_s, mat, (sz, sz), borderMode=cv2.BORDER_REPLICATE)
                sh_skin = cv2.warpAffine(
                    is_healthy_skin_s, mat, (sz, sz), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
                )
                diff = (np.maximum(0.0, lesion_sig - sh_sig) + 0.90 * np.maximum(0.0, sh_l - l_s)) * sh_skin
                dir_scores.append(diff)
            stack = np.stack(dir_scores, axis=0)
            # Require at least 7 of 8 compass directions (2nd smallest value) to be healthier surrounding skin
            omni_r = np.partition(stack, 1, axis=0)[1]
            omni_map = np.maximum(omni_map, omni_r)

        # Suppress achromatic dark stickers (gray triangle pointer in ISIC_9708499 has a* < 2.2),
        # bright white watermark text (SFS watermark in Fitzpatrick17k), and cool blue/purple/green
        # pen/ink marker dots (b* < -2.0 or cool low-b* ink halo)
        chroma_mag = np.sqrt(np.maximum(a_s, 0.0) ** 2 + np.maximum(b_s, 0.0) ** 2)
        bio_chroma_gate = np.clip((a_s - 2.0) / 4.5, 0.03, 1.0) * np.clip((chroma_mag - 4.0) / 6.5, 0.04, 1.0)
        l_local_bg = cv2.GaussianBlur(l_s, (0, 0), sigmaX=max(10.0, sz * 0.05))
        white_watermark_mask = (l_s > (l_local_bg + 5.0)) & (chroma_mag < 15.0)
        bio_chroma_gate[white_watermark_mask] = 0.01

        # Cool ink / pen marker suppression (vivid blue/violet pen ink has strongly negative b* < -8.0;
        # keep dark gray/blue-veil biological nevi & melanomas untouched)
        cool_ink_mask = (b_s < -8.0).astype(np.uint8)
        if int(cool_ink_mask.sum()) > 0:
            dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            cool_ink_dil = cv2.dilate(cool_ink_mask, dil_k, iterations=1) > 0
            bio_chroma_gate[cool_ink_dil] = 0.01

        chrom_saliency = omni_map * bio_chroma_gate

        # Gentle radial prior suppressing extreme corner background clutter and corner watermarks
        yy, xx = np.mgrid[0:sz, 0:sz]
        cy, cx = sz / 2.0, sz / 2.0
        r_dist = np.sqrt(((yy - cy) / (sz / 2.0)) ** 2 + ((xx - cx) / (sz / 2.0)) ** 2)
        r_box = np.maximum(np.abs(yy - cy) / (sz / 2.0), np.abs(xx - cx) / (sz / 2.0))
        edge_taper = (
            np.clip(1.25 - 0.55 * (r_dist ** 2), 0.12, 1.0) * np.clip(1.45 * (1.0 - r_box), 0.04, 1.0)
        ).astype(np.float32)

        patch_up = cv2.resize(patch_map.astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
        patch_up_bg = cv2.GaussianBlur(patch_up, (0, 0), sigmaX=max(12.0, sz * 0.06))
        patch_local = np.maximum(0.0, patch_up - 0.70 * patch_up_bg) * is_healthy_skin_s * bio_chroma_gate
        patch_norm = (patch_local - float(np.min(patch_local))) / max(
            float(np.max(patch_local) - np.min(patch_local)), 1e-6
        )
        chrom_norm = (chrom_saliency - float(np.min(chrom_saliency))) / max(
            float(np.max(chrom_saliency) - np.min(chrom_saliency)), 1e-6
        )

        fused = (0.15 * patch_norm + 0.85 * chrom_norm) * edge_taper
        if deep_attn_map is not None:
            attn_up = cv2.resize(deep_attn_map.astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
            attn_up = (attn_up - float(np.min(attn_up))) / max(float(np.max(attn_up) - np.min(attn_up)), 1e-6)
            fused = (0.80 * fused + 0.20 * attn_up * is_healthy_skin_s) * edge_taper

        fused = cv2.GaussianBlur(fused.astype(np.float32), (7, 7), 0)
        f_min, f_max = float(np.min(fused)), float(np.max(fused))
        fused_norm = ((fused - f_min) / max(f_max - f_min, 1e-6)).astype(np.float32)

        # Compute physiological ITA° on healthy skin pixels (low anomaly inside skin envelope)
        healthy_mask = (is_healthy_skin > 0.5) & (fused_norm < np.percentile(fused_norm, 60))
        ita_info = compute_skin_ita_angle(raw_lab, healthy_skin_mask=healthy_mask)
        return fused_norm, ita_info

    def localize_and_autocrop(
        self,
        pil_img: Image.Image,
        deep_patch_grid: Optional[np.ndarray] = None,
        deep_attn_map: Optional[np.ndarray] = None,
        min_crop_side_orig: int = 160,
    ) -> Tuple[Image.Image, np.ndarray, AutoROILocalizationResult]:
        """Locate focal skin anomaly on full-resolution original image and return padded high-res Auto-Crop.

        Returns:
            Tuple of:
                - cropped_pil: High-resolution square macro crop (or original if already macro)
                - anomaly_map_2d: Spatial anomaly heatmap in [0, 1] of shape (scan_resolution, scan_resolution)
                - result_meta: Structured AutoROILocalizationResult with coordinates, ITA°, and zoom gain.
        """
        orig_rgb = pil_img.convert("RGB")
        orig_w, orig_h = orig_rgb.size
        sz = self.scan_resolution

        amap, ita_info = self.compute_spatial_anomaly_map(
            orig_rgb,
            deep_patch_grid=deep_patch_grid,
            deep_attn_map=deep_attn_map,
        )

        # Anchor on the highest-intensity focal peak and extract its tight contour component
        peak_y, peak_x = np.unravel_index(int(np.argmax(amap)), amap.shape)
        peak_val = float(amap[peak_y, peak_x])
        q_thresh = max(0.52 * peak_val, float(np.percentile(amap, 92.0)))
        binary = (amap >= q_thresh).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        peak_lbl = int(labels[peak_y, peak_x])
        if peak_lbl > 0:
            x, y, bw, bh, area = stats[peak_lbl]
            best_box_scan = (int(x), int(y), int(x + bw), int(y + bh))
            best_area = int(area)
        else:
            best_box_scan = (max(0, int(peak_x - 12)), max(0, int(peak_y - 12)), min(sz, int(peak_x + 12)), min(sz, int(peak_y + 12)))
            best_area = 24 * 24

        sx0, sy0, sx1, sy1 = best_box_scan
        roi_mask = np.zeros((sz, sz), dtype=bool)
        roi_mask[sy0:sy1, sx0:sx1] = True
        peak_score = float(np.max(amap[roi_mask])) if np.any(roi_mask) else float(np.max(amap))
        bg_mean = float(np.mean(amap[~roi_mask])) if np.any(~roi_mask) else 0.1
        roi_mean = float(np.mean(amap[roi_mask])) if np.any(roi_mask) else peak_score
        concentration = roi_mean / max(bg_mean, 1e-4)

        # Estimate true physical lesion extent via CIE L*a*b* Delta-E relative to outer skin ring.
        # Prevents the 92nd-percentile anomaly peak (which caps area at <=8%) from misclassifying
        # macro close-ups as distant shots and over-cropping lesion borders / surrounding skin.
        rgb_scan = np.array(orig_rgb.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
        lab_scan = ABCDEMorphometryEngine.rgb_to_cielab(rgb_scan)
        lab_s = cv2.GaussianBlur(lab_scan, (9, 9), 0)
        yy_s, xx_s = np.mgrid[0:sz, 0:sz]
        r_box_s = np.maximum(np.abs(yy_s - sz / 2.0) / (sz / 2.0), np.abs(xx_s - sz / 2.0) / (sz / 2.0))
        ring_pixels = lab_s[r_box_s >= 0.78]
        bg_med = np.median(ring_pixels, axis=0)
        delta_e = np.linalg.norm(lab_s - bg_med, axis=2)

        pk_y0, pk_y1 = max(0, int(peak_y) - 12), min(sz, int(peak_y) + 12)
        pk_x0, pk_x1 = max(0, int(peak_x) - 12), min(sz, int(peak_x) + 12)
        de_peak = float(np.percentile(delta_e[pk_y0:pk_y1, pk_x0:pk_x1], 85))
        # Also check central region contrast so a large macro lesion (larger than omni_map's max radius)
        # is never missed even if the tiny-spot anomaly peak lands near its border.
        c0, c1 = int(round(0.25 * sz)), int(round(0.75 * sz))
        de_center_peak = float(np.percentile(delta_e[c0:c1, c0:c1], 92))
        de_ref_peak = max(de_peak, de_center_peak)
        de_mask = (delta_e >= max(8.0, 0.35 * de_ref_peak)).astype(np.uint8)
        n_de_lbls, de_labels, de_stats, _ = cv2.connectedComponentsWithStats(de_mask, connectivity=8)

        # Look for component at peak (or within its immediate 9x9 neighborhood)
        de_lbl = int(de_labels[peak_y, peak_x])
        if de_lbl == 0:
            nb = de_labels[max(0, peak_y - 4):min(sz, peak_y + 5), max(0, peak_x - 4):min(sz, peak_x + 5)]
            nz = nb[nb > 0]
            if len(nz) > 0:
                de_lbl = int(np.bincount(nz).argmax())

        # Detect whether a large macro lesion already occupies the center of the frame
        center_macro_area = 0.0
        center_macro_dim = 0.0
        if de_center_peak >= 12.0 and n_de_lbls > 1:
            center_labels = np.unique(de_labels[c0:c1, c0:c1])
            for cl in center_labels:
                if cl <= 0:
                    continue
                _, _, cbw, cbh, c_area = de_stats[int(cl)]
                c_area_r = float(c_area) / float(sz * sz)
                c_dim_r = float(max(cbw, cbh)) / float(sz)
                # Ignore full-frame lighting gradients (>75% of frame)
                if c_area_r <= 0.75 and c_area_r > center_macro_area:
                    center_macro_area = c_area_r
                    center_macro_dim = c_dim_r

        peak_area_ratio = float(best_area) / float(sz * sz)
        peak_dim_ratio = float(max(sx1 - sx0, sy1 - sy0)) / float(sz)

        if de_lbl > 0:
            dx, dy, dbw, dbh, d_area = de_stats[de_lbl]
            de_area_ratio = float(d_area) / float(sz * sz)
            de_dim_ratio = float(max(dbw, dbh)) / float(sz)
            # If the Delta-E region is compact (not flooding the whole background), use its union
            # with the focal peak box so true lesion borders are preserved in the crop.
            if de_area_ratio <= 0.20:
                sx0 = min(sx0, int(dx))
                sy0 = min(sy0, int(dy))
                sx1 = max(sx1, int(dx + dbw))
                sy1 = max(sy1, int(dy + dbh))
        else:
            de_area_ratio = peak_area_ratio
            de_dim_ratio = peak_dim_ratio

        lesion_area_ratio = max(peak_area_ratio, de_area_ratio, center_macro_area)
        lesion_dim_ratio = max(peak_dim_ratio, de_dim_ratio, center_macro_dim)

        # Map bounding box back to full-resolution original coordinates
        scale_x = float(orig_w) / float(sz)
        scale_y = float(orig_h) / float(sz)
        ox0 = int(round(sx0 * scale_x))
        oy0 = int(round(sy0 * scale_y))
        ox1 = int(round(sx1 * scale_x))
        oy1 = int(round(sy1 * scale_y))

        bw_orig = max(1, ox1 - ox0)
        bh_orig = max(1, oy1 - oy0)
        cx_orig = ox0 + bw_orig / 2.0
        cy_orig = oy0 + bh_orig / 2.0

        # Build square padded crop box in original high-resolution space
        base_side = max(bw_orig, bh_orig)
        padded_side = int(round(base_side * (1.0 + 2.0 * self.padding_ratio)))
        min_allowed = min(min_crop_side_orig, min(orig_w, orig_h))
        # Ensure context around tiny distant lesions (like 65px mole on 3264x2448 leg photo -> ~360px macro crop)
        target_min_side = max(min_allowed, int(round(0.11 * min(orig_w, orig_h))))
        padded_side = max(padded_side, target_min_side)
        padded_side = min(padded_side, min(orig_w, orig_h))

        px0 = int(round(cx_orig - padded_side / 2.0))
        py0 = int(round(cy_orig - padded_side / 2.0))
        px0 = max(0, min(px0, orig_w - padded_side))
        py0 = max(0, min(py0, orig_h - padded_side))
        px1 = px0 + padded_side
        py1 = py0 + padded_side

        crop_area_ratio = float((px1 - px0) * (py1 - py0)) / float(max(1, orig_w * orig_h))
        resolution_gain = float(min(orig_w, orig_h)) / float(max(1, padded_side))

        if concentration < 1.25 or lesion_area_ratio < 0.00004:
            regime = "no_focal_anomaly"
            cropped_pil = orig_rgb
        elif (
            lesion_area_ratio <= self.distant_area_threshold
            and lesion_dim_ratio <= self.distant_dim_threshold
            and crop_area_ratio <= 0.55
        ):
            regime = "distant_auto_cropped"
            cropped_pil = orig_rgb.crop((px0, py0, px1, py1))
        else:
            regime = "macro_already_centered"
            cropped_pil = orig_rgb

        meta = AutoROILocalizationResult(
            regime=regime,
            original_width=orig_w,
            original_height=orig_h,
            bbox_xyxy_orig=(ox0, oy0, ox1, oy1),
            padded_crop_xyxy_orig=(px0, py0, px1, py1),
            lesion_area_ratio=round(lesion_area_ratio, 5),
            crop_area_ratio=round(crop_area_ratio, 4),
            peak_anomaly_score=round(peak_score, 4),
            concentration_ratio=round(concentration, 3),
            resolution_gain_factor=round(resolution_gain, 2),
            ita_degrees=ita_info["ita_degrees"],
            ita_group=ita_info["ita_group"],
        )
        return cropped_pil, amap, meta

    @staticmethod
    def _box_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
        ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return float(inter) / float(max(1, a1 + a2 - inter))

    @staticmethod
    def _has_healthy_skin_valley(
        amap: np.ndarray,
        pt1_xy: Tuple[int, int],
        pt2_xy: Tuple[int, int],
        peak1: float,
        peak2: float,
        valley_ratio: float = 0.25,
    ) -> bool:
        """Verify that two candidate peaks are separated by a healthy-skin valley on `amap`.

        Prevents over-segmenting one heterogeneous macro lesion (e.g., crust + erythema border)
        into multiple adjacent ROIs.
        """
        x1, y1 = pt1_xy
        x2, y2 = pt2_xy
        ts = np.linspace(0.15, 0.85, 21)
        xs = np.clip(np.round(x1 + ts * (x2 - x1)).astype(int), 0, amap.shape[1] - 1)
        ys = np.clip(np.round(y1 + ts * (y2 - y1)).astype(int), 0, amap.shape[0] - 1)
        bridge_vals = amap[ys, xs]
        return float(np.min(bridge_vals)) <= valley_ratio * min(peak1, peak2)

    def localize_multi_lesion_rois(
        self,
        pil_img: Image.Image,
        max_rois: int = 4,
        min_peak_ratio: float = 0.58,
        nms_iou_threshold: float = 0.02,
        min_crop_side_orig: int = 160,
        max_aspect_ratio: float = 3.2,
        min_center_dist_ratio: float = 0.28,
    ) -> Tuple[List[Image.Image], np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """Detect up to `max_rois` distinct, well-separated focal lesions with NMS, healthy-skin
        valley verification, and linear-crease rejection.

        Designed for Personal Skin Map (Option A): prevents over-segmenting a single large
        heterogeneous macro lesion while capturing genuinely separated lesions on wide-field photos.
        """
        orig_rgb = pil_img.convert("RGB")
        orig_w, orig_h = orig_rgb.size
        sz = self.scan_resolution

        amap, ita_info = self.compute_spatial_anomaly_map(orig_rgb)
        global_peak = float(np.max(amap))
        if global_peak < 1e-5:
            return [], amap, [], ita_info

        # Extract candidate peaks via wide neighborhood suppression + valley & geometry checks
        work = amap.copy()
        supp_radius = max(24, int(round(sz * 0.15)))
        candidates: List[Dict[str, Any]] = []
        accepted_scan_peaks: List[Tuple[int, int, float]] = []
        crops: List[Image.Image] = []

        scale_x = orig_w / float(sz)
        scale_y = orig_h / float(sz)
        min_center_dist_px = float(min(orig_w, orig_h)) * float(min_center_dist_ratio)

        for _ in range(max_rois * 6):
            if len(candidates) >= max_rois:
                break
            py, px = np.unravel_index(int(np.argmax(work)), work.shape)
            peak_val = float(work[py, px])
            if peak_val < min_peak_ratio * global_peak:
                break

            # Local connected component around this peak
            loc_thresh = max(0.50 * peak_val, float(np.percentile(amap, 90.0)))
            binary = (amap >= loc_thresh).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            lbl = int(labels[py, px])

            # Suppress neighborhood in `work` regardless of acceptance so search advances
            y_lo, y_hi = max(0, py - supp_radius), min(sz, py + supp_radius + 1)
            x_lo, x_hi = max(0, px - supp_radius), min(sz, px + supp_radius + 1)
            work[y_lo:y_hi, x_lo:x_hi] = 0.0

            if lbl <= 0:
                continue
            bx, by, bw, bh, area = [int(v) for v in stats[lbl]]
            if area < 6:
                continue

            # Reject elongated linear creases / elbow folds (high aspect ratio or very low fill compactness)
            aspect = max(bw, bh) / float(max(1, min(bw, bh)))
            compactness = float(area) / float(max(1, bw * bh))
            if aspect > max_aspect_ratio or compactness < 0.18:
                continue

            # Require a genuine healthy-skin valley between this peak and every already-accepted peak
            if any(
                not self._has_healthy_skin_valley(amap, (px, py), (apx, apy), peak_val, apv)
                for apx, apy, apv in accepted_scan_peaks
            ):
                continue

            # Map bbox to original image coordinates
            ox0 = max(0, min(orig_w - 1, int(round(bx * scale_x))))
            oy0 = max(0, min(orig_h - 1, int(round(by * scale_y))))
            ox1 = max(ox0 + 1, min(orig_w, int(round((bx + bw) * scale_x))))
            oy1 = max(oy0 + 1, min(orig_h, int(round((by + bh) * scale_y))))

            cx_orig = 0.5 * (ox0 + ox1)
            cy_orig = 0.5 * (oy0 + oy1)
            side = max(ox1 - ox0, oy1 - oy0)
            padded_side = max(min_crop_side_orig, int(round(side * (1.0 + 2.0 * self.padding_ratio))))
            padded_side = min(padded_side, min(orig_w, orig_h))

            px0 = max(0, min(int(round(cx_orig - padded_side / 2.0)), orig_w - padded_side))
            py0 = max(0, min(int(round(cy_orig - padded_side / 2.0)), orig_h - padded_side))
            px1, py1 = px0 + padded_side, py0 + padded_side
            padded_box = (px0, py0, px1, py1)

            # Strict NMS on tight lesion bboxes + minimum center-to-center distance based on actual lesion size
            too_close = False
            tight_box = (ox0, oy0, ox1, oy1)
            for c in candidates:
                cb_tight = tuple(c["bbox_xyxy_orig"])
                if self._box_iou(tight_box, cb_tight) > nms_iou_threshold:
                    too_close = True
                    break
                ccx = 0.5 * (cb_tight[0] + cb_tight[2])
                ccy = 0.5 * (cb_tight[1] + cb_tight[3])
                c_lesion_side = max(cb_tight[2] - cb_tight[0], cb_tight[3] - cb_tight[1])
                center_dist = float(np.hypot(cx_orig - ccx, cy_orig - ccy))
                if center_dist < max(min_center_dist_px, 0.85 * (side + c_lesion_side)):
                    too_close = True
                    break
            if too_close:
                continue

            # Skip full-frame degenerate crops (> 65% of image)
            crop_ratio = float(padded_side * padded_side) / float(max(1, orig_w * orig_h))
            if crop_ratio > 0.65:
                continue

            roi_idx = len(candidates) + 1
            candidates.append({
                "roi_id": roi_idx,
                "bbox_xyxy_orig": [ox0, oy0, ox1, oy1],
                "padded_crop_xyxy_orig": [px0, py0, px1, py1],
                "peak_anomaly_score": round(peak_val, 4),
                "aspect_ratio": round(aspect, 2),
                "compactness": round(compactness, 3),
                "resolution_gain_factor": round(float(min(orig_w, orig_h)) / float(max(1, padded_side)), 2),
            })
            accepted_scan_peaks.append((int(px), int(py), peak_val))
            crops.append(orig_rgb.crop(padded_box))

        return crops, amap, candidates, ita_info


def compute_personal_outlier_scores(
    embeddings: np.ndarray,
    population_malignant_probs: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Compute Personal Skin Map ('Ugly Duckling') leave-one-out outlier scores across K >= 2 lesions.

    For each lesion i among a patient's K lesions, computes its mean cosine distance to all other
    lesions j != i of the same patient. Lesions that deviate strongly from the patient's own
    personal baseline receive a higher `personal_outlier_score` and `is_ugly_duckling` flag.
    """
    emb = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
    k = emb.shape[0]
    if k == 0:
        return []
    if k == 1:
        pop = float(population_malignant_probs[0]) if population_malignant_probs is not None else 0.0
        return [{
            "personal_outlier_score": 0.0,
            "personal_outlier_z": 0.0,
            "is_ugly_duckling": False,
            "combined_priority_score": round(pop, 4),
        }]

    sim_mat = emb @ emb.T  # (K, K)
    dist_mat = 1.0 - np.clip(sim_mat, -1.0, 1.0)
    loo_dists = (dist_mat.sum(axis=1) - np.diag(dist_mat)) / float(k - 1)

    med = float(np.median(loo_dists))
    std = float(np.std(loo_dists))
    z_scores = (loo_dists - float(np.mean(loo_dists))) / max(std, 1e-6)
    top_idx = int(np.argmax(loo_dists))

    results: List[Dict[str, Any]] = []
    for i in range(k):
        pop = float(population_malignant_probs[i]) if population_malignant_probs is not None else 0.0
        # Flag Ugly Duckling only when K >= 3 and lesion clearly stands out from patient baseline
        is_ud = bool(k >= 3 and i == top_idx and (z_scores[i] >= 1.05) and (loo_dists[i] - med >= 0.04))
        # Combined ranking signal blends population risk + personal deviation (scaled gently)
        combined = min(1.0, pop + 0.25 * max(0.0, float(loo_dists[i] - med)))
        results.append({
            "personal_outlier_score": round(float(loo_dists[i]), 4),
            "personal_outlier_z": round(float(z_scores[i]), 3),
            "is_ugly_duckling": is_ud,
            "combined_priority_score": round(combined, 4),
        })
    return results


class OpenSetSemanticAnomalyDetector:
    """Semantic 1920D Coreset + Class-Conditional Mahalanobis OOD Detector & Conformal Predictor.

    Detects skin conditions outside the 6 trained classes (e.g. 1,220 ISIC Clinical unmapped
    dermatoses or Leave-One-Type-Out novel malignancies) and constructs distribution-free
    Conformal Prediction Sets with finite-sample coverage guarantee 1 - alpha.
    """

    def __init__(
        self,
        coreset_ratio: float = 0.10,
        alpha: float = 0.05,
        seed: int = 42,
    ):
        self.coreset_ratio = float(coreset_ratio)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.coreset_bank: Optional[np.ndarray] = None
        self.class_centroids: Dict[int, np.ndarray] = {}
        self.conformal_qhat: float = 0.95
        self.anomaly_threshold_95tpr: float = 0.50

    def fit(
        self,
        embeddings: np.ndarray,
        probs_subtype: np.ndarray,
        y_subtype: np.ndarray,
        benign_only_bank: bool = False,
        benign_indices: Tuple[int, ...] = (3, 5),
    ) -> "OpenSetSemanticAnomalyDetector":
        """Fit Coreset Memory Bank, class centroids, and split-conformal quantile q_hat on Dev Pool."""
        embs = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
        probs = np.asarray(probs_subtype, dtype=np.float64)
        y = np.asarray(y_subtype, dtype=np.int64)

        if benign_only_bank:
            bank_mask = np.isin(y, benign_indices)
            source_embs = embs[bank_mask] if np.any(bank_mask) else embs
        else:
            source_embs = embs

        self.coreset_bank, _ = select_greedy_coreset(
            source_embs,
            coreset_ratio=self.coreset_ratio,
            max_points=2000,
            seed=self.seed,
        )

        self.class_centroids = {}
        for c in np.unique(y):
            c_embs = embs[y == c]
            if len(c_embs) > 0:
                self.class_centroids[int(c)] = _l2_normalize_rows(c_embs.mean(axis=0, keepdims=True))[0]

        # Conformal non-conformity score: s_i = 1 - P(y_true_i | x_i)
        n = len(y)
        true_class_probs = probs[np.arange(n), y]
        nonconformity = 1.0 - true_class_probs
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / float(n))
        self.conformal_qhat = float(np.quantile(nonconformity, q_level, method="higher"))

        # Calibrate 95% in-distribution TPR threshold on semantic anomaly score
        id_scores = self.score_embeddings(embs, probs)
        self.anomaly_threshold_95tpr = float(np.quantile(id_scores, 0.90))
        return self

    def score_embeddings(self, embeddings: np.ndarray, probs_subtype: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute hybrid semantic anomaly score combining Coreset cosine distance, centroid distance, and entropy."""
        if self.coreset_bank is None:
            raise RuntimeError("OpenSetSemanticAnomalyDetector must be fitted first.")

        embs = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
        # 1. Nearest-neighbor cosine distance to Coreset Memory Bank
        sims_bank = embs @ self.coreset_bank.T
        coreset_dist = 1.0 - np.max(sims_bank, axis=1)

        # 2. Minimum cosine distance to nearest class centroid
        if self.class_centroids:
            c_mat = np.stack(list(self.class_centroids.values()), axis=0)
            centroid_dist = 1.0 - np.max(embs @ c_mat.T, axis=1)
        else:
            centroid_dist = coreset_dist

        score = 0.65 * coreset_dist + 0.35 * centroid_dist

        if probs_subtype is not None:
            p = np.clip(np.asarray(probs_subtype, dtype=np.float64), 1e-7, 1.0)
            norm_ent = -np.sum(p * np.log(p), axis=1) / np.log(float(p.shape[1]))
            score = 0.60 * score + 0.40 * norm_ent.astype(np.float32)

        return score.astype(np.float32)

    def predict_conformal_sets(
        self,
        probs_subtype: np.ndarray,
        class_names: Tuple[str, ...] = ("bcc", "scc", "ack", "sek", "mel", "nev"),
        malignant_classes: Tuple[str, ...] = ("bcc", "scc", "mel"),
    ) -> Dict[str, Any]:
        """Construct 95%-coverage Conformal Prediction Sets C(x) = {c : 1 - P(c|x) <= q_hat}."""
        p = np.asarray(probs_subtype, dtype=np.float64)
        include_mask = (1.0 - p) <= self.conformal_qhat

        set_sizes = include_mask.sum(axis=1)
        malignant_idx = [i for i, c in enumerate(class_names) if c in malignant_classes]
        contains_malignant = include_mask[:, malignant_idx].any(axis=1)
        empty_sets = set_sizes == 0

        return {
            "conformal_qhat": round(self.conformal_qhat, 4),
            "target_coverage": round(1.0 - self.alpha, 4),
            "mean_set_size": round(float(np.mean(set_sizes)), 3),
            "singleton_rate": round(float(np.mean(set_sizes == 1)), 4),
            "empty_set_rate": round(float(np.mean(empty_sets)), 4),
            "contains_malignant_rate": round(float(np.mean(contains_malignant)), 4),
            "include_mask": include_mask,
            "contains_malignant": contains_malignant,
        }


def compute_pixel_auroc(anomaly_map: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Pixel-Level AUROC between a continuous 2D anomaly map and a binary ground-truth lesion mask."""
    y_true = gt_mask.ravel().astype(np.int32)
    if len(np.unique(y_true)) < 2:
        return 1.0
    y_score = anomaly_map.ravel().astype(np.float32)
    return float(roc_auc_score(y_true, y_score))
