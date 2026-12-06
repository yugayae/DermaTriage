"""Stage 3.5d: Personal Skin Map (Option A: Multi-ROI Top-K + Real-Patient Ugly Duckling)
and Adaptive Capture Advisor Validation.

Strictly uses Dev Pool (data/splits/v2/dev_pool_5fold.csv, cached 5-fold OOF embeddings &
probabilities, and Dev Pool raw images). ZERO access to Internal Test (367) or Stanford DDI (656).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer, compute_personal_outlier_scores
from ml.inference.capture_advisor import AdaptiveCaptureAdvisor
from ml.training.experiment_runner import DEFAULT_EXP_DIR, DEFAULT_SPLITS_CSV, PROJECT_ROOT

OUT_DIR = DEFAULT_EXP_DIR / "personal_skin_map_08f"
FIG_DIR = OUT_DIR / "figures"
WINNERS = ["convnext_tiny", "swin_tiny", "dinov2_small"]

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.3,
})


def load_dev_1920d_and_oof() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load aligned Dev Pool splits, calibrated OOF probabilities, and 1920D L2-normalized embeddings."""
    df_s = pd.read_csv(DEFAULT_SPLITS_CSV)
    df_e = pd.read_csv(DEFAULT_EXP_DIR / "ensemble_v1_oof_calibrated.csv")
    df_s["prob_malignant"] = df_e["prob_malignant"].values
    df_s["prob_mel"] = df_e["prob_mel"].values
    df_s["pred_subtype"] = df_e["pred_subtype"].values

    target_ids = df_s["image_id"].astype(str).tolist()
    blocks = []
    for name in WINNERS:
        npz = np.load(DEFAULT_EXP_DIR / f"s24c_{name}_5fold" / "oof_embeddings.npz", allow_pickle=False)
        ids = [str(x) for x in npz["image_ids"]]
        emb = npz["embeddings"].astype(np.float32)
        idx_map = {img_id: i for i, img_id in enumerate(ids)}
        blocks.append(np.stack([emb[idx_map[img_id]] for img_id in target_ids], axis=0))

    x_1920 = np.concatenate(blocks, axis=1).astype(np.float32)
    x_1920 = x_1920 / np.maximum(np.linalg.norm(x_1920, axis=1, keepdims=True), 1e-12)
    return df_s, x_1920


# ---------------------------------------------------------------------------
# 1. Real Multi-Lesion Patient Ugly Duckling Validation (100% Real Data!)
# ---------------------------------------------------------------------------
def run_real_patient_ugly_duckling(df_s: pd.DataFrame, x_1920: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    clean = df_s[df_s["has_patient_id"] == True].copy()
    clean_idx = clean.index.values

    pop_aucs, ud_aucs, comb_aucs = [], [], []
    pop_top1, ud_top1, comb_top1 = [], [], []
    n_mixed = 0
    n_patients_3plus = 0
    spotlight_case: Dict[str, Any] = {}

    for pid, grp in clean.groupby("patient_id"):
        if len(grp) < 3:
            continue
        n_patients_3plus += 1
        idxs = grp.index.values
        y_mal = (grp["triage_3class"].values == "malignant").astype(int)
        if y_mal.sum() == 0 or y_mal.sum() == len(y_mal):
            continue
        n_mixed += 1

        embs = x_1920[idxs]
        pop_p = grp["prob_malignant"].values.astype(np.float64)
        ud_res = compute_personal_outlier_scores(embs, population_malignant_probs=pop_p)
        ud_scores = np.array([r["personal_outlier_score"] for r in ud_res], dtype=np.float64)
        comb_scores = np.array([r["combined_priority_score"] for r in ud_res], dtype=np.float64)

        pop_aucs.append(float(roc_auc_score(y_mal, pop_p)))
        ud_aucs.append(float(roc_auc_score(y_mal, ud_scores)))
        comb_aucs.append(float(roc_auc_score(y_mal, comb_scores)))

        pop_top1.append(float(y_mal[int(np.argmax(pop_p))]))
        ud_top1.append(float(y_mal[int(np.argmax(ud_scores))]))
        comb_top1.append(float(y_mal[int(np.argmax(comb_scores))]))

        if str(pid) == "IP_4689093":
            rows_sp = []
            for j, (_, r_row) in enumerate(grp.iterrows()):
                rows_sp.append({
                    "image_id": str(r_row["image_id"]),
                    "file_path": str(r_row["file_path"]),
                    "subtype": str(r_row["subtype"]),
                    "triage_3class": str(r_row["triage_3class"]),
                    "prob_malignant": round(float(pop_p[j]), 4),
                    "personal_outlier_score": ud_res[j]["personal_outlier_score"],
                    "personal_outlier_z": ud_res[j]["personal_outlier_z"],
                    "is_ugly_duckling": ud_res[j]["is_ugly_duckling"],
                    "combined_priority_score": ud_res[j]["combined_priority_score"],
                })
            spotlight_case = {"patient_id": str(pid), "lesions": rows_sp}

    summary = {
        "total_patients_with_3plus_lesions": n_patients_3plus,
        "mixed_benign_and_malignant_patients": n_mixed,
        "within_patient_mean_auc": {
            "population_model_only": round(float(np.mean(pop_aucs)), 4),
            "personal_outlier_1920d_only": round(float(np.mean(ud_aucs)), 4),
            "combined_pop_plus_personal": round(float(np.mean(comb_aucs)), 4),
        },
        "top1_malignant_hit_rate_pct": {
            "population_model_only": round(float(np.mean(pop_top1) * 100.0), 2),
            "personal_outlier_1920d_only": round(float(np.mean(ud_top1) * 100.0), 2),
            "combined_pop_plus_personal": round(float(np.mean(comb_top1) * 100.0), 2),
        },
        "spotlight_patient_IP_4689093": spotlight_case,
    }
    return summary, spotlight_case


# ---------------------------------------------------------------------------
# 2. Controlled Multi-Lesion Multi-ROI Benchmark + Blue-Ink & Crease Stress Test
# ---------------------------------------------------------------------------
def _build_multi_lesion_canvas(
    lesion_pils: List[Image.Image],
    rng: np.random.Generator,
    canvas_size: int = 896,
    add_ink_and_crease: bool = True,
) -> Tuple[Image.Image, List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """Build a realistic 896x896 skin canvas with 3 distinct Dev Pool lesions + optional blue ink dot & dark crease."""
    base_rgb = np.array(lesion_pils[0].convert("RGB").resize((256, 256)), dtype=np.uint8)
    border = np.concatenate([base_rgb[:24].reshape(-1, 3), base_rgb[-24:].reshape(-1, 3)], axis=0)
    med_skin = np.median(border, axis=0).astype(np.float32)
    std_skin = np.clip(np.std(border, axis=0), 3.0, 12.0).astype(np.float32)

    low_f = cv2.resize(rng.normal(0.0, 1.0, (canvas_size // 16, canvas_size // 16, 3)).astype(np.float32), (canvas_size, canvas_size))
    fine = cv2.GaussianBlur(rng.normal(0.0, 0.3, (canvas_size, canvas_size, 3)).astype(np.float32), (3, 3), 0)
    canvas = np.clip(med_skin.reshape(1, 1, 3) + (0.65 * low_f + 0.35 * fine) * std_skin.reshape(1, 1, 3), 15.0, 245.0).astype(np.uint8)

    # Place 3 distinct lesions in well-separated quadrants
    quads = [(140, 140), (540, 160), (340, 520)]
    gt_centers: List[Tuple[int, int]] = []
    for idx, im in enumerate(lesion_pils[:3]):
        side = int(rng.integers(140, 195))
        patch = np.array(im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32)
        qx, qy = quads[idx]
        x0 = int(np.clip(qx + rng.integers(-45, 45), 90, canvas_size - 90 - side))
        y0 = int(np.clip(qy + rng.integers(-45, 45), 90, canvas_size - 90 - side))
        x1, y1 = x0 + side, y0 + side

        yy, xx = np.mgrid[0:side, 0:side]
        r_n = np.sqrt(((yy - side / 2.0) / (0.46 * side)) ** 2 + ((xx - side / 2.0) / (0.46 * side)) ** 2)
        alpha = np.clip(1.0 - np.maximum(0.0, (r_n - 0.55) / 0.45), 0.0, 1.0)[..., np.newaxis].astype(np.float32)
        canvas[y0:y1, x0:x1] = (alpha * patch + (1.0 - alpha) * canvas[y0:y1, x0:x1].astype(np.float32)).astype(np.uint8)
        gt_centers.append((x0 + side // 2, y0 + side // 2))

    ink_center = (160, 620)
    crease_center = (640, 620)
    if add_ink_and_crease:
        # Synthetic blue pen dot (cool b* < 0)
        cv2.circle(canvas, ink_center, 14, (32, 58, 175), -1)
        cv2.GaussianBlur(canvas[ink_center[1] - 18:ink_center[1] + 18, ink_center[0] - 18:ink_center[0] + 18], (5, 5), 0,
                         dst=canvas[ink_center[1] - 18:ink_center[1] + 18, ink_center[0] - 18:ink_center[0] + 18])
        # Synthetic dark elongated elbow crease (linear dark shadow band)
        overlay = canvas.copy()
        cv2.line(overlay, (510, 560), (770, 680), (int(med_skin[0] * 0.52), int(med_skin[1] * 0.52), int(med_skin[2] * 0.52)), 18)
        overlay = cv2.GaussianBlur(overlay, (15, 15), 0)
        canvas = cv2.addWeighted(canvas, 0.35, overlay, 0.65, 0)

    return Image.fromarray(canvas), gt_centers, ink_center, crease_center


def run_multi_roi_and_artifact_benchmark(df_s: pd.DataFrame) -> Tuple[Dict[str, Any], List[Tuple[Image.Image, List[Dict[str, Any]], List[Tuple[int, int]]]]]:
    localizer = TwoStagePatchLocalizer(scan_resolution=320, patch_size=14, padding_ratio=0.25)
    pool = df_s[df_s["dataset"].isin(["pad_ufes_20", "isic_clinical"])].sample(n=180, random_state=42).reset_index(drop=True)
    imgs_loaded = []
    for _, row in pool.iterrows():
        p = PROJECT_ROOT / str(row["file_path"])
        if p.exists():
            with Image.open(p) as im:
                imgs_loaded.append(im.convert("RGB"))
        if len(imgs_loaded) >= 120:
            break

    rng = np.random.default_rng(42)
    n_canvases = 60
    rec1, rec3, rec4 = [], [], []
    ink_hits_top1, crease_hits_top1, ink_hits_any = [], [], []
    examples: List[Tuple[Image.Image, List[Dict[str, Any]], List[Tuple[int, int]]]] = []

    for i in range(n_canvases):
        chosen = [imgs_loaded[int(idx)] for idx in rng.choice(len(imgs_loaded), size=3, replace=False)]
        canvas, gt_centers, ink_c, crease_c = _build_multi_lesion_canvas(chosen, rng, add_ink_and_crease=True)
        _, _, cands, _ = localizer.localize_multi_lesion_rois(canvas, max_rois=4, min_peak_ratio=0.35, min_crop_side_orig=160)

        def _hit_frac(top_k: int) -> float:
            sub = cands[:top_k]
            hits = 0
            for gx, gy in gt_centers:
                if any(c["padded_crop_xyxy_orig"][0] <= gx <= c["padded_crop_xyxy_orig"][2] and
                       c["padded_crop_xyxy_orig"][1] <= gy <= c["padded_crop_xyxy_orig"][3] for c in sub):
                    hits += 1
            return hits / float(len(gt_centers))

        rec1.append(_hit_frac(1))
        rec3.append(_hit_frac(3))
        rec4.append(_hit_frac(4))

        def _box_contains(c: Dict[str, Any], pt: Tuple[int, int]) -> bool:
            bx0, by0, bx1, by1 = c["bbox_xyxy_orig"]
            return bx0 <= pt[0] <= bx1 and by0 <= pt[1] <= by1

        ink_hits_top1.append(float(len(cands) > 0 and _box_contains(cands[0], ink_c)))
        crease_hits_top1.append(float(len(cands) > 0 and _box_contains(cands[0], crease_c)))
        ink_hits_any.append(float(any(_box_contains(c, ink_c) for c in cands)))

        if len(examples) < 3 and len(cands) >= 3:
            examples.append((canvas, cands, gt_centers))

    return {
        "n_canvases_3lesions_each": n_canvases,
        "roi_recall_at_1_pct": round(float(np.mean(rec1) * 100.0), 2),
        "roi_recall_at_3_pct": round(float(np.mean(rec3) * 100.0), 2),
        "roi_recall_at_4_pct": round(float(np.mean(rec4) * 100.0), 2),
        "blue_ink_dot_top1_false_capture_pct": round(float(np.mean(ink_hits_top1) * 100.0), 2),
        "blue_ink_dot_any_top4_false_capture_pct": round(float(np.mean(ink_hits_any) * 100.0), 2),
        "linear_crease_top1_false_capture_pct": round(float(np.mean(crease_hits_top1) * 100.0), 2),
    }, examples


# ---------------------------------------------------------------------------
# 3. Real High-Res Wide-Field Multi-ROI Showcase
# ---------------------------------------------------------------------------
def collect_real_wide_multi_roi_examples(
    df_s: pd.DataFrame,
) -> List[Tuple[str, str, Image.Image, np.ndarray, List[Dict[str, Any]], List[Image.Image]]]:
    """Run Multi-ROI Top-K on the 6 real panoramic wide-field 3264x2448 ISIC Clinical originals
    and return (image_id, subtitle, orig_rgb, anomaly_map, candidates, zoomed_crops).
    """
    localizer = TwoStagePatchLocalizer(scan_resolution=448, patch_size=14, padding_ratio=0.25)
    panoramic_ids = [
        "ISIC_5009385",
        "ISIC_0168811",
        "ISIC_5054247",
        "ISIC_5257439",
        "ISIC_8092280",
        "ISIC_9708499",
    ]
    found: List[Tuple[str, str, Image.Image, np.ndarray, List[Dict[str, Any]], List[Image.Image]]] = []
    for iid in panoramic_ids:
        sub = df_s[df_s["image_id"].astype(str) == iid]
        if sub.empty:
            continue
        row = sub.iloc[0]
        p = PROJECT_ROOT / str(row["file_path"])
        if not p.exists():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        crops, amap, cands, _ = localizer.localize_multi_lesion_rois(
            rgb, max_rois=4, min_peak_ratio=0.58, min_center_dist_ratio=0.20, min_crop_side_orig=224
        )
        found.append((iid, f"{row['subtype'].upper()}, {rgb.size[0]}×{rgb.size[1]}", rgb, amap, cands, crops))
    return found


# ---------------------------------------------------------------------------
# 4. Adaptive Capture Advisor Degradation Benchmark
# ---------------------------------------------------------------------------
def run_adaptive_capture_benchmark(df_s: pd.DataFrame) -> List[Dict[str, Any]]:
    sample_df = df_s[df_s["dataset"].isin(["pad_ufes_20", "isic_clinical"])].sample(n=100, random_state=42)
    clean_imgs = []
    for _, row in sample_df.iterrows():
        p = PROJECT_ROOT / str(row["file_path"])
        if p.exists():
            with Image.open(p) as im:
                clean_imgs.append(im.convert("RGB"))

    conditions = [
        ("Clean Macro (Original)", lambda arr: arr, None),
        ("Severe Blur (sigma=4.0)", lambda arr: cv2.GaussianBlur(arr, (0, 0), 4.0), None),
        ("Underexposed (-65% Light)", lambda arr: np.clip(arr.astype(np.float32) * 0.35, 0, 255).astype(np.uint8), None),
        ("Overexposed / Flash Glare", lambda arr: np.clip(arr.astype(np.float32) * 1.45 + 65.0, 0, 255).astype(np.uint8), None),
        ("Distant Shot (Zoom 3.8x)", lambda arr: arr, {"regime": "distant_auto_cropped", "resolution_gain_factor": 3.8}),
    ]

    rows = []
    for cond_name, fn, loc_mock in conditions:
        retake_cnt = 0
        any_tip_cnt = 0
        for im in clean_imgs:
            mod = Image.fromarray(fn(np.array(im, dtype=np.uint8)))
            res = AdaptiveCaptureAdvisor.evaluate(mod, localization=loc_mock)
            if res["capture_quality"] == "retake_recommended":
                retake_cnt += 1
            if res["capture_quality"] != "good":
                any_tip_cnt += 1
        rows.append({
            "condition": cond_name,
            "n_images": len(clean_imgs),
            "retake_recommended_pct": round(retake_cnt / len(clean_imgs) * 100.0, 1),
            "any_guidance_tip_pct": round(any_tip_cnt / len(clean_imgs) * 100.0, 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Rendering 4 Publication Figures
# ---------------------------------------------------------------------------
def render_figures(
    ud_summary: Dict[str, Any],
    spotlight: Dict[str, Any],
    mroi_summary: Dict[str, Any],
    mroi_examples: List[Tuple[Image.Image, List[Dict[str, Any]], List[Tuple[int, int]]]],
    real_wide_examples: List[Tuple[str, str, Image.Image, np.ndarray, List[Dict[str, Any]], List[Image.Image]]],
    capture_rows: List[Dict[str, Any]],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: Real Patient Ugly Duckling (Quant + Spotlight IP_4689093)
    fig = plt.figure(figsize=(13.5, 7.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.25)
    ax_l = fig.add_subplot(gs[0, :3])
    ax_r = fig.add_subplot(gs[0, 3:])

    labels = ["Population Model\n(P_malignant)", "Personal Outlier\n(1920D LOO Only)", "Combined\n(Pop + Personal)"]
    aucs = [
        ud_summary["within_patient_mean_auc"]["population_model_only"],
        ud_summary["within_patient_mean_auc"]["personal_outlier_1920d_only"],
        ud_summary["within_patient_mean_auc"]["combined_pop_plus_personal"],
    ]
    hits = [
        ud_summary["top1_malignant_hit_rate_pct"]["population_model_only"],
        ud_summary["top1_malignant_hit_rate_pct"]["personal_outlier_1920d_only"],
        ud_summary["top1_malignant_hit_rate_pct"]["combined_pop_plus_personal"],
    ]
    cols = ["#64748B", "#2563EB", "#0F766E"]
    b1 = ax_l.bar(labels, aucs, color=cols, width=0.52)
    ax_l.set_ylim(0.4, 1.05)
    ax_l.set_ylabel("Mean Within-Patient ROC-AUC")
    ax_l.set_title(f"Real Mixed Patients (n={ud_summary['mixed_benign_and_malignant_patients']}): Malignant Ranking AUC")
    for rect, v in zip(b1, aucs):
        ax_l.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontweight="bold")

    b2 = ax_r.bar(labels, hits, color=cols, width=0.52)
    ax_r.set_ylim(0, 108)
    ax_r.set_ylabel("Top-1 Malignant Hit Rate (%)")
    ax_r.set_title(f"Real Mixed Patients (n={ud_summary['mixed_benign_and_malignant_patients']}): Top-1 Hit Rate")
    for rect, v in zip(b2, hits):
        ax_r.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold")

    # Bottom strip: all 6 real lesions of patient IP_4689093 (5 benign + 1 malignant)
    for j, item in enumerate(spotlight.get("lesions", [])[:6]):
        ax_im = fig.add_subplot(gs[1, j])
        p = PROJECT_ROOT / item["file_path"]
        if p.exists():
            with Image.open(p) as im:
                ax_im.imshow(im.convert("RGB"))
        is_mal = item["triage_3class"] == "malignant"
        is_ud = item["is_ugly_duckling"]
        ttl_col = "#DC2626" if is_mal else "#0F766E"
        tag = " [UD★]" if is_ud else ""
        ax_im.set_title(
            f"{item['subtype'].upper()} ({'MAL' if is_mal else 'BEN'}){tag}\n"
            f"P_mal={item['prob_malignant']:.2f} | UD={item['personal_outlier_score']:.2f}",
            fontsize=8.0,
            color=ttl_col,
            fontweight="bold" if is_mal else "normal",
        )
        for spine in ax_im.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#DC2626" if is_mal else "#CBD5E1")
            spine.set_linewidth(2.5 if is_mal else 0.8)
        ax_im.set_xticks([])
        ax_im.set_yticks([])

    fig.suptitle("Personal Skin Map (Ugly Duckling Sign) — 100% Real Dev Pool Patients & Spotlight IP_4689093", fontsize=12.0, fontweight="bold")
    fig.savefig(FIG_DIR / "fig08f_1_real_patient_ugly_duckling.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Multi-ROI Recall@K & Ink/Crease Stress Test
    fig = plt.figure(figsize=(13.6, 5.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1, 1, 1], wspace=0.18)
    ax_m = fig.add_subplot(gs[0, 0])
    m_labels = ["Recall@1\n(Single)", "Recall@3\n(Top-3)", "Recall@4\n(Top-4)", "Blue Ink\nTop-1 Err", "Crease\nTop-1 Err"]
    m_vals = [
        mroi_summary["roi_recall_at_1_pct"],
        mroi_summary["roi_recall_at_3_pct"],
        mroi_summary["roi_recall_at_4_pct"],
        mroi_summary["blue_ink_dot_top1_false_capture_pct"],
        mroi_summary["linear_crease_top1_false_capture_pct"],
    ]
    m_cols = ["#64748B", "#2563EB", "#0F766E", "#DC2626", "#EA580C"]
    bars = ax_m.bar(m_labels, m_vals, color=m_cols, width=0.58)
    ax_m.set_ylim(0, 112)
    ax_m.set_ylabel("Percentage (%)")
    ax_m.set_title("Multi-ROI Recall@K vs\nBlue-Ink & Crease Distractors")
    ax_m.tick_params(axis="x", labelsize=7.5)
    for rect, v in zip(bars, m_vals):
        ax_m.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold")

    for j, (canvas, cands, _) in enumerate(mroi_examples[:3]):
        ax_e = fig.add_subplot(gs[0, j + 1])
        vis = canvas.copy()
        dr = ImageDraw.Draw(vis)
        for c in cands:
            x0, y0, x1, y1 = c["padded_crop_xyxy_orig"]
            dr.rectangle((x0, y0, x1, y1), outline=(16, 185, 129), width=5)
        ax_e.imshow(vis)
        for c in cands:
            x0, y0, _, _ = c["padded_crop_xyxy_orig"]
            ax_e.text(x0 + 6, max(22, y0 + 22), f"#{c['roi_id']}", color="white", fontsize=8.5, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.2", fc="#0F766E", ec="none"))
        ax_e.set_title(f"Example {j+1}: {len(cands)} ROIs\n(Ink & Crease Ignored)", fontsize=8.8)
        ax_e.axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08f_2_multi_roi_recall_and_artifact_stress.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Real High-Res Panoramic Originals — Step-by-Step Pipeline:
    # [1] Оригинал -> [2] Карта аномальности -> [3] Выделение Multi-ROI (#1..#K) -> [4..7] Все приближённые фрагменты
    n_rows = max(1, len(real_wide_examples))
    max_crops = max(1, max((len(x[5]) for x in real_wide_examples), default=1))
    n_cols = 3 + max_crops
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.65 * n_cols, 2.75 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, (img_id, subtitle, rgb, amap, cands, crops) in enumerate(real_wide_examples):
        disp_orig = rgb.resize((640, int(round(640 * rgb.size[1] / rgb.size[0]))), Image.Resampling.BILINEAR)
        dw, dh = disp_orig.size
        sx = dw / float(rgb.size[0])
        sy = dh / float(rgb.size[1])

        # Col 0: Original
        axes[r_idx, 0].imshow(disp_orig)
        axes[r_idx, 0].set_title(f"[1] Оригинал\n{img_id} ({subtitle})", fontsize=7.8, fontweight="bold")
        axes[r_idx, 0].axis("off")

        # Col 1: Anomaly Heatmap overlay
        amap_up = cv2.resize(amap.astype(np.float32), (dw, dh), interpolation=cv2.INTER_CUBIC)
        axes[r_idx, 1].imshow(disp_orig)
        axes[r_idx, 1].imshow(amap_up, cmap="inferno", alpha=0.52, vmin=0.0, vmax=1.0)
        axes[r_idx, 1].set_title("[2] Карта аномальности\n(патчи + 8-напр. контраст)", fontsize=7.8)
        axes[r_idx, 1].axis("off")

        # Col 2: Multi-ROI boxes (#1..#K)
        vis = disp_orig.copy()
        dr = ImageDraw.Draw(vis)
        for c in cands:
            x0, y0, x1, y1 = c["padded_crop_xyxy_orig"]
            dr.rectangle(
                (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)),
                outline=(16, 185, 129),
                width=3,
            )
        axes[r_idx, 2].imshow(vis)
        for c in cands:
            x0, y0, _, _ = c["padded_crop_xyxy_orig"]
            axes[r_idx, 2].text(
                int(x0 * sx) + 4,
                max(16, int(y0 * sy) + 14),
                f"#{c['roi_id']}",
                color="white",
                fontsize=7.8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#0F766E", ec="none"),
            )
        axes[r_idx, 2].set_title(f"[3] Выделение Multi-ROI\n(найдено очагов: {len(cands)})", fontsize=7.8, color="#0F766E", fontweight="bold")
        axes[r_idx, 2].axis("off")

        # Cols 3..3+max_crops-1: All individual zoomed crops
        for k_idx in range(max_crops):
            ax_c = axes[r_idx, 3 + k_idx]
            if k_idx < len(crops):
                c_meta = cands[k_idx]
                ax_c.imshow(crops[k_idx].resize((256, 256), Image.Resampling.BILINEAR))
                ax_c.set_title(
                    f"[4.{k_idx+1}] Очаг #{c_meta['roi_id']}\nзум {c_meta['resolution_gain_factor']}×",
                    fontsize=7.8,
                    color="#0F172A",
                    fontweight="bold",
                )
                for sp in ax_c.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#0F766E")
                    sp.set_linewidth(1.5)
                ax_c.set_xticks([])
                ax_c.set_yticks([])
            else:
                ax_c.axis("off")

    fig.suptitle(
        "Реальные панорамные оригиналы (3264×2448): Оригинал → Карта аномальности → Выделение Multi-ROI → Все приближённые очаги",
        fontsize=11.5,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08f_3_real_wide_multi_roi_gallery.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Adaptive Capture Benchmark
    df_cap = pd.DataFrame(capture_rows)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = np.arange(len(df_cap))
    bw = 0.34
    b1 = ax.bar(x - bw / 2, df_cap["retake_recommended_pct"], width=bw, color="#DC2626", label="Retake Recommended (%)")
    b2 = ax.bar(x + bw / 2, df_cap["any_guidance_tip_pct"], width=bw, color="#2563EB", label="Any Actionable Tip (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_cap["condition"], rotation=12, ha="right", fontsize=8.8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Triggered Rate (%)")
    ax.set_title("Adaptive Capture Advisor: Degradation Detection vs Clean Photo False-Alarm Rate (n=100)")
    ax.legend(frameon=False)
    for rect, v in zip(b1, df_cap["retake_recommended_pct"]):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.0)
    for rect, v in zip(b2, df_cap["any_guidance_tip_pct"]):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08f_4_adaptive_capture_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading Dev Pool 1920D OOF embeddings & running Real-Patient Ugly Duckling Audit...", flush=True)
    df_s, x_1920 = load_dev_1920d_and_oof()
    ud_summary, spotlight = run_real_patient_ugly_duckling(df_s, x_1920)
    print("  Real Mixed Patients:", ud_summary["mixed_benign_and_malignant_patients"], "| AUC:", ud_summary["within_patient_mean_auc"], "| Top1:", ud_summary["top1_malignant_hit_rate_pct"], flush=True)

    print("[2/4] Running Controlled Multi-ROI Top-K + Blue-Ink & Crease Artifact Stress Test...", flush=True)
    mroi_summary, mroi_examples = run_multi_roi_and_artifact_benchmark(df_s)
    print("  Multi-ROI:", mroi_summary, flush=True)

    print("[3/4] Scanning Real High-Res Dev Pool Photos for Multi-ROI Gallery...", flush=True)
    real_wide_examples = collect_real_wide_multi_roi_examples(df_s)
    print("  Found real multi-ROI gallery examples:", len(real_wide_examples), flush=True)

    print("[4/4] Running Adaptive Capture Advisor Degradation Benchmark & Rendering Figures...", flush=True)
    capture_rows = run_adaptive_capture_benchmark(df_s)
    for r in capture_rows:
        print(f"  {r['condition']:30s} | retake={r['retake_recommended_pct']:5.1f}% | any_tip={r['any_guidance_tip_pct']:5.1f}%", flush=True)

    render_figures(ud_summary, spotlight, mroi_summary, mroi_examples, real_wide_examples, capture_rows)

    summary = {
        "real_patient_ugly_duckling": ud_summary,
        "multi_roi_and_artifact_stress": mroi_summary,
        "real_wide_multi_roi_gallery_ids": [
            {"image_id": x[0], "source": x[1], "num_rois": len(x[4])} for x in real_wide_examples
        ],
        "adaptive_capture_benchmark": capture_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary_08f.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== STAGE 3.5d COMPLETE ({time.time() - t0:.1f}s) -> {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
