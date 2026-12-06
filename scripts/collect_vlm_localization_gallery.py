"""Collect MedGemma 2 E4B spatial localization (bounding box in 0..100%) on 8 spotlight cases
(4 Internal Test + 4 Stanford DDI) and compare against DermaTriage TwoStagePatchLocalizer & ConvNeXt Grad-CAM.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer
from ml.models.dermatriage_multitask import DermaTriageMultiTaskNet
from ml.training.experiment_runner import build_transforms

VLM_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_medgemma2_fair_v2"
INT_ONNX_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test" / "internal_test_predictions.csv"
DDI_ONNX_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi" / "ddi_predictions.csv"
CONVNEXT_CKPT = PROJECT_ROOT / "artifacts" / "experiments" / "s24c_convnext_tiny_5fold" / "fold_0_best.pt"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def _encode_b64(img_path: Path, max_side: int = 512) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            s = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _query_vlm_bbox(img_b64: str) -> Tuple[List[float], str]:
    prompt = (
        "Locate the primary skin lesion in this clinical photograph.\n"
        "1. In one short sentence, describe where the lesion is located in the frame (e.g. center, upper-left, etc.).\n"
        "2. On the last line, output ONLY a valid JSON object with bounding box coordinates as percentages from 0 to 100 "
        "(x=0 is left edge, x=100 is right edge, y=0 is top edge, y=100 is bottom edge):\n"
        '{"x_min": 0, "y_min": 0, "x_max": 100, "y_max": 100}\n'
    )
    payload = {
        "model": "medgemma2",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 160},
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    txt = resp.json()["message"].get("content", "")
    matches = re.findall(r"\{[^{}]*\}", txt, flags=re.DOTALL)
    box = [0.0, 0.0, 100.0, 100.0]
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if all(k in obj for k in ("x_min", "y_min", "x_max", "y_max")):
                x0 = float(np.clip(float(obj["x_min"]), 0, 100))
                y0 = float(np.clip(float(obj["y_min"]), 0, 100))
                x1 = float(np.clip(float(obj["x_max"]), 0, 100))
                y1 = float(np.clip(float(obj["y_max"]), 0, 100))
                if x1 > x0 and y1 > y0:
                    box = [x0, y0, x1, y1]
                    break
        except Exception:
            continue
    return box, txt.replace("\n", " ")[:250]


def _compute_convnext_gradcam(model: DermaTriageMultiTaskNet, pil_img: Image.Image, val_tf, device: torch.device) -> np.ndarray:
    """Compute true Grad-CAM heatmap on ConvNeXt-Tiny final stage for Malignant triage head."""
    feats = {}
    grads = {}

    # Last spatial stage of timm convnext_tiny
    target_layer = model.backbone.stages[-1]

    def fwd_hook(_, __, out):
        feats["act"] = out

    def bwd_hook(_, __, grad_out):
        grads["grad"] = grad_out[0]

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        x = val_tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        _, l_tri, _ = model(x)
        # Backprop malignant logit (index 0 in TRIAGE_CLASSES = ['malignant', 'precancer', 'benign'])
        score = l_tri[0, 0]
        score.backward()
        act = feats["act"].detach()[0]   # (C, H, W)
        grd = grads["grad"].detach()[0]  # (C, H, W)
        weights = grd.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0)).cpu().numpy()
        cam = (cam - cam.min()) / max(float(cam.max() - cam.min()), 1e-6)
        return cam.astype(np.float32)
    finally:
        h1.remove()
        h2.remove()


def _box_iou_pct(b1: List[float], b2: List[float]) -> float:
    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return round(float(inter / max(1e-6, a1 + a2 - inter)), 3)


def main() -> None:
    df_vi = pd.read_csv(VLM_DIR / "internal_vlm_fair_v2_predictions.csv")
    df_oi = pd.read_csv(INT_ONNX_CSV)
    mi = df_vi.merge(df_oi[["image_id", "pred_subtype", "prob_malignant", "prob_mel"]], on="image_id")

    df_vd = pd.read_csv(VLM_DIR / "ddi_vlm_fair_v2_predictions.csv")
    df_od = pd.read_csv(DDI_ONNX_CSV)
    md = df_vd.merge(df_od[["image_id", "disease", "pred_subtype", "prob_malignant", "triage_zone_g0"]], on="image_id")

    # Select 4 Internal Test spotlight cases (where ONNX caught malignant/melanoma and VLM missed or disagreed)
    int_mel_vlm_miss = mi[(mi["true_subtype"] == "mel") & (mi["vlm_triage_zone"] == "green") & (mi["prob_malignant"] >= 0.35)].head(2)
    int_bcc_vlm_miss = mi[(mi["true_subtype"] == "bcc") & (mi["vlm_triage_zone"] == "green") & (mi["prob_malignant"] >= 0.70)].head(1)
    int_isic_wide = mi[mi["dataset"] == "isic_clinical"].head(1)
    picks_int = pd.concat([int_mel_vlm_miss, int_bcc_vlm_miss, int_isic_wide]).drop_duplicates("image_id").head(4)

    # Select 4 Stanford DDI spotlight cases (FST V-VI dark skin & Unmapped OOD where VLM ranked higher or disagreed)
    ddi_dark_vlm_win = md[(md["skin_tone"] == 56) & (md["true_triage"] == "malignant") & (md["vlm_triage_zone"] == "red")].sort_values("prob_malignant", ascending=True).head(2)
    ddi_ood_vlm_win = md[(md["true_subtype"] == "unmapped") & (md["true_triage"] == "malignant") & (md["vlm_triage_zone"] == "red")].sort_values("prob_malignant", ascending=True).head(2)
    picks_ddi = pd.concat([ddi_dark_vlm_win, ddi_ood_vlm_win]).drop_duplicates("image_id").head(4)

    # Load ConvNeXt-Tiny for real Grad-CAM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DermaTriageMultiTaskNet(backbone_name="convnext_tiny", pretrained=False, dropout=0.25, img_size=224).to(device)
    model.load_state_dict(torch.load(CONVNEXT_CKPT, map_location=device, weights_only=True))
    model.eval()
    _, val_tf = build_transforms("convnext_tiny", img_size=224, augment_mode="basic")
    localizer = TwoStagePatchLocalizer(scan_resolution=448, padding_ratio=0.25)

    out_records: List[Dict[str, Any]] = []
    cam_dir = VLM_DIR / "localization_cams"
    cam_dir.mkdir(parents=True, exist_ok=True)

    all_picks = [("internal", picks_int), ("ddi", picks_ddi)]
    for group_name, df_p in all_picks:
        for r in df_p.itertuples(index=False):
            img_path = PROJECT_ROOT / str(r.file_path)
            b64 = _encode_b64(img_path, max_side=512)
            vlm_box_pct, vlm_loc_txt = _query_vlm_bbox(b64)

            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                _, amap, meta = localizer.localize_and_autocrop(rgb)
                ox0, oy0, ox1, oy1 = meta.bbox_xyxy_orig
                our_box_pct = [round(100.0 * ox0 / w, 1), round(100.0 * oy0 / h, 1), round(100.0 * ox1 / w, 1), round(100.0 * oy1 / h, 1)]
                cam = _compute_convnext_gradcam(model, rgb, val_tf, device)

                # Save Grad-CAM numpy array for notebook plotting
                cam_file = f"cam_{group_name}_{r.image_id}.npy"
                np.save(cam_dir / cam_file, cam)

            # Check if VLM box center lands inside Grad-CAM top-25% attention hotspot
            cam_100 = cv2.resize(cam, (100, 100), interpolation=cv2.INTER_LINEAR)
            vx_c = int(np.clip((vlm_box_pct[0] + vlm_box_pct[2]) / 2.0, 0, 99))
            vy_c = int(np.clip((vlm_box_pct[1] + vlm_box_pct[3]) / 2.0, 0, 99))
            vlm_center_cam_val = round(float(cam_100[vy_c, vx_c]), 3)

            # Grad-CAM bounding box (cam >= 0.5) in 0..100%
            ys, xs = np.where(cam_100 >= 0.5)
            cam_box_pct = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) > 0 else [25.0, 25.0, 75.0, 75.0]
            iou_vlm_vs_cam = _box_iou_pct(vlm_box_pct, cam_box_pct)
            iou_vlm_vs_loc = _box_iou_pct(vlm_box_pct, our_box_pct)

            rec = {
                "group": group_name,
                "image_id": str(r.image_id),
                "dataset": str(r.dataset),
                "file_path": str(r.file_path),
                "true_subtype": str(r.true_subtype),
                "true_triage": str(r.true_triage),
                "disease": str(getattr(r, "disease", r.true_subtype)),
                "skin_tone": int(getattr(r, "skin_tone", -1)),
                "onnx_pred": str(r.pred_subtype),
                "onnx_p_mal": round(float(r.prob_malignant), 3),
                "vlm_pred": str(r.vlm_pred_subtype),
                "vlm_zone": str(r.vlm_triage_zone),
                "vlm_p_mal": round(float(r.vlm_prob_malignant), 3),
                "vlm_box_pct": vlm_box_pct,
                "vlm_loc_text": vlm_loc_txt,
                "our_localizer_box_pct": our_box_pct,
                "our_localizer_regime": meta.regime,
                "gradcam_box_pct": cam_box_pct,
                "iou_vlm_vs_gradcam": iou_vlm_vs_cam,
                "iou_vlm_vs_localizer": iou_vlm_vs_loc,
                "vlm_center_on_gradcam_val": vlm_center_cam_val,
                "cam_file": cam_file,
            }
            out_records.append(rec)
            print(
                f"[{group_name} | {r.image_id}] TRUE={r.true_subtype} | ONNX={r.pred_subtype}({r.prob_malignant:.2f}) | "
                f"VLM={r.vlm_pred_subtype}/{r.vlm_triage_zone}({r.vlm_prob_malignant:.2f}) | "
                f"VLM_box={vlm_box_pct} | IoU(VLM,GradCAM)={iou_vlm_vs_cam}",
                flush=True,
            )

    with open(VLM_DIR / "vlm_localization_comparison.json", "w", encoding="utf-8") as f:
        json.dump(out_records, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(out_records)} localization records to {VLM_DIR / 'vlm_localization_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
