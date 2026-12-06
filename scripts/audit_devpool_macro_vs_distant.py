"""Scan all 6,924 Dev Pool originals with the fixed TwoStagePatchLocalizer (macro vs distant)
and generate visual audit galleries (no retraining).
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.anomaly.patch_localizer import TwoStagePatchLocalizer

SPLITS_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
OUT_DIR = PROJECT_ROOT / "artifacts" / "experiments" / "s35g_autocrop_vs_mixed_summary"


def _scan_one(task: Tuple[str, str, str, str, str, int]) -> Dict[str, Any]:
    image_id, file_path_str, dataset, subtype, triage_3class, fold = task
    localizer = TwoStagePatchLocalizer(scan_resolution=448, padding_ratio=0.25)
    with Image.open(PROJECT_ROOT / file_path_str) as im:
        rgb = im.convert("RGB")
        _, _, meta = localizer.localize_and_autocrop(rgb)
    row = meta.to_dict()
    row.update({
        "image_id": image_id,
        "file_path": file_path_str,
        "dataset": dataset,
        "subtype": subtype,
        "triage_3class": triage_3class,
        "fold": int(fold),
    })
    return row


def _make_distant_gallery(df: pd.DataFrame, out_path: Path) -> None:
    """Render 8 distant_auto_cropped examples: Raw + green crop box (top) vs Auto-Crop (bottom)."""
    dist_df = df[df["regime"] == "distant_auto_cropped"].copy()
    if len(dist_df) == 0:
        return

    picks = []
    for ds in ["isic_clinical", "pad_ufes_20", "isic_milk", "mednode"]:
        sub = dist_df[dist_df["dataset"] == ds].sort_values("resolution_gain_factor", ascending=False)
        if len(sub) > 0:
            # Pick up to 2 representative examples per dataset (high zoom & median zoom)
            idxs = [0, len(sub) // 2] if len(sub) >= 2 else [0]
            for idx in idxs:
                picks.append(sub.iloc[idx])
    picks = picks[:8]
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, r in enumerate(picks):
        with Image.open(PROJECT_ROOT / r["file_path"]) as im:
            rgb = im.convert("RGB")
            px0, py0, px1, py1 = r["padded_crop_xyxy_orig"]
            crop = rgb.crop((px0, py0, px1, py1))

            axes[0, i].imshow(rgb)
            rect = patches.Rectangle(
                (px0, py0), px1 - px0, py1 - py0,
                linewidth=2.0, edgecolor="#00ff66", facecolor="none",
            )
            axes[0, i].add_patch(rect)
            axes[0, i].set_title(
                f"{r['dataset']}\n{r['image_id']} ({r['subtype']})\narea={r['lesion_area_ratio']:.3f}",
                fontsize=8, fontweight="bold",
            )
            axes[0, i].axis("off")

            axes[1, i].imshow(crop)
            axes[1, i].set_title(f"Auto-Crop ({r['resolution_gain_factor']:.2f}x)", fontsize=8)
            axes[1, i].axis("off")

    plt.suptitle("Визуальный аудит (v2): кадры, признанные ДАЛЬНИМИ (distant_auto_cropped)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _make_macro_gallery(df: pd.DataFrame, out_path: Path) -> None:
    """Render 8 macro_already_centered examples kept untouched."""
    mac_df = df[df["regime"] == "macro_already_centered"].copy()
    if len(mac_df) == 0:
        return

    picks = []
    for ds in ["pad_ufes_20", "mednode", "isic_milk", "isic_clinical"]:
        sub = mac_df[mac_df["dataset"] == ds]
        if len(sub) > 0:
            samp = sub.sample(min(2, len(sub)), random_state=42)
            for _, row in samp.iterrows():
                picks.append(row)
    picks = picks[:8]
    n = len(picks)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.1))
    if n == 1:
        axes = [axes]

    for i, r in enumerate(picks):
        with Image.open(PROJECT_ROOT / r["file_path"]) as im:
            rgb = im.convert("RGB")
            axes[i].imshow(rgb)
            axes[i].set_title(
                f"{r['dataset']}\n{r['image_id']} ({r['subtype']})\narea={r['lesion_area_ratio']:.2f} (Raw)",
                fontsize=8, fontweight="bold",
            )
            axes[i].axis("off")

    plt.suptitle("Визуальный аудит (v2): МАКРО-кадры, оставленные без обрезки (macro_already_centered)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_splits = pd.read_csv(SPLITS_CSV)
    tasks = [
        (str(r.image_id), str(r.file_path), str(r.dataset), str(r.subtype), str(r.triage_3class), int(r.fold))
        for r in df_splits.itertuples(index=False)
    ]

    print(f"[Audit v2] Scanning {len(tasks)} Dev Pool originals with fixed macro/distant detector (workers=6)...", flush=True)
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_scan_one, t) for t in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 1000 == 0 or done == len(tasks):
                el = time.time() - t0
                rate = done / max(el, 1e-3)
                eta = (len(tasks) - done) / max(rate, 1e-3)
                print(f"[Audit v2] {done}/{len(tasks)} ({100.0*done/len(tasks):.1f}%) | {rate:.1f} img/s | ETA {eta/60:.1f}m", flush=True)

    df_res = pd.DataFrame(rows)
    out_csv = OUT_DIR / "devpool_macro_vs_distant_audit_v2.csv"
    df_res.to_csv(out_csv, index=False)

    # Summary breakdown
    print("\n=== REGIME COUNTS (ALL DEV POOL n=6,924) ===", flush=True)
    vc = df_res["regime"].value_counts()
    for k, v in vc.items():
        print(f"  {k:24s}: {v:5d} ({100.0*v/len(df_res):.2f}%)", flush=True)

    print("\n=== BY DATASET ===", flush=True)
    ct = pd.crosstab(df_res["dataset"], df_res["regime"], margins=True)
    ct_pct = pd.crosstab(df_res["dataset"], df_res["regime"], normalize="index") * 100.0
    print(ct.to_string(), flush=True)
    print("\nPercentages (%):", flush=True)
    print(ct_pct.round(2).to_string(), flush=True)

    _make_distant_gallery(df_res, OUT_DIR / "audit_v2_distant_samples.png")
    _make_macro_gallery(df_res, OUT_DIR / "audit_v2_macro_samples.png")

    summary = {
        "n_total": int(len(df_res)),
        "regime_counts": {str(k): int(v) for k, v in vc.items()},
        "by_dataset_counts": {
            str(ds): {str(k): int(v) for k, v in grp["regime"].value_counts().items()}
            for ds, grp in df_res.groupby("dataset")
        },
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(OUT_DIR / "audit_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Audit v2] Saved CSV, JSON, and visual galleries in {OUT_DIR} ({summary['elapsed_min']} min).", flush=True)


if __name__ == "__main__":
    main()
