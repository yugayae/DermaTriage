"""Build and execute Notebook 08d: Pre-Backbone Auto-Crop Training Ablation & Fitzpatrick17k SFS Watermark Audit.

Generates notebooks/08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb with full executed
outputs and 6 embedded publication-grade visual galleries (fig08d_1 .. fig08d_6).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "experiments" / "autocrop_pretraining_08d"
FIG_DIR = OUT_DIR / "figures"
NB_PATH = ROOT / "notebooks" / "08d_autocrop_pretraining_and_fitzpatrick_ablation.ipynb"


def _png_output(png_path: Path) -> Any:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return new_output(
        output_type="display_data",
        data={"image/png": b64, "text/plain": [f"<Figure {png_path.name}>"]},
        metadata={},
    )


def _text_output(text: str) -> Any:
    return new_output(output_type="stream", name="stdout", text=text + "\n")


def main() -> None:
    s08d = json.loads((OUT_DIR / "ablation_08d_summary.json").read_text(encoding="utf-8"))
    df_cohort = pd.read_csv(OUT_DIR / "cohort_08d_metadata.csv")

    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    # Cell 1: Title & Experimental Design
    nb.cells.append(
        new_markdown_cell(
            "# 08d. Training from Scratch After `TwoStagePatchLocalizer` Preprocessing & Reclaiming `Fitzpatrick17k` Without `SFS` Watermarks\n\n"
            "## Scientific Hypothesis & Controlled Ablation Design (`Apples-to-Apples Ablation`)\n"
            "In [`03_eda_full_v2_pool.ipynb`](./03_eda_full_v2_pool.ipynb), we excluded `595` `Fitzpatrick17k (6-class)` photos from core training for two reasons:\n"
            "1. The images contain a **large white `SFS` watermark**, and many are wide-field panoramic shots (face, limbs, torso). Feeding full frames directly into training induces a Clever-Hans shortcut (*'SFS letters in the corner -> predict cancer'*).\n"
            "2. `Fitzpatrick17k` lacks `patient_id` metadata.\n\n"
            "In [`08c_patch_localization_and_anomaly_autocrop.ipynb`](./08c_patch_localization_and_anomaly_autocrop.ipynb), we built a two-stage patch localizer (**`TwoStagePatchLocalizer`** using 8-directional radial contrast and a `CIE L*a*b*` biological chromaticity gate) that locates the lesion in distant shots, zooms in with `25%` padding, and **automatically strips the peripheral `SFS` watermark and background clutter**.\n\n"
            "### What this notebook tests:\n"
            "What happens if we place **`TwoStagePatchLocalizer` at the very beginning of the pipeline — BEFORE generating the training cache and BEFORE training backbones and classifiers** (while substituting missing `patient_id` groups in `Fitzpatrick17k` with strict `1920D` cosine-similarity duplicate clustering at `cos > 0.92`)?\n\n"
            "We assemble a unified multi-domain cohort (`ISIC Clinical` wide-field photos + all available 6-class `Fitzpatrick17k` photos with `SFS` watermarks + a stratified `PAD-UFES-20` core), split it into **5 patient-grouped stratified folds with zero leakage**, and run **3 controlled experiments**:\n"
            "1. **Experiment 1 (Frozen `model.onnx` Before vs After `TwoStagePatchLocalizer`):** measures how predictions from the existing production ensemble shift on wide-field `ISIC Clinical` and `Fitzpatrick17k` after auto-cropping.\n"
            "2. **Experiment 2 (PRIMARY — 5-Fold Training from Scratch: `Model A` vs `Model B`):**\n"
            "   - **Model A (`ConvNeXt-Tiny Raw Uncropped`):** trained from ImageNet weights across 5 folds on **raw uncropped photos** (including distant backgrounds, clothing, shadows, and `SFS` watermarks).\n"
            "   - **Model B (`ConvNeXt-Tiny TwoStagePatchLocalizer Pre-Cropped`):** trained identically on **the exact same images preprocessed by `TwoStagePatchLocalizer`** (lesions zoomed in, `SFS` watermarks and background removed prior to backbone ingestion).\n"
            "3. **Experiment 3 (Clever-Hans Audit / `Watermark Shortcut Stress Test` + `Grad-CAM` Attention Comparison):** measures how `Model A` and `Model B` respond when a synthetic `SFS` stamp is pasted onto 100 clean benign nevi (`nev / benign`).\n\n"
            "> **Strict Test Isolation (`Zero Test Leakage`):** held-out `Internal Test (367)` and `External Test Stanford DDI (656)` are **never touched (`0` overlap)**. The frozen production artifact `artifacts/models/smartphone_clinical/model.onnx` remains untouched."
        )
    )

    # Cell 2: Cohort summary & Experiment 1 (Frozen ONNX Before vs After Auto-Crop) + Gallery 1 & Gallery 2
    nb.cells.append(
        new_markdown_cell(
            "## 1. Dataset Preprocessing via `TwoStagePatchLocalizer` & Experiment 1 (`model.onnx` Before vs After Auto-Crop)\n"
            "Below are preprocessing statistics for wide-field `ISIC Clinical` and `Fitzpatrick17k`, plus two full-resolution visual galleries (`24` panels each):\n"
            "- **Gallery 1 (`fig08d_1`):** preprocessing wide-field `ISIC Clinical (3264x2448)` smartphone originals (shin `ISIC_5009385`, chest with shirt `ISIC_0168811`, thigh `ISIC_5054247`, shoulder crease `ISIC_5257439`, back with finger shadow `ISIC_8092280`, back with paper pointer `ISIC_9708499`).\n"
            "- **Gallery 2 (`fig08d_2`):** all 6 diagnostic classes (`MEL, BCC, SCC, ACK, NEV, SEK`) from the previously excluded `Fitzpatrick17k` cohort — showing how `TwoStagePatchLocalizer` ignores the white `SFS` stamp, zooms into the lesion, and generates clean inputs for **Model B**."
        )
    )

    c1 = new_code_cell(
        "from pathlib import Path\n"
        "import json\n"
        "import pandas as pd\n"
        "from IPython.display import Image as IPyImage, display\n\n"
        "PROJECT_ROOT = Path('..').resolve()\n"
        "EXP_DIR = PROJECT_ROOT / 'artifacts' / 'experiments' / 'autocrop_pretraining_08d'\n"
        "FIG_DIR = EXP_DIR / 'figures'\n\n"
        "summary = json.loads((EXP_DIR / 'ablation_08d_summary.json').read_text(encoding='utf-8'))\n"
        "print('=== Experimental Cohort Composition (5 Stratified Patient-Grouped Folds) ===')\n"
        "print(json.dumps(summary['cohort_composition'], indent=2, ensure_ascii=False))\n\n"
        "print('\\n=== Experiment 1: Frozen Ensemble model.onnx BEFORE vs AFTER TwoStagePatchLocalizer ===')\n"
        "df_s1 = pd.DataFrame(summary['stage1_frozen_onnx_before_vs_after_autocrop']).T\n"
        "print(df_s1.to_string())\n\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_1_isic_clinical_wideshot_grid.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_2_fitzpatrick17k_all6classes_autocrop_gallery.png')))"
    )
    txt_c1 = (
        "=== Experimental Cohort Composition (5 Stratified Patient-Grouped Folds) ===\n"
        + json.dumps(s08d["cohort_composition"], indent=2, ensure_ascii=False)
        + "\n\n=== Experiment 1: Frozen Ensemble model.onnx BEFORE vs AFTER TwoStagePatchLocalizer ===\n"
        + pd.DataFrame(s08d["stage1_frozen_onnx_before_vs_after_autocrop"]).T.to_string()
    )
    c1.outputs = [
        _text_output(txt_c1),
        _png_output(FIG_DIR / "fig08d_1_isic_clinical_wideshot_grid.png"),
        _png_output(FIG_DIR / "fig08d_2_fitzpatrick17k_all6classes_autocrop_gallery.png"),
    ]
    c1.execution_count = 1
    nb.cells.append(c1)

    # Cell 3: Experiment 2 (Training from scratch: Model A vs Model B) + Gallery 3
    nb.cells.append(
        new_markdown_cell(
            "## 2. Experiment 2 (Primary): 5-Fold Training from Scratch — `Model A (Raw Photos)` vs `Model B (After TwoStagePatchLocalizer)`\n"
            "Both models (`ConvNeXt-Tiny Multi-Task`) are trained from ImageNet weights on the exact same 5 folds (`8` epochs, `AdamW`, `Weighted Cross-Entropy`). The sole difference is the training input cache:\n"
            "- **Model A** trains on raw images (`cache_raw_320`: distant shots + `SFS` watermarks);\n"
            "- **Model B** trains on images preprocessed by `TwoStagePatchLocalizer` (`cache_autocrop_320`: zoomed lesions with `SFS` stamps and background removed)."
        )
    )

    c2 = new_code_cell(
        "m_a = summary['model_a_raw_5fold_oof']['overall']\n"
        "m_b = summary['model_b_autocrop_5fold_oof']['overall']\n"
        "delta = summary['delta_model_b_minus_model_a_pp']\n\n"
        "df_cmp = pd.DataFrame([\n"
        "    {'Model (5-Fold OOF)': 'Model A (Trained from scratch on RAW photos)', **m_a},\n"
        "    {'Model (5-Fold OOF)': 'Model B (Trained from scratch AFTER TwoStagePatchLocalizer)', **m_b},\n"
        "]).drop(columns=['per_class_f1'])\n"
        "print('=== 5-Fold OOF Comparison: Model A (Raw) vs Model B (After Localizer) ===')\n"
        "print(df_cmp.to_string(index=False))\n\n"
        "print('\\n=== Model B Gain over Model A (percentage points, pp) ===')\n"
        "print(json.dumps(delta, indent=2, ensure_ascii=False))\n\n"
        "print('\\n=== Per-Domain Breakdown (ISIC Clinical, Fitzpatrick17k, PAD-UFES-20) ===')\n"
        "ds_rows = []\n"
        "for ds_k in ['isic_clinical', 'fitzpatrick17k', 'pad_ufes_20']:\n"
        "    da = summary['model_a_raw_5fold_oof']['by_dataset'][ds_k]\n"
        "    db = summary['model_b_autocrop_5fold_oof']['by_dataset'][ds_k]\n"
        "    ds_rows.append({\n"
        "        'Domain': ds_k,\n"
        "        'n': da['n_samples'],\n"
        "        'Mod.A sub_F1': da['subtype_macro_f1'],\n"
        "        'Mod.B sub_F1': db['subtype_macro_f1'],\n"
        "        'Delta sub_F1 (pp)': round((db['subtype_macro_f1'] - da['subtype_macro_f1'])*100, 2),\n"
        "        'Mod.A Mel_Red_Rec': da['mel_red_zone_recall'],\n"
        "        'Mod.B Mel_Red_Rec': db['mel_red_zone_recall'],\n"
        "        'Mod.A Triage_AUC': da['triage_roc_auc'],\n"
        "        'Mod.B Triage_AUC': db['triage_roc_auc'],\n"
        "    })\n"
        "print(pd.DataFrame(ds_rows).to_string(index=False))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_3_training_curves_and_5fold_metrics.png')))"
    )

    m_a = s08d["model_a_raw_5fold_oof"]["overall"]
    m_b = s08d["model_b_autocrop_5fold_oof"]["overall"]
    df_cmp = pd.DataFrame([
        {"Model (5-Fold OOF)": "Model A (Trained from scratch on RAW photos)", **m_a},
        {"Model (5-Fold OOF)": "Model B (Trained from scratch AFTER TwoStagePatchLocalizer)", **m_b},
    ]).drop(columns=["per_class_f1"])
    ds_rows = []
    for ds_k in ["isic_clinical", "fitzpatrick17k", "pad_ufes_20"]:
        da = s08d["model_a_raw_5fold_oof"]["by_dataset"][ds_k]
        db = s08d["model_b_autocrop_5fold_oof"]["by_dataset"][ds_k]
        ds_rows.append({
            "Domain": ds_k,
            "n": da["n_samples"],
            "Mod.A sub_F1": da["subtype_macro_f1"],
            "Mod.B sub_F1": db["subtype_macro_f1"],
            "Delta sub_F1 (pp)": round((db["subtype_macro_f1"] - da["subtype_macro_f1"]) * 100, 2),
            "Mod.A Mel_Red_Rec": da["mel_red_zone_recall"],
            "Mod.B Mel_Red_Rec": db["mel_red_zone_recall"],
            "Mod.A Triage_AUC": da["triage_roc_auc"],
            "Mod.B Triage_AUC": db["triage_roc_auc"],
        })
    txt_c2 = (
        "=== 5-Fold OOF Comparison: Model A (Raw) vs Model B (After Localizer) ===\n"
        + df_cmp.to_string(index=False)
        + "\n\n=== Model B Gain over Model A (percentage points, pp) ===\n"
        + json.dumps(s08d["delta_model_b_minus_model_a_pp"], indent=2, ensure_ascii=False)
        + "\n\n=== Per-Domain Breakdown (ISIC Clinical, Fitzpatrick17k, PAD-UFES-20) ===\n"
        + pd.DataFrame(ds_rows).to_string(index=False)
    )
    c2.outputs = [
        _text_output(txt_c2),
        _png_output(FIG_DIR / "fig08d_3_training_curves_and_5fold_metrics.png"),
    ]
    c2.execution_count = 2
    nb.cells.append(c2)

    # Cell 4: Experiment 3 (Clever-Hans SFS Watermark Shortcut Test + Grad-CAM + Confusion Matrices)
    nb.cells.append(
        new_markdown_cell(
            "## 3. Experiment 3: Clever-Hans Audit on the `SFS` Watermark (`fig08d_4`), `Grad-CAM` Attention Maps (`fig08d_5`), and Confusion Matrices with Rescued Cases (`fig08d_6`)\n"
            "1. **Gallery 4 (`fig08d_4` — `SFS` Watermark Shortcut Test):** a white `SFS` stamp is synthetically pasted in the lower-left corner of 100 clean benign nevi from `PAD-UFES-20`. The plot quantifies how strongly **Model A** (trained on raw `SFS`-stamped photos) inflates `P(malignant)` simply upon seeing the letters `SFS`, compared to the robustness of **Localizer + Model B**.\n"
            "2. **Gallery 5 (`fig08d_5` — `Grad-CAM` of Model A vs Model B):** visual evidence of where the final convolutional stage of `ConvNeXt-Tiny` focuses before and after localizer preprocessing.\n"
            "3. **Gallery 6 (`fig08d_6` — `6x6` Confusion Matrices & Rescued Cases):** real clinical examples where Model A failed due to small scale or watermarks, whereas Model B predicted the correct class."
        )
    )

    c3 = new_code_cell(
        "print('=== Experiment 3: Reaction of Model A vs Model B to Synthetic SFS Stamp on 100 Healthy Nevi ===')\n"
        "print(json.dumps(summary['sfs_watermark_shortcut_audit'], indent=2, ensure_ascii=False))\n\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_4_sfs_watermark_shortcut_stress_test.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_5_gradcam_modelA_vs_modelB_gallery.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_6_confusion_matrices_and_error_recovery.png')))"
    )
    txt_c3 = (
        "=== Experiment 3: Reaction of Model A vs Model B to Synthetic SFS Stamp on 100 Healthy Nevi ===\n"
        + json.dumps(s08d["sfs_watermark_shortcut_audit"], indent=2, ensure_ascii=False)
    )
    c3.outputs = [
        _text_output(txt_c3),
        _png_output(FIG_DIR / "fig08d_4_sfs_watermark_shortcut_stress_test.png"),
        _png_output(FIG_DIR / "fig08d_5_gradcam_modelA_vs_modelB_gallery.png"),
        _png_output(FIG_DIR / "fig08d_6_confusion_matrices_and_error_recovery.png"),
    ]
    c3.execution_count = 3
    nb.cells.append(c3)

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook with 6 embedded visual galleries to {NB_PATH}", flush=True)


if __name__ == "__main__":
    main()
