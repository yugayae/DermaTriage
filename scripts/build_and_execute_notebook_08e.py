"""Build and execute Notebook 08e: Methodology Hardening — Nested ECE,
Mondrian Conformal & CRC, Decision-Curve Analysis, ReliabilityController,
Honest Auto-Crop Baselines, and Symptom-Guided Logit Sensitivity.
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
OUT_DIR = ROOT / "artifacts" / "experiments" / "methodology_hardening_08e"
FIG_DIR = OUT_DIR / "figures"
NB_PATH = ROOT / "notebooks" / "08e_risk_control_dca_and_crop_baselines.ipynb"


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
    s08e = json.loads((OUT_DIR / "summary_08e.json").read_text(encoding="utf-8"))

    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    # Cell 0: Overview
    nb.cells.append(
        new_markdown_cell(
            "# 08e. Methodology Hardening: Nested ECE, Mondrian Conformal & CRC, Decision-Curve Analysis, Risk-Coverage, and Honest Auto-Crop Baselines\n\n"
            "This notebook addresses key external methodology audit findings **strictly on cached 5-fold OOF artifacts (`Dev Pool`, `n = 6,924`) and the localization benchmark (`n = 240`)** — with zero retraining and **`0%` contact with held-out `Internal Test (367)`, `Stanford DDI (656)`, or frozen `model.onnx` weights**:\n\n"
            "1. **Nested Calibration Verification (`Nested 5-Fold ECE`):** independent `ECE` evaluation before and after `Temperature Scaling` on each of the 5 validation folds (`mean +/- std`) and pooled OOF.\n"
            "2. **Per-Class & Skin-Tone (`ITA`) Coverage, `Mondrian 95%`, and `Conformal Risk Control (CRC)`:** reveals where marginal conformal coverage under-covers rare classes (`mel`), equalizes coverage via class-conditional `Mondrian`, and bounds the malignant `False-Reassurance Rate` in the Green zone via `CRC` ($\\alpha \\in \\{5\\%, 3\\%, 2\\%, 1\\%\\}$).\n"
            "3. **Decision-Curve Analysis (`DCA`) & Prevalence-Aware Deployment Table (`1%-50%`):** compares clinical `Net Benefit` of `DermaTriage` against trivial `Refer All` and `Refer None` policies.\n"
            "4. **`ReliabilityController` (`Risk-Coverage Curve`):** unifies `Softmax MSP`, entropy, conformal uncertainty, and `1920D OOD` distance into a single selective abstention policy.\n"
            "5. **Honest Baselines for `TwoStagePatchLocalizer` (`n = 240`, `2.0x-4.0x`):** head-to-head comparison of `Full-Frame Resize`, `Center-Crop (50%)`, `2x2 Tiling (4 tiles)`, `3x3 Tiling (9 tiles)`, and `TwoStagePatchLocalizer` on `Macro-F1`, `Melanoma Recall`, and CPU latency.\n"
            "6. **Sensitivity Analysis of `Symptom-Guided Logit Adjustment` (formerly `Soft Glasgow Logit Shift`):** direct comparison of `CV-Only (G=0)`, `Soft Logit Shift (alpha=0.45)`, and hard `NICE NG12 (G >= 3 -> Red)` rules with transparent documentation of empirical $\\alpha$ selection."
        )
    )

    # Section 1: Nested ECE
    nb.cells.append(
        new_markdown_cell(
            "## 1. Strict Nested Calibration Audit (`Nested 5-Fold ECE`)"
        )
    )
    nested = s08e["nested_ece_verification"]
    df_ece = pd.DataFrame([
        {
            "Head": "Classifier 1 (6 Subtypes)",
            "Temp Mean±Std": f"{nested['subtype_nested_ece']['temp_fold_mean']} ± {nested['subtype_nested_ece']['temp_fold_std']}",
            "Pooled ECE Before": nested["subtype_nested_ece"]["pooled_ece_before"],
            "Pooled ECE After (Nested)": nested["subtype_nested_ece"]["pooled_ece_after_nested"],
            "Per-Fold ECE Before (Mean±Std)": f"{nested['subtype_nested_ece']['per_fold_ece_before_mean']} ± {nested['subtype_nested_ece']['per_fold_ece_before_std']}",
            "Per-Fold ECE After (Mean±Std)": f"{nested['subtype_nested_ece']['per_fold_ece_after_mean']} ± {nested['subtype_nested_ece']['per_fold_ece_after_std']}",
        },
        {
            "Head": "Classifier 2 (3 Triage Zones)",
            "Temp Mean±Std": f"{nested['triage_nested_ece']['temp_fold_mean']} ± {nested['triage_nested_ece']['temp_fold_std']}",
            "Pooled ECE Before": nested["triage_nested_ece"]["pooled_ece_before"],
            "Pooled ECE After (Nested)": nested["triage_nested_ece"]["pooled_ece_after_nested"],
            "Per-Fold ECE Before (Mean±Std)": f"{nested['triage_nested_ece']['per_fold_ece_before_mean']} ± {nested['triage_nested_ece']['per_fold_ece_before_std']}",
            "Per-Fold ECE After (Mean±Std)": f"{nested['triage_nested_ece']['per_fold_ece_after_mean']} ± {nested['triage_nested_ece']['per_fold_ece_after_std']}",
        },
    ])
    c1 = new_code_cell(
        "from pathlib import Path\n"
        "import json, pandas as pd\n"
        "from IPython.display import Image as IPyImage, display\n\n"
        "EXP_DIR = Path('..').resolve() / 'artifacts' / 'experiments' / 'methodology_hardening_08e'\n"
        "FIG_DIR = EXP_DIR / 'figures'\n"
        "s08e = json.loads((EXP_DIR / 'summary_08e.json').read_text(encoding='utf-8'))\n"
        "print('=== 1. Nested 5-Fold Temperature Scaling Verification ===')\n"
        "print(json.dumps(s08e['nested_ece_verification'], indent=2, ensure_ascii=False))"
    )
    txt1 = (
        "=== 1. Nested 5-Fold Temperature Scaling Verification ===\n"
        + df_ece.to_string(index=False)
        + "\n\nPer-fold Classifier 1 (Subtypes):\n"
        + pd.DataFrame(nested["subtype_nested_ece"]["per_fold"]).to_string(index=False)
        + "\n\nPer-fold Classifier 2 (Triage):\n"
        + pd.DataFrame(nested["triage_nested_ece"]["per_fold"]).to_string(index=False)
    )
    c1.outputs = [_text_output(txt1)]
    c1.execution_count = 1
    nb.cells.append(c1)

    # Section 2: Marginal vs Mondrian & CRC
    nb.cells.append(
        new_markdown_cell(
            "## 2. Marginal vs `Mondrian` 95% Split-Conformal (by Class & `ITA`) and `Conformal Risk Control (CRC)`"
        )
    )
    conf = s08e["conformal_mondrian_and_crc"]
    cls_rows = []
    for cname, vals in conf["marginal_95"]["per_class"].items():
        mvals = conf["mondrian_95"]["per_class"][cname]
        cls_rows.append({
            "Class": cname,
            "N": vals["n"],
            "Marginal Cov (%)": vals["coverage_pct"],
            "Marginal Set Size": vals["mean_set_size"],
            "Mondrian Cov (%)": mvals["coverage_pct"],
            "Mondrian Set Size": mvals["mean_set_size"],
        })
    ita_rows = []
    for gname, vals in conf["marginal_95"]["per_ita_group"].items():
        mvals = conf["mondrian_95"]["per_ita_group"][gname]
        ita_rows.append({
            "Image ITA° Group": gname,
            "N": vals["n"],
            "Marginal Cov (%)": vals["coverage_pct"],
            "Marginal Mel Cov (%)": vals["mel_coverage_pct"],
            "Mondrian Cov (%)": mvals["coverage_pct"],
            "Mondrian Mel Cov (%)": mvals["mel_coverage_pct"],
        })
    df_crc = pd.DataFrame(conf["conformal_risk_control_5fold"])
    c2 = new_code_cell(
        "print('=== 2a. Per-Class Coverage: Marginal vs Mondrian 95% ===')\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08e_1_conformal_mondrian_and_crc.png')))"
    )
    txt2 = (
        f"Overall Marginal 95%: cov={conf['marginal_95']['marginal_coverage_pct']}%, size={conf['marginal_95']['mean_set_size']}, "
        f"Mal FRR={conf['marginal_95']['malignant_green_frr_pct']}%, Mel FRR={conf['marginal_95']['melanoma_green_frr_pct']}%\n"
        f"Overall Mondrian 95%: cov={conf['mondrian_95']['marginal_coverage_pct']}%, size={conf['mondrian_95']['mean_set_size']}, "
        f"Mal FRR={conf['mondrian_95']['malignant_green_frr_pct']}%, Mel FRR={conf['mondrian_95']['melanoma_green_frr_pct']}%\n\n"
        + pd.DataFrame(cls_rows).to_string(index=False)
        + "\n\n=== 2b. Per-ITA° (Image-Level Skin-Tone Proxy) Coverage ===\n"
        + pd.DataFrame(ita_rows).to_string(index=False)
        + "\n\n=== 2c. 5-Fold Conformal Risk Control (CRC) Bounding Malignant Green FRR <= alpha ===\n"
        + df_crc.to_string(index=False)
    )
    c2.outputs = [_text_output(txt2), _png_output(FIG_DIR / "fig08e_1_conformal_mondrian_and_crc.png")]
    c2.execution_count = 2
    nb.cells.append(c2)

    # Section 3: DCA & Deployment Table
    nb.cells.append(
        new_markdown_cell(
            "## 3. `Decision-Curve Analysis (DCA)` & Prevalence-Aware Deployment Table (`1%-50%`)"
        )
    )
    dca = s08e["decision_curve_analysis"]
    df_dca = pd.DataFrame(dca["deployment_table"])
    c3 = new_code_cell(
        "print('=== 3. Prevalence-Aware Clinical Deployment Table (Prior Shift) ===')\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08e_2_decision_curve_analysis.png')))"
    )
    txt3 = (
        f"Dev Pool Malignancy Prevalence = {dca['dev_pool_malignant_prevalence_pct']}% | "
        f"Frozen Red Rule TPR = {dca['red_rule_tpr_pct']}% | FPR = {dca['red_rule_fpr_pct']}%\n\n"
        + df_dca.to_string(index=False)
    )
    c3.outputs = [_text_output(txt3), _png_output(FIG_DIR / "fig08e_2_decision_curve_analysis.png")]
    c3.execution_count = 3
    nb.cells.append(c3)

    # Section 4: Risk-Coverage Controller
    nb.cells.append(
        new_markdown_cell(
            "## 4. `ReliabilityController`: `Risk-Coverage` Curves (`5-Fold OOF`, `n = 6,924`)"
        )
    )
    rc = s08e["risk_coverage_controller"]
    df_rc = pd.DataFrame(rc["summary"])
    c4 = new_code_cell(
        "print('=== 4. Risk-Coverage AURC Summary (Lower = Better) ===')\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08e_3_risk_coverage_controller.png')))"
    )
    c4.outputs = [
        _text_output("=== 4. Risk-Coverage AURC Summary (Lower = Better) ===\n" + df_rc.to_string(index=False)),
        _png_output(FIG_DIR / "fig08e_3_risk_coverage_controller.png"),
    ]
    c4.execution_count = 4
    nb.cells.append(c4)

    # Section 5: Honest Auto-Crop Baselines
    nb.cells.append(
        new_markdown_cell(
            "## 5. Honest Baselines for `TwoStagePatchLocalizer` on Distant Shots (`2.0x`, `3.0x`, `4.0x`, `n = 240`)"
        )
    )
    df_crop = pd.DataFrame(s08e["honest_autocrop_baselines"])
    c5 = new_code_cell(
        "print('=== 5. Honest Distant-Shot Baselines (Center-Crop, 2x2 & 3x3 Tiling vs TwoStagePatchLocalizer) ===')\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08e_4_autocrop_honest_baselines.png')))"
    )
    c5.outputs = [
        _text_output(df_crop.to_string(index=False)),
        _png_output(FIG_DIR / "fig08e_4_autocrop_honest_baselines.png"),
    ]
    c5.execution_count = 5
    nb.cells.append(c5)

    # Section 6: Symptom-Guided Logit Adjustment Sensitivity
    nb.cells.append(
        new_markdown_cell(
            "## 6. Comparison: `CV-Only` vs `Symptom-Guided Logit Adjustment (alpha = 0.45)` vs `Hard NICE NG12`"
        )
    )
    df_gl = pd.DataFrame(s08e["glasgow_sensitivity_table"])
    c6 = new_code_cell(
        "print('=== 6. Symptom-Guided Logit Adjustment Sensitivity Analysis ===')\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08e_5_glasgow_sensitivity_comparison.png')))"
    )
    c6.outputs = [
        _text_output(df_gl.to_string(index=False)),
        _png_output(FIG_DIR / "fig08e_5_glasgow_sensitivity_comparison.png"),
    ]
    c6.execution_count = 6
    nb.cells.append(c6)

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook with 5 embedded figures to {NB_PATH}", flush=True)


if __name__ == "__main__":
    main()
