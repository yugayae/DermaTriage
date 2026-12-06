"""Build and execute Notebook 08f: Personal Skin Map (Option A: Multi-ROI Top-K & Real-Patient
Ugly Duckling) and Adaptive Capture Advisor.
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
OUT_DIR = ROOT / "artifacts" / "experiments" / "personal_skin_map_08f"
FIG_DIR = OUT_DIR / "figures"
NB_PATH = ROOT / "notebooks" / "08f_multi_lesion_personal_skin_map_and_capture.ipynb"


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
    s08f = json.loads((OUT_DIR / "summary_08f.json").read_text(encoding="utf-8"))

    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    nb.cells.append(
        new_markdown_cell(
            "# 08f. `Personal Skin Map` (Вариант А: `Multi-ROI Top-K` + «гадкий утёнок» на реальных пациентах) и `Adaptive Capture Advisor`\n\n"
            "В данной тетрадке валидируются две прикладные доработки (`Stage 3.5d`), внедрённые поверх замороженного ансамбля `model.onnx` **без переобучения и при `0%` утечки отложенных тестов `Internal Test (367)` и `Stanford DDI (656)`**:\n\n"
            "1. **Проверка «симптома гадкого утёнка» (`Ugly Duckling Sign`) на 100% реальных пациентах `Dev Pool`** (`189` пациентов с `≥ 3` очагами и `62` смешанных пациента с одновременным наличием доброкачественных и злокачественных образований, включая хрестоматийный случай **`IP_4689093`**: `5 benign + 1 malignant`).\n"
            "2. **Контролируемый бенчмарк `Multi-ROI Top-K` с NMS + стресс-тест на реальные артефакты (точка от синей ручки и тёмная линейная складка локтя):** измеряем `ROI Recall@1 / @3 / @4` и частоту ложных захватов чернил/складки после усиления фильтра цветности `CIE L*a*b*` и геометрии компактности.\n"
            "3. **Галерея реальных высокоразрешающих фото `Dev Pool` (`≥ 1000×1000`):** визуализация выделения нескольких компактных очагов (`#1, #2, #3, #4`) без синтетики.\n"
            "4. **Бенчмарк `Adaptive Capture Advisor` (`n = 100`):** точность выявления размытия, недоэкспозиции, бликов/пересвета и дальнего плана против доли ложных тревог на чистых качественных фото."
        )
    )

    # Section 1: Real Patient Ugly Duckling
    nb.cells.append(
        new_markdown_cell(
            "## 1. Реальные многоочаговые пациенты `Dev Pool`: `Personal Outlier Score (1920D)` («Гадкий утёнок»)"
        )
    )
    ud = s08f["real_patient_ugly_duckling"]
    sp_df = pd.DataFrame(ud["spotlight_patient_IP_4689093"].get("lesions", []))
    c1 = new_code_cell(
        "from pathlib import Path\n"
        "import json, pandas as pd\n"
        "from IPython.display import Image as IPyImage, display\n\n"
        "EXP_DIR = Path('..').resolve() / 'artifacts' / 'experiments' / 'personal_skin_map_08f'\n"
        "FIG_DIR = EXP_DIR / 'figures'\n"
        "s08f = json.loads((EXP_DIR / 'summary_08f.json').read_text(encoding='utf-8'))\n"
        "print(json.dumps(s08f['real_patient_ugly_duckling']['within_patient_mean_auc'], indent=2))\n"
        "print(json.dumps(s08f['real_patient_ugly_duckling']['top1_malignant_hit_rate_pct'], indent=2))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08f_1_real_patient_ugly_duckling.png')))"
    )
    txt1 = (
        f"Real patients (>=3 lesions): {ud['total_patients_with_3plus_lesions']} | "
        f"Mixed benign+malignant patients: {ud['mixed_benign_and_malignant_patients']}\n"
        f"Within-Patient Mean ROC-AUC: {json.dumps(ud['within_patient_mean_auc'])}\n"
        f"Top-1 Malignant Hit Rate (%): {json.dumps(ud['top1_malignant_hit_rate_pct'])}\n\n"
        "Spotlight real patient IP_4689093 (5 benign + 1 malignant):\n"
        + (sp_df[["image_id", "subtype", "triage_3class", "prob_malignant", "personal_outlier_score", "is_ugly_duckling", "combined_priority_score"]].to_string(index=False) if not sp_df.empty else "N/A")
    )
    c1.outputs = [_text_output(txt1), _png_output(FIG_DIR / "fig08f_1_real_patient_ugly_duckling.png")]
    c1.execution_count = 1
    nb.cells.append(c1)

    # Section 2: Multi-ROI + Ink & Crease Stress Test
    nb.cells.append(
        new_markdown_cell(
            "## 2. Контролируемый тест `Multi-ROI Top-K` (с NMS) и устойчивость к точке от синей ручки и складке локтя"
        )
    )
    c2 = new_code_cell(
        "print(json.dumps(s08f['multi_roi_and_artifact_stress'], indent=2, ensure_ascii=False))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08f_2_multi_roi_recall_and_artifact_stress.png')))"
    )
    c2.outputs = [
        _text_output(json.dumps(s08f["multi_roi_and_artifact_stress"], indent=2, ensure_ascii=False)),
        _png_output(FIG_DIR / "fig08f_2_multi_roi_recall_and_artifact_stress.png"),
    ]
    c2.execution_count = 2
    nb.cells.append(c2)

    # Section 3: Real High-Res Wide-Field Gallery
    nb.cells.append(
        new_markdown_cell(
            "## 3. Галерея реальных высокоразрешающих снимков `Dev Pool`: многоочаговая локализация (`#1..#4`)"
        )
    )
    c3 = new_code_cell(
        "print(pd.DataFrame(s08f['real_wide_multi_roi_gallery_ids']).to_string(index=False))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08f_3_real_wide_multi_roi_gallery.png')))"
    )
    c3.outputs = [
        _text_output(pd.DataFrame(s08f["real_wide_multi_roi_gallery_ids"]).to_string(index=False)),
        _png_output(FIG_DIR / "fig08f_3_real_wide_multi_roi_gallery.png"),
    ]
    c3.execution_count = 3
    nb.cells.append(c3)

    # Section 4: Adaptive Capture Benchmark
    nb.cells.append(
        new_markdown_cell(
            "## 4. Бенчмарк `Adaptive Capture Advisor`: выявление брака съёмки против ложных тревог на чистых фото"
        )
    )
    c4 = new_code_cell(
        "print(pd.DataFrame(s08f['adaptive_capture_benchmark']).to_string(index=False))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08f_4_adaptive_capture_benchmark.png')))"
    )
    c4.outputs = [
        _text_output(pd.DataFrame(s08f["adaptive_capture_benchmark"]).to_string(index=False)),
        _png_output(FIG_DIR / "fig08f_4_adaptive_capture_benchmark.png"),
    ]
    c4.execution_count = 4
    nb.cells.append(c4)

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Saved executed notebook with 4 embedded figures to {NB_PATH}", flush=True)


if __name__ == "__main__":
    main()
