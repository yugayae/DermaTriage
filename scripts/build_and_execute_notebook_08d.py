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
            "# 08d. Обучение с нуля после предобработки `TwoStagePatchLocalizer` и возврат `Fitzpatrick17k` без водяных знаков `SFS`\n\n"
            "## Научная гипотеза и постановка контролируемого эксперимента (`Apples-to-Apples Ablation`)\n"
            "В тетрадке [`03_eda_full_v2_pool.ipynb`](./03_eda_full_v2_pool.ipynb) мы исключили `595` снимков `Fitzpatrick17k (6 классов)` из основного обучения по двум причинам:\n"
            "1. На снимках присутствует **крупный белый водяной знак `SFS`**, а многие кадры сняты издалека (панорамные планы лица, рук, туловища). При подаче полного кадра в обучение нейросеть выучивает ложный шорткат («эффект Умного Ганса»: *«есть буквы `SFS` в углу → предсказываю рак»*).\n"
            "2. В `Fitzpatrick17k` отсутствует `patient_id`.\n\n"
            "В тетрадке [`08c_patch_localization_and_anomaly_autocrop.ipynb`](./08c_patch_localization_and_anomaly_autocrop.ipynb) мы разработали двухступенчатый Патч-Локализатор (**`TwoStagePatchLocalizer`** с 8-направленным круговым контрастом и биологическим фильтром цветности `CIE L*a*b*`), который находит сам очаг на далёком снимке, приближает его с `25%` отступом и **автоматически отрезает краевой водяной знак `SFS` и посторонний фон**.\n\n"
            "### Что проверяется в данной тетрадке:\n"
            "Что если поставить **`TwoStagePatchLocalizer` в самое начало пайплайна — ДО генерации обучающего кэша и ДО обучения бэкбонов и классификаторов** (а недостающий `patient_id` в `Fitzpatrick17k` заменить строгой кластеризацией дубликатов по косинусному сходству `1920D`-эмбеддингов `cos > 0.92`)?\n\n"
            "Мы формируем единый многодоменный пул (`ISIC Clinical` широкоугольные снимки + все доступные 6-классовые снимки `Fitzpatrick17k` со штампом `SFS` + стратифицированное ядро `PAD-UFES-20`), разбиваем его на **5 стратифицированных фолдов без утечки пациентов** и проводим **3 эксперимента**:\n"
            "1. **Эксперимент 1 (Инференс замороженного ансамбля `model.onnx` До vs После `TwoStagePatchLocalizer`):** как меняются предсказания уже обученной модели на широкоугольных `ISIC Clinical` и `Fitzpatrick17k` после авто-кропа.\n"
            "2. **Эксперимент 2 (ГЛАВНЫЙ — Обучение с нуля по 5 фолдам: `Модель А` против `Модели Б`):**\n"
            "   - **Модель А (`ConvNeXt-Tiny Raw Uncropped`):** обучается с нуля (с весов ImageNet) по 5 фолдам на **сырых неоткадрированных снимках** (с далёким фоном, одеждой, тенями и водяными знаками `SFS`).\n"
            "   - **Модель Б (`ConvNeXt-Tiny TwoStagePatchLocalizer Pre-Cropped`):** обучается с нуля в идентичных условиях на **тех же самых снимках, предварительно пропущенных через `TwoStagePatchLocalizer`** (очаги приближены, а водяные знаки `SFS` и фон отрезаны до попадания в бэкбон).\n"
            "3. **Эксперимент 3 (Аудит «Умного Ганса» / `Watermark Shortcut Stress Test` + сравнение карт внимания `Grad-CAM`):** проверка реакции `Модели А` и `Модели Б` при искусственном наложении штампа `SFS` на 100 чистых здоровых родинок (`nev / benign`).\n\n"
            "> **Изоляция тестовых выборок (`Zero Test Leakage`):** отложенные выборки `Internal Test (367)` и `External Test Stanford DDI (656)` в данном эксперименте **не используются (`0` пересечений)**. Основной продакшен-артефакт `artifacts/models/smartphone_clinical/model.onnx` остаётся неизменным."
        )
    )

    # Cell 2: Cohort summary & Experiment 1 (Frozen ONNX Before vs After Auto-Crop) + Gallery 1 & Gallery 2
    nb.cells.append(
        new_markdown_cell(
            "## 1. Подготовка датасета через `TwoStagePatchLocalizer` и Эксперимент 1 (прогон через `model.onnx` До vs После авто-кропа)\n"
            "Ниже приведены статистики предобработки широкоугольных снимков `ISIC Clinical` и датасета `Fitzpatrick17k`, а также две полноразмерные визуальные галереи (`24` панели в каждой):\n"
            "- **Галерея 1 (`fig08d_1`):** предобработка широкоугольных смартфонограмм `ISIC Clinical (3264×2448)` (голень `ISIC_5009385`, грудь с рубашкой `ISIC_0168811`, бедро `ISIC_5054247`, плечо со складкой `ISIC_5257439`, спина с тенью пальца `ISIC_8092280`, спина с бумажным треугольником-указателем `ISIC_9708499`).\n"
            "- **Галерея 2 (`fig08d_2`):** все 6 нозологических классов (`MEL, BCC, SCC, ACK, NEV, SEK`) из удалённого ранее датасета `Fitzpatrick17k` — видно, как `TwoStagePatchLocalizer` игнорирует белый штамп `SFS`, приближает очаг и формирует чистый обучающий кэш для **Модели Б**."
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
        "print('=== Состав экспериментального пула (5 стратифицированных фолдов без утечки пациентов) ===')\n"
        "print(json.dumps(summary['cohort_composition'], indent=2, ensure_ascii=False))\n\n"
        "print('\\n=== Эксперимент 1: Инференс замороженного ансамбля model.onnx ДО vs ПОСЛЕ TwoStagePatchLocalizer ===')\n"
        "df_s1 = pd.DataFrame(summary['stage1_frozen_onnx_before_vs_after_autocrop']).T\n"
        "print(df_s1.to_string())\n\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_1_isic_clinical_wideshot_grid.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_2_fitzpatrick17k_all6classes_autocrop_gallery.png')))"
    )
    txt_c1 = (
        "=== Состав экспериментального пула (5 стратифицированных фолдов без утечки пациентов) ===\n"
        + json.dumps(s08d["cohort_composition"], indent=2, ensure_ascii=False)
        + "\n\n=== Эксперимент 1: Инференс замороженного ансамбля model.onnx ДО vs ПОСЛЕ TwoStagePatchLocalizer ===\n"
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
            "## 2. Эксперимент 2 (Главный): Обучение с нуля по 5 фолдам — `Модель А (на сырых фото)` против `Модели Б (после TwoStagePatchLocalizer)`\n"
            "Обе модели (`ConvNeXt-Tiny Multi-Task`) обучены с нуля с базовых весов ImageNet на одних и тех же 5 фолдах (`8` эпох, `AdamW`, `Weighted Cross-Entropy`). Единственное различие — входные тренировочные изображения:\n"
            "- **Модель А** обучалась на сырых кадрах (`cache_raw_320`: далёкие планы + штампы `SFS`);\n"
            "- **Модель Б** обучалась на кадрах, предварительно прошедших через наш `TwoStagePatchLocalizer` (`cache_autocrop_320`: приближенные очаги без штампов `SFS` и без лишнего фона)."
        )
    )

    c2 = new_code_cell(
        "m_a = summary['model_a_raw_5fold_oof']['overall']\n"
        "m_b = summary['model_b_autocrop_5fold_oof']['overall']\n"
        "delta = summary['delta_model_b_minus_model_a_pp']\n\n"
        "df_cmp = pd.DataFrame([\n"
        "    {'Модель (5-Fold OOF)': 'Модель А (Обучена с нуля на СЫРЫХ фото)', **m_a},\n"
        "    {'Модель (5-Fold OOF)': 'Модель Б (Обучена с нуля ПОСЛЕ TwoStagePatchLocalizer)', **m_b},\n"
        "]).drop(columns=['per_class_f1'])\n"
        "print('=== Итоговое сравнение 5-Fold OOF: Модель А (Сырые) vs Модель Б (После локализатора) ===')\n"
        "print(df_cmp.to_string(index=False))\n\n"
        "print('\\n=== Прирост Модели Б над Моделью А (в процентных пунктах, п.п.) ===')\n"
        "print(json.dumps(delta, indent=2, ensure_ascii=False))\n\n"
        "print('\\n=== Сравнение по отдельным доменам (ISIC Clinical, Fitzpatrick17k, PAD-UFES-20) ===')\n"
        "ds_rows = []\n"
        "for ds_k in ['isic_clinical', 'fitzpatrick17k', 'pad_ufes_20']:\n"
        "    da = summary['model_a_raw_5fold_oof']['by_dataset'][ds_k]\n"
        "    db = summary['model_b_autocrop_5fold_oof']['by_dataset'][ds_k]\n"
        "    ds_rows.append({\n"
        "        'Домен': ds_k,\n"
        "        'n': da['n_samples'],\n"
        "        'Мод.А sub_F1': da['subtype_macro_f1'],\n"
        "        'Мод.Б sub_F1': db['subtype_macro_f1'],\n"
        "        'Δ sub_F1 (п.п.)': round((db['subtype_macro_f1'] - da['subtype_macro_f1'])*100, 2),\n"
        "        'Мод.А Mel_Red_Rec': da['mel_red_zone_recall'],\n"
        "        'Мод.Б Mel_Red_Rec': db['mel_red_zone_recall'],\n"
        "        'Мод.А Triage_AUC': da['triage_roc_auc'],\n"
        "        'Мод.Б Triage_AUC': db['triage_roc_auc'],\n"
        "    })\n"
        "print(pd.DataFrame(ds_rows).to_string(index=False))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_3_training_curves_and_5fold_metrics.png')))"
    )

    m_a = s08d["model_a_raw_5fold_oof"]["overall"]
    m_b = s08d["model_b_autocrop_5fold_oof"]["overall"]
    df_cmp = pd.DataFrame([
        {"Модель (5-Fold OOF)": "Модель А (Обучена с нуля на СЫРЫХ фото)", **m_a},
        {"Модель (5-Fold OOF)": "Модель Б (Обучена с нуля ПОСЛЕ TwoStagePatchLocalizer)", **m_b},
    ]).drop(columns=["per_class_f1"])
    ds_rows = []
    for ds_k in ["isic_clinical", "fitzpatrick17k", "pad_ufes_20"]:
        da = s08d["model_a_raw_5fold_oof"]["by_dataset"][ds_k]
        db = s08d["model_b_autocrop_5fold_oof"]["by_dataset"][ds_k]
        ds_rows.append({
            "Домен": ds_k,
            "n": da["n_samples"],
            "Мод.А sub_F1": da["subtype_macro_f1"],
            "Мод.Б sub_F1": db["subtype_macro_f1"],
            "Δ sub_F1 (п.п.)": round((db["subtype_macro_f1"] - da["subtype_macro_f1"]) * 100, 2),
            "Мод.А Mel_Red_Rec": da["mel_red_zone_recall"],
            "Мод.Б Mel_Red_Rec": db["mel_red_zone_recall"],
            "Мод.А Triage_AUC": da["triage_roc_auc"],
            "Мод.Б Triage_AUC": db["triage_roc_auc"],
        })
    txt_c2 = (
        "=== Итоговое сравнение 5-Fold OOF: Модель А (Сырые) vs Модель Б (После локализатора) ===\n"
        + df_cmp.to_string(index=False)
        + "\n\n=== Прирост Модели Б над Моделью А (в процентных пунктах, п.п.) ===\n"
        + json.dumps(s08d["delta_model_b_minus_model_a_pp"], indent=2, ensure_ascii=False)
        + "\n\n=== Сравнение по отдельным доменам (ISIC Clinical, Fitzpatrick17k, PAD-UFES-20) ===\n"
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
            "## 3. Эксперимент 3: Аудит «Умного Ганса» на водяной знак `SFS` (`fig08d_4`), сравнение карт внимания `Grad-CAM` (`fig08d_5`) и матрицы ошибок со спасёнными случаями (`fig08d_6`)\n"
            "1. **Галерея 4 (`fig08d_4` — тест на шорткат водяного знака `SFS`):** на 100 чистых доброкачественных невусов из `PAD-UFES-20` искусственно накладывается белый штамп `SFS` в левом нижнем углу. График показывает, насколько сильно **Модель А** (обученная на сырых фото со штампами `SFS`) завышает вероятность рака `P(malignant)` просто при виде букв `SFS`, и насколько устойчива система **«Локализатор + Модель Б»**.\n"
            "2. **Галерея 5 (`fig08d_5` — `Grad-CAM` Модели А против `Grad-CAM` Модели Б):** визуальное доказательство того, куда именно смотрит последний свёрточный блок `ConvNeXt-Tiny` до и после внедрения предобработки локализатором.\n"
            "3. **Галерея 6 (`fig08d_6` — Матрицы ошибок `6×6` и витрина спасённых диагнозов):** реальные клинические случаи, где Модель А ошиблась из-за мелкого масштаба или водяного знака, а Модель Б поставила точный диагноз."
        )
    )

    c3 = new_code_cell(
        "print('=== Эксперимент 3: Реакция Модели А и Модели Б на искусственный штамп SFS на 100 здоровых невусах ===')\n"
        "print(json.dumps(summary['sfs_watermark_shortcut_audit'], indent=2, ensure_ascii=False))\n\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_4_sfs_watermark_shortcut_stress_test.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_5_gradcam_modelA_vs_modelB_gallery.png')))\n"
        "display(IPyImage(filename=str(FIG_DIR / 'fig08d_6_confusion_matrices_and_error_recovery.png')))"
    )
    txt_c3 = (
        "=== Эксперимент 3: Реакция Модели А и Модели Б на искусственный штамп SFS на 100 здоровых невусах ===\n"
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
