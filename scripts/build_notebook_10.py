"""Generate updated notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb (Fair v2 on Internal Test + Stanford DDI)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "10_vlm_medgemma2_vs_dermatriage_onnx.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").split("\n")],
    }


cells = [
    md_cell(
        """# 10. Честный Zero-Shot бенчмарк VLM: `Google MedGemma 2 E4B` (Ollama Q4, `describe-first`) vs `DermaTriage v1.0 ONNX` на `Internal Test (367)` и `Stanford DDI (656)`

## 1. Эволюция честного протокола (устранение артефакта `JSON_SCHEMA`)
В первом пилотном прогоне передача жёсткой `format: JSON_SCHEMA` с полем класса на первом токене искусственно сломала `MedGemma 2 E4B` (коллапс мод в `sek`, `Macro-F1 = 0.128`). Мы выявили и устранили этот артефакт:
- Убрана жёсткая constrained-схема `format: JSON_SCHEMA`;
- Применён честный **`describe-first` промпт**: модель сначала описывает визуальные признаки и дифференциальный диагноз (`1–2` предложения), и только в конце выдаёт JSON (`json_parse_rate = 100.0%` на `Internal Test` и `99.85%` на `Stanford DDI`);
- Использованы **полные однозначные названия классов** (`melanoma`, `melanocytic_nevus`, `basal_cell_carcinoma` и т.д.).

Обе модели честно сравнены на **обоих слепых тестах (`1 023` оригинала суммарно):**
1. **In-Domain (`Internal Test`, `n = 367`, `231` новый пациент)**;
2. **Out-of-Domain / Open-World (`Stanford DDI`, `n = 656`, фототипы `FST I–VI`, `48%` редких `OOD`-дерматозов)**.
"""
    ),
    code_cell(
        """import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

VLM_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_medgemma2_fair_v2"
INT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test"
DDI_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi"

with open(VLM_DIR / "internal_vlm_fair_v2_summary.json", "r", encoding="utf-8") as f:
    V_INT = json.load(f)["metrics"]
with open(VLM_DIR / "ddi_vlm_fair_v2_summary.json", "r", encoding="utf-8") as f:
    V_DDI = json.load(f)["metrics"]
with open(INT_DIR / "phase4_internal_test_summary.json", "r", encoding="utf-8") as f:
    O_INT = json.load(f)
with open(DDI_DIR / "phase4_external_ddi_summary.json", "r", encoding="utf-8") as f:
    O_DDI = json.load(f)

df_v_int = pd.read_csv(VLM_DIR / "internal_vlm_fair_v2_predictions.csv")
df_o_int = pd.read_csv(INT_DIR / "internal_test_predictions.csv")
df_v_ddi = pd.read_csv(VLM_DIR / "ddi_vlm_fair_v2_predictions.csv")
df_o_ddi = pd.read_csv(DDI_DIR / "ddi_predictions.csv")

# Table 1: Internal Test (n=367)
t_int = pd.DataFrame([
    {"Метрика (Internal Test n=367)": "Subtype Macro-F1", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["subtype_macro_f1"], "DermaTriage v1.0 ONNX (CPU)": O_INT["overall"]["subtype_macro_f1"]},
    {"Метрика (Internal Test n=367)": "Triage Macro-F1", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["triage_macro_f1"], "DermaTriage v1.0 ONNX (CPU)": O_INT["overall"]["triage_macro_f1"]},
    {"Метрика (Internal Test n=367)": "Triage ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_INT["overall"]["triage_roc_auc"]},
    {"Метрика (Internal Test n=367)": "Melanoma → Red Recall (15)", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["melanoma_red_recall"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.8000},
    {"Метрика (Internal Test n=367)": "Malignant → Red Recall (174)", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["malignant_red_recall"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.9253},
    {"Метрика (Internal Test n=367)": "Malignant → Green FRR (ниже лучше!)", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["malignant_green_frr"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.0115},
    {"Метрика (Internal Test n=367)": "Benign Non-Red Specificity (95)", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["benign_non_red_spec"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.7474},
    {"Метрика (Internal Test n=367)": "Задержка инференса (мс)", "MedGemma 2 E4B (Zero-Shot GPU)": V_INT["latency_steady_mean_ms"], "DermaTriage v1.0 ONNX (CPU)": 109.7},
])
print("=== ТАБЛИЦА 1. In-Domain: Internal Test (n = 367) ===")
display(t_int)

# Table 2: Stanford DDI (n=656)
t_ddi = pd.DataFrame([
    {"Метрика (Stanford DDI n=656)": "All 656 Triage ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["all_656_triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["overall_all_656"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "Mapped 6-Class (341) ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["mapped_341_triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["mapped_6class_subset_341"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "Unmapped OOD (315) ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["unmapped_315_triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["unmapped_ood_subset_315"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "FST I–II (Light) ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["by_fitzpatrick_skin_tone"]["FST I-II (Light)"]["triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST I-II (Light)"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "FST III–IV (Medium) ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["by_fitzpatrick_skin_tone"]["FST III-IV (Medium)"]["triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST III-IV (Medium)"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "FST V–VI (Dark) ROC-AUC", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"], "DermaTriage v1.0 ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "Melanoma Non-Green Recall (21)", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["melanoma_non_green_recall"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 1.0000},
    {"Метрика (Stanford DDI n=656)": "Malignant → Green FRR (171, ниже лучше!)", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["malignant_green_frr"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.0058},
    {"Метрика (Stanford DDI n=656)": "Benign Non-Red Specificity (481)", "MedGemma 2 E4B (Zero-Shot GPU)": V_DDI["benign_non_red_spec"]["rate"], "DermaTriage v1.0 ONNX (CPU)": 0.4636},
])
print("\\n=== ТАБЛИЦА 2. Out-of-Domain: Stanford DDI (n = 656) ===")
display(t_ddi)
"""
    ),
    md_cell(
        """## 2. Визуализация: Взаимодополняемость парадигм (`In-Domain` vs `Out-of-Domain & FST V–VI` vs `Безопасность FRR`)
"""
    ),
    code_cell(
        """# Fig 1: Side-by-side ROC-AUC across 5 regimes (Internal Test -> DDI Mapped -> DDI All -> DDI OOD -> DDI FST V-VI)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9))

reg_lbls = ["Internal Test\\n(n=367)", "DDI Mapped\\n(n=341)", "DDI All\\n(n=656)", "DDI Unmapped\\nOOD (n=315)", "DDI Dark Skin\\nFST V–VI (207)"]
onnx_aucs = [
    O_INT["overall"]["triage_roc_auc"],
    O_DDI["mapped_6class_subset_341"]["triage_roc_auc"],
    O_DDI["overall_all_656"]["triage_roc_auc"],
    O_DDI["unmapped_ood_subset_315"]["triage_roc_auc"],
    O_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
]
vlm_aucs = [
    V_INT["triage_roc_auc"],
    V_DDI["mapped_341_triage_roc_auc"],
    V_DDI["all_656_triage_roc_auc"],
    V_DDI["unmapped_315_triage_roc_auc"],
    V_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
]

x = np.arange(len(reg_lbls))
w = 0.36
b1 = ax1.bar(x - w/2, onnx_aucs, width=w, color="#1b9e77", label="DermaTriage v1.0 ONNX (CPU, 109.7 мс)")
b2 = ax1.bar(x + w/2, vlm_aucs, width=w, color="#d95f02", label="MedGemma 2 E4B Zero-Shot (GPU, ~2.2 с)")
ax1.axhline(0.50, color="gray", linestyle="--", alpha=0.5)
for b in list(b1) + list(b2):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.014, f"{b.get_height():.3f}", ha="center", fontsize=8, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(reg_lbls, fontsize=8.5)
ax1.set_ylim(0.25, 1.05)
ax1.set_ylabel("Binary Malignant Triage ROC-AUC")
ax1.set_title("Ранжирование (ROC-AUC): ONNX бьёт in-domain, VLM — на OOD и FST V–VI!", fontweight="bold")
ax1.legend(loc="upper right", fontsize=8)

# Fig 2: Clinical Safety (Malignant Green FRR — LOWER IS BETTER!)
frr_lbls = ["Internal Test\\nMal FRR (174)", "Internal Test\\nMel FRR (15)", "Stanford DDI\\nMal FRR (171)", "Stanford DDI\\nMel FRR (21)"]
onnx_frr = [1.15, 13.33, 0.58, 0.00]
vlm_frr = [
    V_INT["malignant_green_frr"]["rate"] * 100,
    (1.0 - V_INT["melanoma_non_green_recall"]["rate"]) * 100,
    V_DDI["malignant_green_frr"]["rate"] * 100,
    (1.0 - V_DDI["melanoma_non_green_recall"]["rate"]) * 100,
]
xf = np.arange(len(frr_lbls))
f1 = ax2.bar(xf - w/2, onnx_frr, width=w, color="#1b9e77", label="DermaTriage ONNX (FRR %, ниже лучше)")
f2 = ax2.bar(xf + w/2, vlm_frr, width=w, color="#c0392b", label="MedGemma 2 E4B Zero-Shot (FRR %, ниже лучше)")
for b in list(f1) + list(f2):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold")
ax2.set_xticks(xf)
ax2.set_xticklabels(frr_lbls, fontsize=8.5)
ax2.set_ylim(0, 92)
ax2.set_ylabel("Ложное успокоение — Green FRR (%)")
ax2.set_title("Клиническая безопасность (FRR): ONNX в 8.5×–95× безопаснее!", fontweight="bold")
ax2.legend(loc="upper left", fontsize=8)

plt.suptitle("Рис. 1. Честное сравнение DermaTriage ONNX vs MedGemma 2 E4B на 1 023 оригиналах (Internal + DDI)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(VLM_DIR / "fig1_fair_vlm_vs_onnx_dual_benchmark.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 3. Куда смотрят модели и происходит ли локализация у VLM? (`ConvNeXt Grad-CAM` + `TwoStagePatchLocalizer` vs `MedGemma 2 E4B BBox`)
Чтобы честно проверить, **на что именно опираются обе модели** и умеет ли `MedGemma 2 E4B` пространственно локализовать очаг (через Ollama нет доступа к внутренним градиентам attention, поэтому мы запросили у VLM явные координаты `bounding box` очага в `%` кадра):
- **Верхний ряд:** оригинал + **зелёная рамка** (`TwoStagePatchLocalizer`) + **оранжевая пунктирная рамка** (`MedGemma 2 E4B BBox`).
- **Нижний ряд:** реальный **`Grad-CAM`** свёрточного бэкбона `ConvNeXt-Tiny` из нашего ансамбля (голова `Malignant`).

**Ключевое наблюдение:**
1. **`MedGemma 2 E4B` действительно умеет локализовать очаг, но нестабильно:** на **4 из 7** снимков она выдала точную рамку (например, на `ISIC_6346322` `IoU(VLM, Grad-CAM) = 0.519` — обе модели смотрели на одну и ту же меланому, но `ONNX` её поймал `0.64`, а `VLM` назвала доброкачественным невусом!), а на **3 из 7** снимков VLM «сдалась» и вернула тривиальный квадрат `[0, 0, 100, 100]` на весь кадр.
2. **На `Stanford DDI` (`#66`, `#165` — редкие `Unmapped OOD` раки):** `MedGemma 2` точно локализовала очаг и верно поставила `RED (0.60–0.80)`, тогда как `ONNX` смотрел в ту же зону, но из-за отсутствия этих диагнозов в 6 классах отнёс их к `ACK`.
"""
    ),
    code_cell(
        """import cv2
import matplotlib.patches as patches
from PIL import Image

with open(VLM_DIR / "vlm_localization_comparison.json", "r", encoding="utf-8") as f:
    loc_recs = json.load(f)

cam_dir = VLM_DIR / "localization_cams"

def _plot_loc_group(recs, title, save_name):
    n = len(recs)
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n, 7.6))
    if n == 1:
        axes = axes.reshape(2, 1)
    for i, r in enumerate(recs):
        with Image.open(PROJECT_ROOT / r["file_path"]) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            rgb_np = np.array(rgb)

        # Top row: Original + Our Localizer (green) + VLM BBox (orange dashed)
        ax0 = axes[0, i]
        ax0.imshow(rgb_np)
        ox0, oy0, ox1, oy1 = [v / 100.0 for v in r["our_localizer_box_pct"]]
        vx0, vy0, vx1, vy1 = [v / 100.0 for v in r["vlm_box_pct"]]

        rect_our = patches.Rectangle((ox0 * w, oy0 * h), (ox1 - ox0) * w, (oy1 - oy0) * h,
                                     linewidth=2.2, edgecolor="#00ff66", facecolor="none", label="Наш PatchLocalizer")
        rect_vlm = patches.Rectangle((vx0 * w, vy0 * h), (vx1 - vx0) * w, (vy1 - vy0) * h,
                                     linewidth=2.4, edgecolor="#ff7f00", linestyle="--", facecolor="none", label="MedGemma 2 BBox")
        ax0.add_patch(rect_our)
        ax0.add_patch(rect_vlm)
        fst_str = f" FST{r['skin_tone']}" if r["skin_tone"] > 0 else ""
        ax0.set_title(
            f"{r['image_id']} ({r['dataset']}{fst_str})\\n"
            f"TRUE: {r['disease'][:20]}\\n"
            f"ONNX: {r['onnx_pred'].upper()} (P={r['onnx_p_mal']:.2f}) | VLM: {r['vlm_pred'].upper()}/{r['vlm_zone'].upper()} ({r['vlm_p_mal']:.2f})",
            fontsize=8.2, fontweight="bold",
        )
        ax0.axis("off")
        if i == 0:
            ax0.legend(loc="lower left", fontsize=7.5, framealpha=0.85)

        # Bottom row: ConvNeXt Grad-CAM overlay + VLM BBox
        ax1 = axes[1, i]
        cam = np.load(cam_dir / r["cam_file"])
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
        heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam_up, 0, 1)), cv2.COLORMAP_JET)[..., ::-1]
        overlay = np.uint8(0.55 * rgb_np + 0.45 * heat)
        ax1.imshow(overlay)
        rect_vlm2 = patches.Rectangle((vx0 * w, vy0 * h), (vx1 - vx0) * w, (vy1 - vy0) * h,
                                      linewidth=2.2, edgecolor="white", linestyle="--", facecolor="none")
        ax1.add_patch(rect_vlm2)
        vlm_full = (r["vlm_box_pct"] == [0.0, 0.0, 100.0, 100.0])
        box_note = "VLM: весь кадр [0..100]" if vlm_full else f"IoU(VLM, Grad-CAM) = {r['iou_vlm_vs_gradcam']:.2f}"
        ax1.set_title(f"ConvNeXt Grad-CAM (Malignant) + VLM BBox\\n{box_note}", fontsize=8.2)
        ax1.axis("off")

    plt.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(VLM_DIR / save_name, dpi=140, bbox_inches="tight")
    plt.show()

int_recs = [r for r in loc_recs if r["group"] == "internal"]
ddi_recs = [r for r in loc_recs if r["group"] == "ddi"]

_plot_loc_group(int_recs, "Рис. 2. Internal Test: Куда смотрит DermaTriage (Grad-CAM + Localizer) vs MedGemma 2 E4B (BBox)", "fig2_loc_internal.png")
_plot_loc_group(ddi_recs, "Рис. 3. Stanford DDI (FST V–VI / OOD): Куда смотрит DermaTriage vs MedGemma 2 E4B", "fig3_loc_ddi.png")

# Clean table of VLM spatial descriptions
display(pd.DataFrame([
    {"Снимок": r["image_id"], "Датасет": r["dataset"], "Диагноз": r["disease"], "VLM BBox (%)": str(r["vlm_box_pct"]),
     "IoU vs Grad-CAM": r["iou_vlm_vs_gradcam"], "Пространственное описание VLM": r["vlm_loc_text"][:130]}
    for r in loc_recs
]))
"""
    ),
    md_cell(
        """## 4. Главный научный вывод (идеальная архитектура `v2.0`)
Честный `describe-first` бенчмарк на `1 023` фото выявил **фундаментальную взаимодополняемость двух парадигм**:
1. **In-Domain (`Internal Test n = 367`):** специализированный калиброванный ансамбль **`DermaTriage v1.0 ONNX`** безоговорочно превосходит Zero-Shot `MedGemma 2 E4B` по всем метрикам (`Triage ROC-AUC 0.933 vs 0.752`, `Sub F1 0.695 vs 0.343`, `FRR 1.15% vs 9.77%`, `19×` быстрее на обычном CPU без GPU).
2. **Out-of-Domain (`Stanford DDI n = 656`):** универсальная медицинская VLM **`MedGemma 2 E4B` действительно лучше обобщается на незнакомые редкие дерматозы (`OOD AUC 0.621 vs 0.366`, `+25.5 п.п.`) и тёмные фототипы кожи `FST V–VI` (`AUC 0.613 vs 0.437`, `+17.6 п.п.`)!**
3. **Но без риск-контролируемых порогов VLM клинически опасна:** на `DDI` `MedGemma 2 E4B` отправила в **Зелёную зону** `55.0%` (`94/171`) злокачественных опухолей и **`76.2%` (`16/21`) меланом**, тогда как 3-зонная защита `DermaTriage v1.0` удержала **`99.4%` раков (`FRR 0.58%`) и `100%` (`21/21`) меланом** вне Зелёной зоны!
4. **Инженерный итог для `v2.0`:** оптимальна **двухуровневая гибридная система** — быстрый калиброванный `DermaTriage ONNX` (`109.7 мс` CPU) работает основным ядром маршрутизации, а при детекции `1920D OOD` или тёмного фототипа (`ITA°`) подключается локальная VLM (`MedGemma 2 E4B`) как второй контур и голосовой интерфейс сбора анамнеза.
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.9"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"Saved updated notebook: {NB_PATH}")
