"""Generate and save updated notebooks/08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb (v1 + v2 complete study)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "08g_full_devpool_autocrop_vs_mixed_ensemble.ipynb"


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
        """# 08g. Полный 5-Fold эксперимент на `Dev Pool` (`n = 6 924`): `Raw` vs `Auto-Crop (v1 → v2)` vs `Mixed (Raw + Auto-Crop)`

## 1. Постановка задачи, гипотеза ментора и эволюция эксперимента (`v1 → v2`)
В экспериментах `08c` и `08d` двухступенчатый патч-локализатор (`TwoStagePatchLocalizer`) показал резкий прирост на **дальних снимках** (`2×–4×` удаление) и при удалении водяных знаков `SFS`.

**Гипотеза ментора:**
> *Обучить все 3 модели нашего ансамбля (`ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small`) на локализованных (приближённых) фото, сравнить с `Raw` и мультимасштабным вариантом `Mixed (50% Raw + 50% Auto-Crop)`, и решить — выводить ли новый ансамбль в боевую модель (`model.onnx`).*

### Две итерации эксперимента (строго на `Dev Pool n = 6 924`, `0%` утечки `Internal Test` и `Stanford DDI`):
1. **Итерация `v1` (выявление скрытого бага локализатора):**
   - Из-за порога `np.percentile(amap, 92.0)` в `patch_localizer.py` вычисляемая площадь очага никогда не превышала `8%` (`<= 0.08 << 0.22`), поэтому локализатор обрезал **`99.88%` (`6 916 / 6 924`)** кадров — включая готовые макро-снимки `MED-NODE` (`4.8×` зум), `PAD-UFES-20` (`4.7×`) и `ISIC MILK` (`2.8×`).
   - Избыточный кроп отрезал контекст окружающей кожи, из-за чего `100% Auto-Crop v1` проиграл `Raw`-чемпиону на **`-7.68 п.п.`** (`0.6898 → 0.6127`, `p < 0.001`).
2. **Итерация `v2` (исправленный адаптивный локализатор по `CIE L*a*b* ΔE`):**
   - В [patch_localizer.py](../ml/anomaly/patch_localizer.py) добавлена оценка реальной протяжённости очага по цветовому контрасту `ΔE` относительно кольца здоровой кожи (+ юнит-тест на сохранение макро-снимков нетронутыми).
   - Результат аудита всех `6 924` оригиналов `data/raw/`: **`4 918` (`71.03%`) макро-фото оставлены как `Raw`**, и только **`2 006` (`28.97%`) действительно мелких/дальних очагов** аккуратно вырезаны напрямую из полноразмерных оригиналов `data/raw/` (`MED-NODE`: `99.32%` сохранено `Raw`, `PAD-UFES-20`: `88.34%` `Raw`, `ISIC Clinical`: `24.64%` дальних, `ISIC MILK`: `37.08%`).
   - На этом чистом гибридном кэше `data/cache_320_autocrop_v2/` заново обучены все **6 пятифолдовых моделей** (`Auto-Crop v2` и `Mixed v2` × 3 бэкбона) с **ровно теми же** `Optuna`-гиперпараметрами `s24c`.
"""
    ),
    code_cell(
        """import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
sns.set_palette("Set2")

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

EXP_DIR = PROJECT_ROOT / "artifacts" / "experiments"
V1_DIR = EXP_DIR / "s35g_autocrop_vs_mixed_summary"
V2_DIR = EXP_DIR / "s35g_v2_autocrop_vs_mixed_summary"

with open(V1_DIR / "summary_08g.json", "r", encoding="utf-8") as f:
    sum_v1 = json.load(f)
with open(V2_DIR / "summary_08g_v2.json", "r", encoding="utf-8") as f:
    sum_v2 = json.load(f)

df_meta_v2 = pd.read_csv(V1_DIR / "devpool_macro_vs_distant_audit_v2.csv")

print("=== Распределение режимов локализации (v1 vs v2) на Dev Pool (n = 6 924) ===")
print("v1 (баг 92-го перцентиля):", sum_v1["autocrop_regime_counts"])
print("v2 (фикс CIE L*a*b* ΔE):  ", sum_v2["autocrop_v2_regime_counts"])

ct = pd.crosstab(df_meta_v2["dataset"], df_meta_v2["regime"], margins=True)
ct["distant_%"] = (ct["distant_auto_cropped"] / ct["All"] * 100.0).round(2)
display(ct)
"""
    ),
    md_cell(
        """## 2. Визуальный аудит исправленного локализатора `v2` (проверка глазами)
Ниже показаны сохранённые галереи визуального аудита по всем 4 датасетам:
- **Сверху:** кадры, признанные **дальними (`distant_auto_cropped`)** — зелёная рамка на оригинале и вырезанный из `data/raw/` кроп.
- **Снизу:** **макро-кадры (`macro_already_centered`)**, которые исправленный детектор оставил **100% нетронутыми (`Raw`)**.
"""
    ),
    code_cell(
        """fig, axes = plt.subplots(2, 1, figsize=(15, 8.2), gridspec_kw={"height_ratios": [1.75, 1.0]})
img_dist = Image.open(V1_DIR / "audit_v2_distant_samples.png")
img_mac = Image.open(V1_DIR / "audit_v2_macro_samples.png")

axes[0].imshow(img_dist)
axes[0].axis("off")
axes[1].imshow(img_mac)
axes[1].axis("off")
plt.tight_layout()
plt.show()
"""
    ),
    md_cell(
        """## 3. Сводная таблица ансамблей (`Raw` vs `v1` vs `v2` vs `Mixed v2`, `n = 6 924` OOF)
Сравним в одной таблице:
- Текущего чемпиона **`Raw → Raw (s24c)`**,
- Сломанную итерацию **`100% Auto-Crop v1`** (для демонстрации эффекта фикса `+7.08 п.п.`),
- Все режимы исправленной итерации **`v2`**: `Auto-Crop v2`, `Mixed v2 → Raw`, `Mixed v2 → Auto-Crop v2` и **`Mixed v2 → 2-View TTA`**.
"""
    ),
    code_cell(
        """rows = []

def _add_row(label, res, boot=None):
    ov = res["overall"]
    pid = res["patient_id_pool"]
    cal = res["calibration_and_triage"]
    dist_f1 = res["by_regime"].get("distant_auto_cropped", {}).get("subtype_macro_f1", np.nan)
    mac_f1 = res["by_regime"].get("macro_already_centered", {}).get("subtype_macro_f1", np.nan)
    delta_str = "baseline" if boot is None else f"{boot['delta_sub_macro_f1']['delta_pp']:+.2f} п.п. (p={boot['delta_sub_macro_f1']['p_value']:.3f})"
    rows.append({
        "Ансамбль (Train → Eval)": label,
        "Sub F1 (All)": ov["subtype_macro_f1"],
        "Δ Sub F1 vs Raw": delta_str,
        "Sub F1 (pid)": pid["subtype_macro_f1"],
        "Sub F1 (dist 2006)": dist_f1,
        "Sub F1 (mac 4918)": mac_f1,
        "Triage F1": ov["triage_macro_f1"],
        "Triage AUC": ov["triage_binary_roc_auc"],
        "Mel Red Rec": cal["frozen_thresh_mel_red_recall"],
        "Benign Spec": cal["frozen_thresh_benign_non_red_spec"],
        "Mel Green FRR": cal["frozen_thresh_mel_green_frr"],
    })

_add_row("1. Raw → Raw (Чемпион s24c)", sum_v2["ensembles"]["raw_on_raw"], None)
_add_row("2. [v1] 100% Auto-Crop v1 → AC v1 (до фикса)", sum_v1["ensembles"]["autocrop_on_autocrop"], sum_v1["bootstrap_vs_raw_ensemble"]["autocrop_on_autocrop"])
_add_row("3. [v2] Raw → Auto-Crop v2 (Mismatch)", sum_v2["ensembles"]["raw_on_autocrop_v2"], sum_v2["bootstrap_vs_raw_ensemble"]["raw_on_autocrop_v2"])
_add_row("4. [v2] Adaptive Auto-Crop v2 → AC v2", sum_v2["ensembles"]["autocrop_v2_on_autocrop_v2"], sum_v2["bootstrap_vs_raw_ensemble"]["autocrop_v2_on_autocrop_v2"])
_add_row("5. [v2] Adaptive Auto-Crop v2 → Raw", sum_v2["ensembles"]["autocrop_v2_on_raw"], sum_v2["bootstrap_vs_raw_ensemble"]["autocrop_v2_on_raw"])
_add_row("6. [v2] Mixed v2 → Raw", sum_v2["ensembles"]["mixed_v2_on_raw"], sum_v2["bootstrap_vs_raw_ensemble"]["mixed_v2_on_raw"])
_add_row("7. [v2] Mixed v2 → Auto-Crop v2", sum_v2["ensembles"]["mixed_v2_on_autocrop_v2"], sum_v2["bootstrap_vs_raw_ensemble"]["mixed_v2_on_autocrop_v2"])
_add_row("8. [v2] Mixed v2 → 2-View TTA", sum_v2["ensembles"]["mixed_v2_on_2view_tta"], sum_v2["bootstrap_vs_raw_ensemble"]["mixed_v2_on_2view_tta"])

df_summary = pd.DataFrame(rows)
display(df_summary)
"""
    ),
    md_cell(
        """## 4. Визуализация: эффект фикса (`v1 → v2`), матрица масштабов и разбивка `Дальние (2 006) vs Макро (4 918)`
"""
    ),
    code_cell(
        """# Fig 1: v1 -> v2 recovery and direct comparison vs Raw champion
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))

bar_specs = [
    ("Raw → Raw\\n(Чемпион)", sum_v2["ensembles"]["raw_on_raw"], "#2b5c8f"),
    ("Auto-Crop v1\\n(до фикса 99.9%)", sum_v1["ensembles"]["autocrop_on_autocrop"], "#d95f02"),
    ("Auto-Crop v2\\n(фикс 29%)", sum_v2["ensembles"]["autocrop_v2_on_autocrop_v2"], "#e6ab02"),
    ("Mixed v2\\n→ 2-View TTA", sum_v2["ensembles"]["mixed_v2_on_2view_tta"], "#1b9e77"),
]

labels = [b[0] for b in bar_specs]
sub_f1s = [b[1]["overall"]["subtype_macro_f1"] for b in bar_specs]
tri_aucs = [b[1]["overall"]["triage_binary_roc_auc"] for b in bar_specs]
mel_reds = [b[1]["calibration_and_triage"]["frozen_thresh_mel_red_recall"] for b in bar_specs]
ben_specs = [b[1]["calibration_and_triage"]["frozen_thresh_benign_non_red_spec"] for b in bar_specs]

x = np.arange(len(labels))
w = 0.36
b1 = ax1.bar(x - w/2, sub_f1s, width=w, label="Subtype Macro-F1", color="#2b5c8f")
b2 = ax1.bar(x + w/2, tri_aucs, width=w, label="Triage ROC-AUC", color="#1b9e77")
for b in list(b1) + list(b2):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008, f"{b.get_height():.4f}", ha="center", fontsize=8)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylim(0.55, 0.98)
ax1.set_title("Эффект фикса v1 → v2: Subtype Macro-F1 и Triage AUC", fontweight="bold")
ax1.legend(loc="lower right")

b3 = ax2.bar(x - w/2, mel_reds, width=w, label="Melanoma Red Recall", color="#c0392b")
b4 = ax2.bar(x + w/2, ben_specs, width=w, label="Benign Non-Red Specificity", color="#2980b9")
for b in list(b3) + list(b4):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", fontsize=8)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylim(0.50, 0.92)
ax2.set_title("Клинический баланс: Melanoma Red Recall vs Benign Specificity", fontweight="bold")
ax2.legend(loc="lower right")

plt.suptitle("Рис. 1. Сравнение ансамблей (ConvNeXt + Swin + DINOv2, n = 6 924 OOF)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(V2_DIR / "fig1_v1_vs_v2_vs_raw.png", dpi=150, bbox_inches="tight")
plt.show()

# Fig 2: Cross-scale heatmap for v2 + Stratified Distant (2,006) vs Macro (4,918)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.6))

mat_f1_v2 = np.array([
    [sum_v2["ensembles"]["raw_on_raw"]["overall"]["subtype_macro_f1"],
     sum_v2["ensembles"]["raw_on_autocrop_v2"]["overall"]["subtype_macro_f1"],
     np.nan],
    [sum_v2["ensembles"]["autocrop_v2_on_raw"]["overall"]["subtype_macro_f1"],
     sum_v2["ensembles"]["autocrop_v2_on_autocrop_v2"]["overall"]["subtype_macro_f1"],
     np.nan],
    [sum_v2["ensembles"]["mixed_v2_on_raw"]["overall"]["subtype_macro_f1"],
     sum_v2["ensembles"]["mixed_v2_on_autocrop_v2"]["overall"]["subtype_macro_f1"],
     sum_v2["ensembles"]["mixed_v2_on_2view_tta"]["overall"]["subtype_macro_f1"]],
])
sns.heatmap(mat_f1_v2, annot=True, fmt=".4f", cmap="YlGnBu", vmin=0.66, vmax=0.695,
            xticklabels=["Eval: Raw", "Eval: Auto-Crop v2", "Eval: 2-View TTA"],
            yticklabels=["Train: Raw (s24c)", "Train: Auto-Crop v2", "Train: Mixed v2"],
            ax=ax1, cbar_kws={"label": "Sub Macro-F1"})
ax1.set_title("Матрица v2: Subtype Macro-F1 (Train × Eval View)", fontweight="bold")

reg_modes = [
    ("raw_on_raw", "Raw → Raw", "#2b5c8f"),
    ("autocrop_v2_on_autocrop_v2", "Auto-Crop v2 → AC v2", "#e6ab02"),
    ("mixed_v2_on_2view_tta", "Mixed v2 → 2-View TTA", "#1b9e77"),
]
xr = np.arange(2)
wr = 0.25
for i, (mk, ml, col) in enumerate(reg_modes):
    vals = [
        sum_v2["ensembles"][mk]["by_regime"]["distant_auto_cropped"]["subtype_macro_f1"],
        sum_v2["ensembles"][mk]["by_regime"]["macro_already_centered"]["subtype_macro_f1"],
    ]
    bars = ax2.bar(xr + (i - 1) * wr, vals, width=wr, label=ml, color=col)
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f"{bar.get_height():.4f}", ha="center", fontsize=8)
ax2.set_xticks(xr)
ax2.set_xticklabels(["Дальние / мелкие (n=2 006)", "Макро-кадры (n=4 918)"], fontsize=9.5)
ax2.set_ylim(0.58, 0.74)
ax2.set_ylabel("Subtype Macro-F1")
ax2.set_title("Разбивка по типу кадра: Дальние vs Макро", fontweight="bold")
ax2.legend(loc="lower right", fontsize=8.5)

plt.suptitle("Рис. 2. Кросс-масштабная устойчивость v2 и сравнение на дальних vs макро кадрах", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(V2_DIR / "fig2_cross_scale_and_regime_v2.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 5. Парный `Cluster Bootstrap (B = 1 000, 6 122 кластеров)` против `Raw`-чемпиона (`v2`)
"""
    ),
    code_cell(
        """cand_order = [
    ("mixed_v2_on_2view_tta", "Mixed v2 → 2-View TTA"),
    ("mixed_v2_on_raw", "Mixed v2 → Raw"),
    ("mixed_v2_on_autocrop_v2", "Mixed v2 → Auto-Crop v2"),
    ("autocrop_v2_on_autocrop_v2", "Adaptive Auto-Crop v2 → AC v2"),
    ("autocrop_v2_on_raw", "Adaptive Auto-Crop v2 → Raw"),
    ("raw_on_autocrop_v2", "Raw → Auto-Crop v2 (Mismatch)"),
]
metrics_to_plot = [
    ("delta_sub_macro_f1", "Δ Subtype Macro-F1 (п.п.)"),
    ("delta_triage_auc", "Δ Triage ROC-AUC (п.п.)"),
    ("delta_mel_recall", "Δ Melanoma Recall (п.п.)"),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
y_pos = np.arange(len(cand_order))
for ax, (mf, mt) in zip(axes, metrics_to_plot):
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    for idx, (ck, cl) in enumerate(cand_order):
        st = sum_v2["bootstrap_vs_raw_ensemble"][ck][mf]
        d, lo, hi, pv = st["delta_pp"], st["ci95_low_pp"], st["ci95_high_pp"], st["p_value"]
        col = "#1b9e77" if lo > 0 else ("#d95f02" if hi < 0 else "#4c72b0")
        ax.errorbar(d, idx, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6)
        ax.text(hi + 0.15, idx, f"{d:+.2f} (p={pv:.3f})", va="center", fontsize=8)
    ax.set_title(mt, fontweight="bold")
    ax.set_xlabel("Разница vs Raw-чемпион (п.п.)")

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([lbl for _, lbl in cand_order], fontsize=9.5)
axes[0].invert_yaxis()
plt.suptitle("Рис. 3. Парный Cluster Bootstrap (v2, B=1000, 6 122 кластеров) vs Raw-чемпион", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(V2_DIR / "fig3_cluster_bootstrap_v2.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 6. Итоговый научно-инженерный вывод (для решения по боевой модели)

1. **Фикс порога локализации (`v1 → v2`) полностью подтвердил диагноз:**
   - Сохранение `71.03%` макро-кадров нетронутыми подняло `Auto-Crop`-ансамбль на **`+7.08 п.п.`** по `Sub Macro-F1` (`0.6127 → 0.6835`), на **`+2.81 п.п.`** по `Triage AUC` (`0.8912 → 0.9193`) и на **`+8.39 п.п.`** по `Benign Specificity` (`56.91% → 65.30%`), полностью устранив деградацию при кросс-масштабном инференсе.
2. **Даже после идеального фикса `Auto-Crop v2` не превосходит `Raw`-ансамбль (`s24c`) по общим метрикам `Dev Pool (6 924)`:**
   - `Raw → Raw`: `Sub F1 = 0.6898` (`patient_id = 0.7353`), `Triage F1 = 0.8058`, `Triage AUC = 0.9216`, `Benign Spec = 67.23%`, **`106 мс` CPU**.
   - `Auto-Crop v2 → AC v2`: `Sub F1 = 0.6835` (`Δ = -0.59 п.п., p = 0.242`), `Triage F1 = 0.7972` (`p = 0.032`), `Triage AUC = 0.9193` (`p = 0.128`), `Mel Red Recall = 82.84%` (`+1.73 п.п.`).
   - **`Mixed v2 → 2-View TTA`**: практически **паритет** с `Raw` по `Sub F1 = 0.6894` (`p = 0.958`) и `Triage AUC = 0.9215` (`p = 0.972`), при более высоком **`Melanoma Red Recall = 83.02%`** (`+1.91 п.п.`, `Mel Green FRR 16.81% → 15.08%`) и **полной инвариантности к масштабу**.
3. **Матрица выбора боевой модели перед `Phase 4`:**
   - **Вариант 1 (Рекомендуемый для `v1.0` CPU VPS):** оставить текущий замороженный **`Raw`-ансамбль (`model.onnx`, `106 мс` CPU)** как основную боевую модель (максимальный `Sub F1 = 0.6898 / 0.7353`, `Triage F1 = 0.8058`, `AUC = 0.9216`, `Benign Spec = 67.23%`, простейший 1-проходный пайплайн без задержки локализатора на макро-фото).
   - **Вариант 2 (Если приоритет — максимальная защита от дальних кадров и `+1.9 п.п.` `Melanoma Red Recall`):** переобучить и экспортировать в `model.onnx` **`Mixed v2`** и запускать `2-View TTA` (только когда `CaptureAdvisor` / `PatchLocalizer v2` фиксирует дальний кадр `distant_auto_cropped`, а на макро-кадрах — 1 проход `Raw`).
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
