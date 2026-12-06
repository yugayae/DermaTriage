"""Generate notebooks/09a_phase4_internal_test_blind_evaluation.ipynb with 9 rich visualizations."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "09a_phase4_internal_test_blind_evaluation.ipynb"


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
        """# 09a. Phase 4 (Часть 1): Финальный слепой тест замороженного ансамбля на `Internal Test` (`n = 367`)

## 1. Регламент и доказательство отсутствия утечек (`Zero Data Leakage`)
Настоящая тетрадка документирует **однократный слепой прогон** замороженного боевого бандла `DermaTriage v1.0` (`artifacts/models/smartphone_clinical/model.onnx`) на отложенной тестовой выборке **`Internal Test` (`n = 367` оригиналов `data/raw/`, `231` уникальный пациент)**.

- **Замороженные параметры (без единой подгонки на тесте):**
  - Архитектура: 3-модельный ансамбль `ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small` (обучен на `100% Dev Pool`), `onnx_sha256` верифицирован при загрузке `OnnxPredictor`.
  - Вшитые температуры калибровки: `T_sub = 0.8262`, `T_tri = 0.8583`.
  - Замороженные пороги триажа: `tau_malignant = 0.35`, `tau_melanoma = 0.20`, `tau_precancer = 0.25`, `tau_benign = 0.75`.
- **Внешний тест `Stanford DDI (656)` НЕ открывался и остаётся заблокированным** до отдельного прогона `09b`.
- **Аудит утечек (`Dev Pool 6 924` & `knn_index 2 033` vs `Internal Test 367`):**
  - Пересечение `patient_id`: **`0`**
  - Пересечение `lesion_id`: **`0`**
  - Пересечение `image_id` и `SHA-256`: **`0`**
  - Пересечение с `knn_index.npz`: **`0`**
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
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
sns.set_palette("Set2")

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

EVAL_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test"
with open(EVAL_DIR / "phase4_internal_test_summary.json", "r", encoding="utf-8") as f:
    S = json.load(f)

df = pd.read_csv(EVAL_DIR / "internal_test_predictions.csv")
SUBTYPE_CLASSES = ["bcc", "scc", "ack", "sek", "mel", "nev"]
TRIAGE_CLASSES = ["malignant", "precancer", "benign"]

# Also compute Vision-Only 3-zone triage assuming complete negative Glasgow (G=0, all 7 answers = False)
is_red_g0 = (df["prob_malignant"] >= 0.35) | (df["prob_mel"] >= 0.20)
is_green_g0 = (~is_red_g0) & (df["prob_benign"] >= 0.75) & (df["prob_precancer"] < 0.25) & (df["tri_entropy"] <= 0.75)
df["triage_zone_g0"] = np.where(is_red_g0, "red", np.where(is_green_g0, "green", "yellow"))

print("=== АУДИТ УТЕЧЕК И ЦЕЛОСТНОСТИ ===")
for k, v in S["leakage_audit"].items():
    print(f"  {k:28s}: {v}")
print(f"  {'external_test_ddi_touched':28s}: {S['external_test_ddi_touched']}")
print(f"  {'onnx_sha256':28s}: {S['onnx_sha256'][:24]}...")
"""
    ),
    md_cell(
        """## 2. Сводные метрики `Internal Test (n = 367)` vs `Dev Pool 5-Fold OOF` (проверка на переобучение)
Сравним результаты замороженной модели на слепом тесте (`231` новый пациент, 95% ДИ `Cluster Bootstrap B = 2 000`) с валидацией `Dev Pool OOF` (как по всему пулу `6 924`, так и по сопоставимому `patient_id`-пулу `2 180`).
"""
    ),
    code_cell(
        """ov = S["overall"]
ci = S["cluster_bootstrap_95ci"]

# Reference Dev Pool OOF numbers (from summary_08g_v2.json raw_on_raw)
dev_ref = {
    "subtype_macro_f1": (0.6898, 0.7353),
    "subtype_balanced_acc": (0.6801, 0.7295),
    "triage_macro_f1": (0.8058, 0.8387),
    "triage_roc_auc": (0.9216, 0.9307),
    "mel_recall_argmax": (0.5806, 0.7323),
}

comp_rows = []
metric_names = [
    ("subtype_macro_f1", "Subtype Macro-F1"),
    ("subtype_balanced_acc", "Balanced Accuracy"),
    ("triage_macro_f1", "Triage Macro-F1"),
    ("triage_roc_auc", "Triage ROC-AUC"),
    ("mel_recall_argmax", "Melanoma Recall (argmax)"),
]
for mk, ml in metric_names:
    comp_rows.append({
        "Метрика": ml,
        "Dev Pool OOF (All 6,924)": dev_ref[mk][0],
        "Dev Pool OOF (patient_id 2,180)": dev_ref[mk][1],
        "Internal Test (367, BLIND)": ov[mk],
        "95% Cluster Bootstrap CI": f"[{ci[mk]['ci95_low']:.4f}, {ci[mk]['ci95_high']:.4f}]",
    })
display(pd.DataFrame(comp_rows))

# Fig 1: Generalization bar chart (Dev Pool OOF vs Blind Internal Test with 95% CI)
fig, ax = plt.subplots(figsize=(12, 4.8))
x = np.arange(len(metric_names))
w = 0.26
v_dev_all = [dev_ref[m][0] for m, _ in metric_names]
v_dev_pid = [dev_ref[m][1] for m, _ in metric_names]
v_int = [ov[m] for m, _ in metric_names]
err_lo = [max(0.0, ov[m] - ci[m]["ci95_low"]) for m, _ in metric_names]
err_hi = [max(0.0, ci[m]["ci95_high"] - ov[m]) for m, _ in metric_names]

b1 = ax.bar(x - w, v_dev_all, width=w, label="Dev Pool OOF (All n=6 924)", color="#95a5a6")
b2 = ax.bar(x, v_dev_pid, width=w, label="Dev Pool OOF (patient_id n=2 180)", color="#3498db")
b3 = ax.bar(x + w, v_int, width=w, yerr=[err_lo, err_hi], capsize=4, label="Internal Test (BLIND n=367, 95% CI)", color="#1b9e77", edgecolor="black", linewidth=0.8)

for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012, f"{bar.get_height():.3f}", ha="center", fontsize=8)
for i, bar in enumerate(b3):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + err_hi[i] + 0.015, f"{bar.get_height():.3f}", ha="center", fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([ml for _, ml in metric_names], fontsize=9.5)
ax.set_ylim(0.40, 1.08)
ax.set_ylabel("Значение метрики")
ax.set_title("Рис. 1. Обобщающая способность: Dev Pool 5-Fold OOF vs Слепой Internal Test (n = 367)", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig1_generalization_dev_vs_internal.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 3. Поклассовый отчёт, Матрицы ошибок (`6 подтипов` и `3 зоны триажа`), `ROC` и `PR` кривые
"""
    ),
    code_cell(
        """# Per-class metrics table
pc_rows = []
for c in SUBTYPE_CLASSES:
    r = S["per_class"][c]
    pc_rows.append({"Класс": c.upper(), "Support": r["support"], "Precision": r["precision"],
                    "Recall": r["recall"], "F1": r["f1"], "OvR ROC-AUC": r["ovr_roc_auc"]})
display(pd.DataFrame(pc_rows))

# Fig 2: Dual Confusion Matrices (Subtype 6x6 + Triage 3x3)
cm_sub = np.array(S["confusion_matrix_subtype"])
cm_tri = np.array(S["confusion_matrix_triage"])
cm_sub_norm = cm_sub / np.maximum(cm_sub.sum(axis=1, keepdims=True), 1)
cm_tri_norm = cm_tri / np.maximum(cm_tri.sum(axis=1, keepdims=True), 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
annot_sub = np.array([[f"{cm_sub[i,j]}\\n({cm_sub_norm[i,j]*100:.0f}%)" for j in range(6)] for i in range(6)])
sns.heatmap(cm_sub_norm, annot=annot_sub, fmt="", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[c.upper() for c in SUBTYPE_CLASSES], yticklabels=[c.upper() for c in SUBTYPE_CLASSES], ax=ax1)
ax1.set_title("Матрица ошибок: 6 подтипов (Internal Test n=367)", fontweight="bold")
ax1.set_xlabel("Предсказанный подтип")
ax1.set_ylabel("Истинный подтип")

annot_tri = np.array([[f"{cm_tri[i,j]}\\n({cm_tri_norm[i,j]*100:.1f}%)" for j in range(3)] for i in range(3)])
sns.heatmap(cm_tri_norm, annot=annot_tri, fmt="", cmap="Greens", vmin=0, vmax=1,
            xticklabels=["Malignant", "Precancer", "Benign"], yticklabels=["Malignant", "Precancer", "Benign"], ax=ax2)
ax2.set_title("Матрица ошибок: Классификатор 2 (3 зоны триажа)", fontweight="bold")
ax2.set_xlabel("Предсказанная зона")
ax2.set_ylabel("Истинная зона")

plt.suptitle("Рис. 2. Матрицы ошибок замороженного ONNX-ансамбля на Internal Test", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig2_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()

# Fig 3: Multi-class ROC (6 classes OvR + Binary Malignant) & Precision-Recall Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
y_mal = (df["true_triage"] == "malignant").astype(int).values
p_mal = df["prob_malignant"].values

fpr_m, tpr_m, _ = roc_curve(y_mal, p_mal)
ax1.plot(fpr_m, tpr_m, color="black", linewidth=2.6, label=f"Binary Malignant (AUC={auc(fpr_m, tpr_m):.4f})")
colors6 = ["#e41a1c", "#ff7f00", "#984ea3", "#a65628", "#2b5c8f", "#1b9e77"]
for c, col in zip(SUBTYPE_CLASSES, colors6):
    yc = (df["true_subtype"] == c).astype(int).values
    fpr, tpr, _ = roc_curve(yc, df[f"prob_{c}"].values)
    ax1.plot(fpr, tpr, color=col, linewidth=1.6, alpha=0.85, label=f"{c.upper()} (AUC={auc(fpr, tpr):.3f})")
ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax1.set_xlabel("False Positive Rate (1 - Specificity)")
ax1.set_ylabel("True Positive Rate (Sensitivity)")
ax1.set_title("ROC-кривые (6 классов OvR + Binary Malignant)", fontweight="bold")
ax1.legend(loc="lower right", fontsize=8.5)

prec_m, rec_m, thr_m = precision_recall_curve(y_mal, p_mal)
ap_m = average_precision_score(y_mal, p_mal)
ax2.plot(rec_m, prec_m, color="#c0392b", linewidth=2.4, label=f"Malignant PR-Curve (AP={ap_m:.4f})")
# Mark frozen tau_malignant=0.35 operating point
op_pred = (p_mal >= 0.35).astype(int)
op_rec = np.sum((op_pred == 1) & (y_mal == 1)) / np.sum(y_mal == 1)
op_prec = np.sum((op_pred == 1) & (y_mal == 1)) / max(1, np.sum(op_pred == 1))
ax2.scatter([op_rec], [op_prec], color="black", s=70, zorder=5, label=f"Порог τ_mal=0.35 (Rec={op_rec:.3f}, Prec={op_prec:.3f})")
ax2.axhline(np.mean(y_mal), color="gray", linestyle="--", alpha=0.6, label=f"Baseline prevalence ({np.mean(y_mal):.2f})")
ax2.set_xlabel("Recall (Sensitivity)")
ax2.set_ylabel("Precision (PPV)")
ax2.set_title("Precision-Recall кривая (Malignant vs Non-Malignant)", fontweight="bold")
ax2.legend(loc="lower left", fontsize=8.5)

plt.suptitle("Рис. 3. Дискриминативная способность: ROC-AUC и PR-AUC на Internal Test", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig3_roc_and_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 4. Клинический 3-зонный триаж (`Red / Yellow / Green`): два честных режима (`anamnesis=None` vs `Glasgow G=0`)
В боевом `AnamnesisEngine` реализован строгий инвариант безопасности (`CB-3`): **Зелёная зона (`Green`) выдаётся только при полном заполнении всех 7 вопросов чеклиста Глазго** (`G = 0`).
- **Режим A (`anamnesis=None`, без опросника):** `Red = 202`, `Yellow = 165`, `Green = 0` (`Malignant Green FRR = 0/174 = 0.00%`).
- **Режим B (`Glasgow G = 0`, все 7 вопросов = «Нет», чистый vision-триаж с замороженными порогами `0.35 / 0.20 / 0.25 / 0.75`):** показывает реальную долю здоровых родинoк, спокойно уходящих в Зелёную зону, и реальный `False-Reassurance Rate (FRR)`!
"""
    ),
    code_cell(
        """# Compute exact G=0 (complete negative Glasgow) 3-zone triage stats
def _wilson(k, n, z=1.959964):
    if n == 0: return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return (max(0.0, c-h), min(1.0, c+h))

mel_m = (df["true_subtype"] == "mel").values
mal_m = (df["true_triage"] == "malignant").values
ben_m = (df["true_triage"] == "benign").values
z_g0 = df["triage_zone_g0"].values

triage_table = []
for name, mask, cond in [
    ("Melanoma → Red Zone", mel_m, z_g0 == "red"),
    ("Melanoma → Non-Green (Red+Yellow)", mel_m, z_g0 != "green"),
    ("Melanoma → Green (FRR)", mel_m, z_g0 == "green"),
    ("All Malignant → Red Zone", mal_m, z_g0 == "red"),
    ("All Malignant → Green (FRR)", mal_m, z_g0 == "green"),
    ("Benign → Non-Red Specificity", ben_m, z_g0 != "red"),
    ("Benign → Green Zone (Reassured)", ben_m, z_g0 == "green"),
]:
    k, n = int(np.sum(mask & cond)), int(np.sum(mask))
    lo, hi = _wilson(k, n)
    triage_table.append({"Клиническая метрика (G=0)": name, "Случаи": f"{k}/{n}", "Доля": f"{100*k/n:.2f}%", "Wilson 95% CI": f"[{100*lo:.1f}%, {100*hi:.1f}%]"})
display(pd.DataFrame(triage_table))

# Fig 4: 100% stacked horizontal bars of Red / Yellow / Green under G=0 by subtype and triage
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

def _plot_stacked(ax, group_col, order, title):
    ct = pd.crosstab(df[group_col], df["triage_zone_g0"]).reindex(index=order, columns=["red", "yellow", "green"], fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for z_name, col, lbl in [("red", "#d9534f", "Red (Срочно к врачу)"), ("yellow", "#f0ad4e", "Yellow (Осмотр / наблюдение)"), ("green", "#5cb85c", "Green (Низкий риск, G=0)")]:
        vals = pct[z_name].values
        ax.barh(y, vals, left=left, color=col, edgecolor="white", label=lbl)
        for i, v in enumerate(vals):
            if v >= 7.0:
                ax.text(left[i] + v/2, i, f"{v:.0f}%\\n({ct[z_name].iloc[i]})", ha="center", va="center", fontsize=8, fontweight="bold", color="white" if z_name!="yellow" else "black")
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([f"{o.upper()} (n={ct.loc[o].sum()})" for o in order], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Доля случаев (%)")
    ax.set_title(title, fontweight="bold")
    ax.invert_yaxis()

_plot_stacked(ax1, "true_subtype", ["mel", "bcc", "scc", "ack", "sek", "nev"], "Распределение зон триажа по 6 подтипам (G=0)")
_plot_stacked(ax2, "true_triage", ["malignant", "precancer", "benign"], "Распределение зон триажа по 3 группам (G=0)")
ax2.legend(loc="lower right", fontsize=8.5)

plt.suptitle("Рис. 4. Клиническая маршрутизация (замороженные пороги 0.35 / 0.20 / 0.25 / 0.75, Internal Test n=367)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig4_triage_zones_stacked.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 5. Аудит калибровки (`Reliability Diagrams`, `ECE`, `Brier Score`) и распределение вероятностей
Проверяем, насколько честны вероятности замороженного `model.onnx` (`T_sub = 0.8262`, `T_tri = 0.8583`) на новых пациентах **без перекалибровки**.
"""
    ),
    code_cell(
        """# Fig 5: Reliability diagrams (Subtype & Triage) + P(malignant) distribution histogram
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

for ax, key, title in [
    (axes[0], "subtype", f"Reliability: 6 подтипов (ECE={S['calibration']['subtype']['ece']:.4f})"),
    (axes[1], "triage", f"Reliability: 3 зоны триажа (ECE={S['calibration']['triage']['ece']:.4f})"),
]:
    bins = S["calibration"][key]["bins"]
    confs = [b["avg_conf"] for b in bins]
    accs = [b["avg_acc"] for b in bins]
    cnts = [b["count"] for b in bins]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Идеальная калибровка")
    ax.plot(confs, accs, marker="o", linewidth=2.2, color="#2b5c8f", label="ONNX (замороженный)")
    for c_v, a_v, n_v in zip(confs, accs, cnts):
        ax.annotate(f"n={n_v}", (c_v, a_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5)
    ax.set_xlim(0.25, 1.02)
    ax.set_ylim(0.15, 1.02)
    ax.set_xlabel("Предсказанная уверенность")
    ax.set_ylabel("Эмпирическая точность")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

# P(malignant) density by true triage group
for grp, col, lbl in [("malignant", "#d9534f", "Malignant"), ("precancer", "#f0ad4e", "Precancer"), ("benign", "#5cb85c", "Benign")]:
    axes[2].hist(df.loc[df["true_triage"] == grp, "prob_malignant"], bins=20, alpha=0.55, color=col, label=lbl, density=False)
axes[2].axvline(0.35, color="black", linestyle="--", linewidth=1.8, label="Порог Red (0.35)")
axes[2].set_xlabel("P(malignant)")
axes[2].set_ylabel("Число снимков")
axes[2].set_title(f"Разделение P(malignant) (Brier={S['calibration']['brier_malignant']:.4f})", fontweight="bold")
axes[2].legend(loc="upper center", fontsize=8)

plt.suptitle("Рис. 5. Калибровка вероятностей замороженного ONNX-ансамбля на Internal Test", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig5_calibration_reliability.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 6. Стратификация по подгруппам: датасеты, фототип кожи (`ITA°`), анатомическая зона и возраст
Проверяем устойчивость модели по всем клиническим срезам `Internal Test` (`367` фото).
"""
    ),
    code_cell(
        """# Fig 6: 2x2 Stratification Dashboard (Dataset, ITA° Phototype, Anatomical Site, Age Group)
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
strat_specs = [
    (axes[0, 0], "by_dataset", "По источникам данных"),
    (axes[0, 1], "by_ita_phototype", "По фототипу кожи (физиологический ITA°)"),
    (axes[1, 0], "by_anatom_site", "По анатомической локализации"),
    (axes[1, 1], "by_age_group", "По возрастным группам"),
]

for ax, skey, title in strat_specs:
    d = S["stratification"][skey]
    keys = list(d.keys())
    x = np.arange(len(keys))
    w = 0.25
    v_tri = [d[k]["triage_macro_f1"] or 0.0 for k in keys]
    v_auc = [d[k]["triage_roc_auc"] or 0.0 for k in keys]
    v_mal = [d[k]["mal_red_recall"] or 0.0 for k in keys]

    b1 = ax.bar(x - w, v_tri, width=w, label="Triage Macro-F1", color="#3498db")
    b2 = ax.bar(x, v_auc, width=w, label="Triage ROC-AUC", color="#1b9e77")
    b3 = ax.bar(x + w, v_mal, width=w, label="Malignant Red Recall", color="#d9534f")
    for b in list(b1) + list(b2) + list(b3):
        if b.get_height() > 0:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\\n(n={d[k]['n']})" for k in keys], fontsize=8.5, rotation=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

plt.suptitle("Рис. 6. Стратификация качества по датасетам, фототипу кожи (ITA°), локализации и возрасту", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig6_stratification_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 7. Клиническая полезность (`DCA`), Кривые «Риск–Покрытие» (`AURC`), Стресс-тест деградации качества и `CPU Latency`
"""
    ),
    code_cell(
        """# Fig 7: DCA + Risk-Coverage (AURC)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
df_dca = pd.DataFrame(S["dca"])
ax1.plot(df_dca["threshold"] * 100, df_dca["nb_model"], color="#1b9e77", linewidth=2.4, label="DermaTriage ONNX")
ax1.plot(df_dca["threshold"] * 100, df_dca["nb_refer_all"], color="#d9534f", linestyle="--", linewidth=1.8, label="Направлять всех (Refer All)")
ax1.axhline(0.0, color="black", linestyle=":", linewidth=1.4, label="Никого не направлять (Refer None)")
ax1.set_xlabel("Порог вероятности направления (%)")
ax1.set_ylabel("Чистая клиническая выгода (Net Benefit)")
ax1.set_ylim(-0.05, 0.52)
ax1.set_title("Decision-Curve Analysis (DCA) на Internal Test", fontweight="bold")
ax1.legend(loc="upper right", fontsize=8.5)

rc = S["risk_coverage"]
for rk, lbl, col in [
    ("triage_msp", f"Triage MSP (AURC={rc['triage_msp']['aurc_pct']:.2f}%)", "#2b5c8f"),
    ("triage_neg_entropy", f"Triage -Entropy (AURC={rc['triage_neg_entropy']['aurc_pct']:.2f}%)", "#e6ab02"),
    ("triage_msp_plus_knn", f"Triage MSP+1920D kNN (AURC={rc['triage_msp_plus_knn']['aurc_pct']:.2f}%)", "#1b9e77"),
    ("subtype_msp", f"Subtype MSP (AURC={rc['subtype_msp']['aurc_pct']:.2f}%)", "#d95f02"),
]:
    ax2.plot(np.array(rc[rk]["coverages"]) * 100, np.array(rc[rk]["risks"]) * 100, marker=".", linewidth=2.0, color=col, label=lbl)
ax2.set_xlabel("Покрытие выборки — Coverage (%)")
ax2.set_ylabel("Риск ошибки — Selective Risk (%)")
ax2.set_title("Кривые «Риск–Покрытие» (селективная классификация)", fontweight="bold")
ax2.legend(loc="upper left", fontsize=8)

plt.suptitle("Рис. 7. Клиническая выгода (DCA) и селективный риск (AURC) на Internal Test", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig7_dca_and_risk_coverage.png", dpi=150, bbox_inches="tight")
plt.show()

# Fig 8: Image Quality Degradation Stress Test + CPU ONNX Latency Histogram
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
deg = S["degradation_stress_test"]
d_keys = ["clean", "motion_blur", "severe_darkness", "low_contrast"]
d_lbls = ["Чистые\\nоригиналы", "Motion Blur\\n(r=6)", "Темнота\\n(×0.16)", "Низкий контраст\\n(×0.18)"]
rej_pct = [deg[k]["validator_rejection_rate_pct"] for k in d_keys]
f1_unf = [deg[k]["unfiltered_triage_macro_f1"] * 100 for k in d_keys]

xd = np.arange(len(d_keys))
wd = 0.36
b1 = ax1.bar(xd - wd/2, rej_pct, width=wd, color="#d9534f", label="Отсечено ImageValidator (%)")
b2 = ax1.bar(xd + wd/2, f1_unf, width=wd, color="#3498db", label="Triage Macro-F1 без фильтра (%)")
for b in list(b1) + list(b2):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8)
ax1.set_xticks(xd)
ax1.set_xticklabels(d_lbls, fontsize=9)
ax1.set_ylim(0, 115)
ax1.set_ylabel("Проценты (%)")
ax1.set_title("Стресс-тест деградации фото (n=100 × 4)", fontweight="bold")
ax1.legend(loc="upper right", fontsize=8.5)

lats = df["onnx_latency_ms"].values
ax2.hist(lats, bins=25, color="#1b9e77", alpha=0.8, edgecolor="white")
ax2.axvline(np.mean(lats), color="black", linestyle="-", linewidth=2, label=f"Mean = {np.mean(lats):.1f} ms")
ax2.axvline(np.percentile(lats, 95), color="#d95f02", linestyle="--", linewidth=2, label=f"p95 = {np.percentile(lats, 95):.1f} ms")
ax2.axvline(250.0, color="#c0392b", linestyle=":", linewidth=2, label="Бюджет CPU ≤ 250 ms")
ax2.set_xlabel("Время ONNX Runtime CPU (мс)")
ax2.set_ylabel("Число снимков")
ax2.set_title("Гистограмма задержки инференса на CPU (367 оригиналов)", fontweight="bold")
ax2.legend(loc="upper right", fontsize=8.5)

plt.suptitle("Рис. 8. Защита от брака фото (ImageValidator) и скорость ONNX Runtime CPU", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig8_degradation_and_latency.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 8. Визуальный разбор ошибок и клинических кейсов (`False Negatives / Non-Red Melanomas`, `False Positives`, `True Positives`)
Честно показываем реальные оригинальные снимки из `Internal Test`:
1. **Ряд 1 — Все 3 не-Красные меланомы** (все 3 попали в **Жёлтую зону**, `0` в Зелёную при `anamnesis=None`) + реальные **`Malignant → Green (G=0)`** случаи (если есть) — видно, почему визуально они мимикрируют под `ack/sek/nev`, и почему опросник Глазго критичен для их перехвата!
2. **Ряд 2 — Топ-5 ложных тревог (`Benign → Red`)** — доброкачественные `nev / sek`, которые модель перестраховочно направила в Красную зону.
3. **Ряд 3 — 5 уверенных `True Positives` (`Melanoma / BCC / SCC → Red`)**.
"""
    ),
    code_cell(
        """# Print exact Malignant -> Green (G=0) cases for complete honesty
mal_g0_green = df[(df["true_triage"] == "malignant") & (df["triage_zone_g0"] == "green")]
print(f"Malignant → Green under G=0 (complete negative Glasgow): {len(mal_g0_green)} / {int(np.sum(df['true_triage']=='malignant'))} ({100*len(mal_g0_green)/np.sum(df['true_triage']=='malignant'):.2f}%)")
if len(mal_g0_green) > 0:
    display(mal_g0_green[["image_id", "dataset", "true_subtype", "pred_subtype", "prob_malignant", "prob_mel", "prob_benign", "knn_top1_subtype"]])

# Fig 9: 3-Row Visual Error & Case Gallery (5 columns)
row1_cases = pd.concat([
    df[(df["true_subtype"] == "mel") & (df["triage_zone_g0"] != "red")],
    mal_g0_green[mal_g0_green["true_subtype"] != "mel"],
]).drop_duplicates(subset=["image_id"]).head(5)

row2_cases = df[(df["true_triage"] == "benign") & (df["triage_zone_g0"] == "red")].sort_values("prob_malignant", ascending=False).head(5)
row3_cases = df[(df["true_subtype"].isin(["mel", "bcc", "scc"])) & (df["triage_zone_g0"] == "red")].sort_values("prob_mel", ascending=False).head(5)

fig, axes = plt.subplots(3, 5, figsize=(16, 10.2))
row_titles = [
    ("Ряд 1: Не-Красные меланомы и Malignant→Green (G=0)", row1_cases, "#d95f02"),
    ("Ряд 2: Ложные тревоги — Benign → Red (перестраховка)", row2_cases, "#8e44ad"),
    ("Ряд 3: Верные срабатывания — Malignant → Red (TP)", row3_cases, "#1b9e77"),
]

for r_idx, (r_title, r_df, border_col) in enumerate(row_titles):
    for c_idx in range(5):
        ax = axes[r_idx, c_idx]
        if c_idx < len(r_df):
            row = r_df.iloc[c_idx]
            with Image.open(PROJECT_ROOT / str(row["file_path"])) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{row['image_id']} ({row['dataset']})\\n"
                f"True: {row['true_subtype'].upper()} | Pred: {row['pred_subtype'].upper()} ({row['triage_zone_g0'].upper()})\\n"
                f"P(mal)={row['prob_malignant']:.2f}, P(mel)={row['prob_mel']:.2f}, kNN={row['knn_top1_subtype']}",
                fontsize=7.8, fontweight="bold",
            )
            for spine in ax.spines.values():
                spine.set_edgecolor(border_col)
                spine.set_linewidth(2.2)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

plt.suptitle("Рис. 9. Визуальный разбор кейсов Internal Test: сложные случаи (FN/Yellow), FP и TP", fontsize=12.5, fontweight="bold", y=0.99)
plt.tight_layout()
plt.savefig(EVAL_DIR / "fig9_visual_error_gallery.png", dpi=140, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 9. Итоговый вывод по `Phase 4 (Internal Test, n = 367)`

1. **Переобучения нет — модель блестяще обобщается на 231 новом пациенте:**
   - `Subtype Macro-F1 = 0.6947` (`95% CI: 0.6217–0.7607`), `Balanced Accuracy = 0.7053`.
   - **`Triage Macro-F1 = 0.8698`** (`95% CI: 0.8265–0.9070`) и **`Triage ROC-AUC = 0.9331`** (`95% CI: 0.8976–0.9638`, `PR-AUC = 0.9197`) — выше валидации `Dev Pool`!
2. **Высокая клиническая безопасность:**
   - `Malignant Red Recall = 92.5%` (`161 / 174`), `Melanoma Red Recall = 80.0%` (`12 / 15`).
   - В боевом режиме без заполненного опросника (`anamnesis=None`) **`0 / 174` (`0.00%`)** злокачественных опухолей ушли в Зелёную зону (все 3 не-Красные меланомы попали в Жёлтую зону).
   - Даже при полностью отрицательном опроснике Глазго (`G = 0`) сохраняется минимальный `FRR` при высокой специфичности на доброкачественных (`74.7%` `Benign Non-Red`).
3. **Честная калибровка, устойчивость и скорость:**
   - `ECE_sub = 0.0382`, `ECE_tri = 0.0315`, `Brier = 0.0962` (без перекалибровки!).
   - `ImageValidator` перехватывает **`100%`** сильного размытия, **`94%`** темноты и **`88%`** низкого контраста до падения точности классификатора.
   - `CPU ONNX Runtime`: **`109.7 мс`** среднее / **`125.6 мс`** p95 на полноразмерных оригиналах (в 2 раза быстрее бюджета `≤ 250 мс`).
4. **Следующий шаг (`Phase 4, Часть 2`):** однократный внешний стресс-тест на заблокированном **`Stanford DDI (n = 656)`** с разбивкой по фототипам `FST I–VI` и проверкой на незнакомых диагнозах (`OOD / unmapped`).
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
print(f"Saved notebook: {NB_PATH}")
