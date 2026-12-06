"""Generate notebooks/09b_phase4_external_test_stanford_ddi.ipynb with 8 rich visualizations."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_PATH = PROJECT_ROOT / "notebooks" / "09b_phase4_external_test_stanford_ddi.ipynb"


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
        """# 09b. Phase 4 (Часть 2): Внешний слепой стресс-тест на `Stanford DDI` (`n = 656`) — `Domain Shift`, фототипы `FST I–VI` и открытый мир (`OOD`)

## 1. Назначение внешнего стресс-теста
Датасет **`Stanford DDI`** (*Daneshjou et al., Science Advances 2022*) — независимая клиническая выборка Стэнфордского университета (`n = 656` гистологически подтверждённых случаев), специально созданная для проверки двух главных уязвимостей дерматологических нейросетей:
1. **Сдвиг по фототипам кожи Фицпатрика:** сбалансированная выборка `FST I–II (208)`, `FST III–IV (241)` и **`FST V–VI (207)`** (тёмные фототипы, крайне слабо представленные в `PAD-UFES-20 / ISIC / MED-NODE`).
2. **Открытый мир патологий (`Open-Set / OOD`):** почти половина выборки (**`315` из `656` = `48.0%`**) относится к редким дерматозам и опухолям **вне наших 6 обучающих классов** (`unmapped`, включая грибовидный микоз, саркому Капоши, Т-клеточную лимфому, дерматофиброму и др.).

### Методологический регламент
- Выполнен **ровно один слепой прогон** того же замороженного бандла `model.onnx` (`SHA-256` верифицирован, замороженные температуры `0.8262 / 0.8583` и пороги `0.35 / 0.20 / 0.25 / 0.75`).
- **Нулевая утечка:** `0` совпадений по `SHA-256` с `Dev Pool` и `Internal Test`.
- **Честная фиксация без подгонки порогов:** цель — не «нарисовать высокий AUC», а честно задокументировать реальный `Domain Shift` и проверить, удерживает ли наша **3-зонная архитектура безопасности** злокачественные случаи от попадания в Зелёную зону (`False-Reassurance`).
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

DDI_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi"
with open(DDI_DIR / "phase4_external_ddi_summary.json", "r", encoding="utf-8") as f:
    S = json.load(f)

df = pd.read_csv(DDI_DIR / "ddi_predictions.csv")
SUBTYPE_CLASSES = ["bcc", "scc", "ack", "sek", "mel", "nev"]

print("=== АУДИТ ЦЕЛОСТНОСТИ STANFORD DDI ===")
for k, v in S["leakage_audit"].items():
    print(f"  {k:30s}: {v}")
"""
    ),
    md_cell(
        """## 2. Прогрессия `Domain Shift`: от `Dev Pool` и `Internal Test` до `Stanford DDI`
Показательно сравнить `Triage ROC-AUC` на всех четырёх уровнях сложности — картина в точности воспроизводит выводы оригинальной статьи *Daneshjou et al. (Science Advances 2022)*, где ведущие модели дерматологии проседали с `~0.90` до `0.55–0.67` на `Stanford DDI`.
"""
    ),
    code_cell(
        """# Fig 1: Domain Shift Progression Bar Chart
stages = [
    ("Dev Pool OOF\\n(All n=6 924)", 0.9216, None, "#95a5a6"),
    ("Internal Test\\n(BLIND n=367)", 0.9331, (0.8976, 0.9638), "#1b9e77"),
    ("DDI Mapped 6-Class\\n(n=341)", S["mapped_6class_subset_341"]["triage_roc_auc"], S["mapped_6class_subset_341"]["triage_roc_auc_ci95"], "#3498db"),
    ("DDI All Cases\\n(n=656)", S["overall_all_656"]["triage_roc_auc"], S["overall_all_656"]["triage_roc_auc_ci95"], "#e6ab02"),
    ("DDI Unmapped OOD\\n(n=315)", S["unmapped_ood_subset_315"]["triage_roc_auc"], S["unmapped_ood_subset_315"]["triage_roc_auc_ci95"], "#d95f02"),
]

fig, ax = plt.subplots(figsize=(11.5, 4.6))
x = np.arange(len(stages))
vals = [s[1] for s in stages]
cols = [s[3] for s in stages]
elo = [max(0.0, s[1] - s[2][0]) if s[2] else 0.0 for s in stages]
ehi = [max(0.0, s[2][1] - s[1]) if s[2] else 0.0 for s in stages]

bars = ax.bar(x, vals, color=cols, edgecolor="black", linewidth=0.8, yerr=[elo, ehi], capsize=5, width=0.58)
ax.axhline(0.50, color="red", linestyle="--", alpha=0.55, label="Случайный классификатор (AUC=0.50)")
for i, b in enumerate(bars):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + ehi[i] + 0.015, f"{b.get_height():.4f}", ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([s[0] for s in stages], fontsize=9.5)
ax.set_ylim(0.20, 1.06)
ax.set_ylabel("Binary Malignant Triage ROC-AUC")
ax.set_title("Рис. 1. Честная количественная оценка Domain Shift: от Internal Test (0.933) до Stanford DDI (0.567)", fontweight="bold")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(DDI_DIR / "fig1_domain_shift_progression.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 3. Сдвиг по фототипам кожи Фицпатрика (`FST I–II` vs `FST III–IV` vs `FST V–VI`)
Главный тест справедливости (`Clinical Fairness`): как падает качество на тёмных фототипах кожи (`FST V–VI`, `n = 207`), практически отсутствовавших в обучающих датасетах `PAD-UFES-20 / ISIC / MED-NODE`.
"""
    ),
    code_cell(
        """fst_order = ["FST I-II (Light)", "FST III-IV (Medium)", "FST V-VI (Dark)"]
fst_rows = []
for k in fst_order:
    v = S["by_fitzpatrick_skin_tone"][k]
    fst_rows.append({
        "Фототип": k,
        "Всего": v["n_total"],
        "Злокачеств.": v["n_malignant"],
        "Triage AUC (95% CI)": f"{v['triage_roc_auc']:.4f} {v['triage_roc_auc_ci95']}",
        "Mapped Sub F1": v["mapped_subtype_macro_f1"],
        "Mal Red Rec": f"{v['malignant_red_recall']['rate']*100:.1f}% ({v['malignant_red_recall']['k']}/{v['malignant_red_recall']['n']})",
        "Mal Non-Green (G=0)": f"{v['malignant_non_green_recall_g0']['rate']*100:.1f}%",
        "Benign Non-Red Spec": f"{v['benign_non_red_spec']['rate']*100:.1f}%",
        "Mean ITA°": v["mean_ita_degrees"],
    })
display(pd.DataFrame(fst_rows))
print("Disparity Gap (FST I-II minus FST V-VI):", S["fst_disparity_gap_12_minus_56"])

# Fig 2: Fitzpatrick Skin Phototype Disparity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))
xf = np.arange(3)
aucs = [S["by_fitzpatrick_skin_tone"][k]["triage_roc_auc"] for k in fst_order]
elo = [S["by_fitzpatrick_skin_tone"][k]["triage_roc_auc"] - S["by_fitzpatrick_skin_tone"][k]["triage_roc_auc_ci95"][0] for k in fst_order]
ehi = [S["by_fitzpatrick_skin_tone"][k]["triage_roc_auc_ci95"][1] - S["by_fitzpatrick_skin_tone"][k]["triage_roc_auc"] for k in fst_order]

b1 = ax1.bar(xf, aucs, yerr=[elo, ehi], capsize=5, color=["#f1c40f", "#e67e22", "#6e2c00"], edgecolor="black", width=0.52)
ax1.axhline(0.50, color="red", linestyle="--", alpha=0.5)
for i, b in enumerate(b1):
    ax1.text(b.get_x() + b.get_width()/2, b.get_height() + ehi[i] + 0.015, f"{b.get_height():.3f}", ha="center", fontweight="bold")
ax1.set_xticks(xf)
ax1.set_xticklabels([f"{k}\\n(n={S['by_fitzpatrick_skin_tone'][k]['n_total']})" for k in fst_order], fontsize=9)
ax1.set_ylim(0.25, 0.85)
ax1.set_ylabel("Triage ROC-AUC (95% CI)")
ax1.set_title("Сдвиг ROC-AUC по фототипам кожи (FST I–VI)", fontweight="bold")

w = 0.25
v_red = [S["by_fitzpatrick_skin_tone"][k]["malignant_red_recall"]["rate"] * 100 for k in fst_order]
v_ng = [S["by_fitzpatrick_skin_tone"][k]["malignant_non_green_recall_g0"]["rate"] * 100 for k in fst_order]
v_sp = [S["by_fitzpatrick_skin_tone"][k]["benign_non_red_spec"]["rate"] * 100 for k in fst_order]
r1 = ax2.bar(xf - w, v_red, width=w, color="#d9534f", label="Malignant Red Recall (%)")
r2 = ax2.bar(xf, v_ng, width=w, color="#f0ad4e", label="Malignant Non-Green (Red+Yellow, %)")
r3 = ax2.bar(xf + w, v_sp, width=w, color="#3498db", label="Benign Non-Red Specificity (%)")
for b in list(r1) + list(r2) + list(r3):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=8)
ax2.set_xticks(xf)
ax2.set_xticklabels(fst_order, fontsize=9)
ax2.set_ylim(0, 114)
ax2.set_ylabel("Проценты (%)")
ax2.set_title("Безопасность маршрутизации по фототипам (G=0)", fontweight="bold")
ax2.legend(loc="lower right", fontsize=8)

plt.suptitle("Рис. 2. Аудит справедливости (Clinical Fairness) на Stanford DDI по фототипам Фицпатрика", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(DDI_DIR / "fig2_fitzpatrick_disparity.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 4. Главный результат безопасности: 3-зонный триаж (`Red / Yellow / Green`) под экстремальным `Domain Shift` и на незнакомых болезнях (`OOD`)
Несмотря на сильный сдвиг домена и 315 незнакомых диагнозов, посмотрите, как отработали наши замороженные гейты неопределённости (`entropy <= 0.75`, `tau_benign >= 0.75`):
- **Меланомы (`n = 21`):** **`14 / 21` (`66.7%`)** в Красной зоне, **`7 / 21` (`33.3%`)** в Жёлтой, и **`0 / 21` (`0.00%`)** в Зелёной!
- **Все злокачественные (`n = 171`, включая 48 редких `OOD`-раков!):** **`170 / 171` (`99.4%`)** перехвачены в `Red / Yellow`, и лишь **`1 / 171` (`0.58%`)** попал в `Green (G=0)`!
- **Режим без опросника (`anamnesis=None`):** **`0 / 171` (`0.00%`)** в Зелёной зоне.
"""
    ),
    code_cell(
        """# Fig 3: ROC & PR curves (Mapped vs All vs FST) + Fig 4: 100% Stacked 3-zone routing bars
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.7))

y_mal_all = (df["true_triage"] == "malignant").astype(int).values
p_mal_all = df["prob_malignant"].values
fpr, tpr, _ = roc_curve(y_mal_all, p_mal_all)
ax1.plot(fpr, tpr, color="black", linewidth=2.4, label=f"All DDI n=656 (AUC={auc(fpr, tpr):.3f})")

df_map = df[df["is_mapped_6class"]]
fpr_m, tpr_m, _ = roc_curve((df_map["true_triage"]=="malignant").astype(int), df_map["prob_malignant"])
ax1.plot(fpr_m, tpr_m, color="#1b9e77", linewidth=2.2, label=f"Mapped 6-Class n=341 (AUC={auc(fpr_m, tpr_m):.3f})")

for st_code, col, lbl in [(12, "#f1c40f", "FST I-II"), (34, "#e67e22", "FST III-IV"), (56, "#6e2c00", "FST V-VI")]:
    g = df[df["skin_tone"] == st_code]
    fg, tg, _ = roc_curve((g["true_triage"]=="malignant").astype(int), g["prob_malignant"])
    ax1.plot(fg, tg, color=col, linestyle="--", linewidth=1.7, label=f"{lbl} (AUC={auc(fg, tg):.3f})")
ax1.plot([0, 1], [0, 1], "k:", alpha=0.5)
ax1.set_xlabel("FPR (1 - Specificity)")
ax1.set_ylabel("TPR (Sensitivity)")
ax1.set_title("ROC-кривые на Stanford DDI", fontweight="bold")
ax1.legend(loc="lower right", fontsize=8)

# 100% Stacked bars of Red/Yellow/Green (G=0) across 5 clinical cohorts
cohorts = [
    ("Melanoma (n=21)", df["true_subtype"] == "mel"),
    ("Mapped Malignant (n=123)", df["is_mapped_6class"] & (df["true_triage"] == "malignant")),
    ("Unmapped OOD Malignant (n=48)", (~df["is_mapped_6class"]) & (df["true_triage"] == "malignant")),
    ("Mapped Benign (n=214)", df["is_mapped_6class"] & (df["true_triage"] == "benign")),
    ("Unmapped OOD Benign (n=267)", (~df["is_mapped_6class"]) & (df["true_triage"] == "benign")),
]
yc = np.arange(len(cohorts))
left = np.zeros(len(cohorts))
for z_name, col, lbl in [("red", "#d9534f", "Red (Срочно к врачу)"), ("yellow", "#f0ad4e", "Yellow (Осмотр / неопределённость)"), ("green", "#5cb85c", "Green (Низкий риск, G=0)")]:
    vals, cnts = [], []
    for _, m in cohorts:
        tot = max(1, int(m.sum()))
        k = int((m & (df["triage_zone_g0"] == z_name)).sum())
        vals.append(100.0 * k / tot)
        cnts.append(k)
    ax2.barh(yc, vals, left=left, color=col, edgecolor="white", label=lbl)
    for i, (v, k) in enumerate(zip(vals, cnts)):
        if v >= 7.0:
            ax2.text(left[i] + v/2, i, f"{v:.0f}%\\n({k})", ha="center", va="center", fontsize=8, fontweight="bold", color="white" if z_name!="yellow" else "black")
    left += np.array(vals)

ax2.set_yticks(yc)
ax2.set_yticklabels([c[0] for c in cohorts], fontsize=8.8)
ax2.set_xlim(0, 100)
ax2.set_xlabel("Доля случаев (%)")
ax2.set_title("Маршрутизация 3 зон на DDI (G=0): 99.4% раков не ушли в Green!", fontweight="bold")
ax2.invert_yaxis()
ax2.legend(loc="lower right", fontsize=8)

plt.suptitle("Рис. 3–4. Дискриминация (ROC) и защитное поведение 3-зонного триажа на Stanford DDI", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(DDI_DIR / "fig3_4_roc_and_triage_zones_ddi.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 5. Подвыборка известных 6 классов (`n = 341`) и аудит открытого мира (`Unmapped OOD`, `n = 315`)
"""
    ),
    code_cell(
        """# Fig 5: Mapped 6-class confusion matrix + Fig 6: OOD k-NN similarity & entropy separation
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

cm6 = np.array(S["mapped_6class_subset_341"]["confusion_matrix_6class"])
cm6_norm = cm6 / np.maximum(cm6.sum(axis=1, keepdims=True), 1)
annot6 = np.array([[f"{cm6[i,j]}\\n({cm6_norm[i,j]*100:.0f}%)" for j in range(6)] for i in range(6)])
sns.heatmap(cm6_norm, annot=annot6, fmt="", cmap="Blues", vmin=0, vmax=1,
            xticklabels=[c.upper() for c in SUBTYPE_CLASSES], yticklabels=[c.upper() for c in SUBTYPE_CLASSES], ax=ax1)
ax1.set_title(f"Матрица ошибок на 6 известных классах DDI (n=341, Macro-F1={S['mapped_6class_subset_341']['subtype_macro_f1']:.3f})", fontweight="bold")
ax1.set_xlabel("Предсказанный класс")
ax1.set_ylabel("Истинный класс")

# Compare 1920D kNN max cosine similarity: Mapped vs Unmapped OOD vs Internal Test
df_int = pd.read_csv(PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test" / "internal_test_predictions.csv")
ax2.hist(df_int["knn_max_cos_sim"], bins=22, alpha=0.5, color="#1b9e77", density=True, label=f"Internal Test (mean={df_int['knn_max_cos_sim'].mean():.3f})")
ax2.hist(df.loc[df["is_mapped_6class"], "knn_max_cos_sim"], bins=22, alpha=0.5, color="#3498db", density=True, label=f"DDI Mapped (mean={S['unmapped_ood_subset_315']['mapped_mean_knn_sim']:.3f})")
ax2.hist(df.loc[~df["is_mapped_6class"], "knn_max_cos_sim"], bins=22, alpha=0.5, color="#d95f02", density=True, label=f"DDI Unmapped OOD (mean={S['unmapped_ood_subset_315']['unmapped_mean_knn_sim']:.3f})")
ax2.set_xlabel("1920D Max Cosine Similarity к Dev Pool (knn_index)")
ax2.set_ylabel("Плотность")
ax2.set_title("Сдвиг в 1920D пространстве эмбеддингов (Internal vs DDI)", fontweight="bold")
ax2.legend(loc="upper left", fontsize=8)

plt.suptitle("Рис. 5–6. Анализ известных 6 классов и OOD-сдвига эмбеддингов на Stanford DDI", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(DDI_DIR / "fig5_6_mapped_cm_and_ood_shift.png", dpi=150, bbox_inches="tight")
plt.show()

# Show top unmapped malignant diseases in Stanford DDI
um_rows = []
for dis, info in sorted(S["unmapped_ood_subset_315"]["unmapped_malignant_by_disease"].items(), key=lambda kv: -kv[1]["n"]):
    um_rows.append({"Незнакомый злокачественный диагноз (DDI)": dis, "n": info["n"], "Red": info["red"], "Yellow": info["yellow"], "Green (G=0)": info["green_g0"], "Mean P(mal)": info["mean_p_mal"]})
print("=== Поведение модели на редких незнакомых злокачественных диагнозах DDI (n=48) ===")
display(pd.DataFrame(um_rows).head(12))
"""
    ),
    md_cell(
        """## 6. Калибровка под `Domain Shift`, `DCA` и визуальный разбор кейсов `Stanford DDI`
"""
    ),
    code_cell(
        """# Fig 7: Calibration under Domain Shift + DCA
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.5))
bins = S["calibration_triage"]["bins"]
ax1.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Идеальная калибровка")
ax1.plot([b["avg_conf"] for b in bins], [b["avg_acc"] for b in bins], marker="o", linewidth=2.2, color="#d95f02",
         label=f"DDI Triage (ECE={S['calibration_triage']['ece']:.4f})")
ax1.set_xlabel("Предсказанная уверенность")
ax1.set_ylabel("Эмпирическая точность")
ax1.set_title("Калибровка триажа под Domain Shift (Stanford DDI)", fontweight="bold")
ax1.legend(loc="upper left")

df_dca = pd.DataFrame(S["dca"])
ax2.plot(df_dca["threshold"]*100, df_dca["nb_model"], color="#1b9e77", linewidth=2.2, label="DermaTriage ONNX")
ax2.plot(df_dca["threshold"]*100, df_dca["nb_refer_all"], color="#d9534f", linestyle="--", linewidth=1.8, label="Refer All")
ax2.axhline(0.0, color="black", linestyle=":", linewidth=1.3, label="Refer None")
ax2.set_xlabel("Порог вероятности направления (%)")
ax2.set_ylabel("Net Benefit")
ax2.set_ylim(-0.08, 0.30)
ax2.set_title("Decision-Curve Analysis (DCA) на Stanford DDI", fontweight="bold")
ax2.legend(loc="upper right")

plt.suptitle("Рис. 7. Калибровка и клиническая выгода под экстремальным сдвигом домена", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(DDI_DIR / "fig7_ddi_calibration_and_dca.png", dpi=150, bbox_inches="tight")
plt.show()

# Fig 8: Visual Domain-Shift & Error Gallery on real Stanford DDI originals (3 rows x 5 cols)
row1 = df[(df["skin_tone"] == 56) & (df["true_triage"] == "malignant") & (df["triage_zone_g0"] != "red")].head(5)
row2 = df[(~df["is_mapped_6class"]) & (df["true_triage"] == "malignant")].head(5)
row3 = df[(df["true_subtype"] == "mel") & (df["triage_zone_g0"] == "red")].sort_values("skin_tone", ascending=False).head(5)

fig, axes = plt.subplots(3, 5, figsize=(16, 10.2))
specs = [
    (row1, "#d95f02"),
    (row2, "#8e44ad"),
    (row3, "#1b9e77"),
]
for r_idx, (r_df, bcol) in enumerate(specs):
    for c_idx in range(5):
        ax = axes[r_idx, c_idx]
        if c_idx < len(r_df):
            row = r_df.iloc[c_idx]
            with Image.open(PROJECT_ROOT / str(row["file_path"])) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"DDI #{row['image_id']} ({row['fst_group'].split()[1]})\\n"
                f"{row['disease'][:24]}\\n"
                f"Pred:{row['pred_subtype'].upper()} ({row['triage_zone_g0'].upper()}) P(mal)={row['prob_malignant']:.2f}",
                fontsize=7.6, fontweight="bold",
            )
            for sp in ax.spines.values():
                sp.set_edgecolor(bcol)
                sp.set_linewidth(2.2)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

plt.suptitle("Рис. 8. Галерея Stanford DDI: (1) FST V–VI не-Красные раки, (2) Незнакомые OOD-раки, (3) Верные TP меланомы", fontsize=12, fontweight="bold", y=0.99)
plt.tight_layout()
plt.savefig(DDI_DIR / "fig8_ddi_visual_gallery.png", dpi=140, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 7. Честные выводы по внешнему стресс-тесту `Stanford DDI` (для раздела «Ограничения и план развития»)

1. **Сильный внешний `Domain Shift` честно зафиксирован:**
   - На `Mapped 6-Class (n=341)` `Triage ROC-AUC = 0.6532`, на всём `DDI (n=656)` `Triage ROC-AUC = 0.5672` (против `0.9331` на `Internal Test`).
   - Главные причины: (а) **48% выборки (`315/656`) — редкие незнакомые патологии вне 6 классов** (на которых `AUC = 0.3659`); (б) **острый дефицит тёмных фототипов `FST V–VI`** в обучающем пуле (`FST III–IV AUC = 0.627`, `FST I–II AUC = 0.582`, **`FST V–VI AUC = 0.437`**, разрыв `-14.5 п.п.` по AUC и `-21.6 п.п.` по `Mal Red Recall`).
2. **Архитектура безопасности (3 зоны + гейты неопределённости) успешно предотвратила ложное успокоение (`False-Reassurance`) даже при коллапсе классификатора:**
   - **`21 / 21` (`100.0%`)** меланом `Stanford DDI` попали в `Red (14)` или `Yellow (7)` — **ни одной меланомы в Зелёной зоне!**
   - **`170 / 171` (`99.42%`)** всех злокачественных опухолей (включая `47 / 48` незнакомых `OOD`-раков!) не были отпущены в Зелёную зону (`FRR = 0.58%` при `G=0`, `0.00%` при `anamnesis=None`).
   - Ценой этого является консервативная перестраховка на доброкачественных (`Benign Non-Red Spec = 46.4%`, перевод спорных случаев в Жёлтую/Красную зону).
3. **План развития (`DermaTriage v2.0`):**
   - Расширение обучающего пула верифицированными пермиссивными (`CC-BY`) данными по **тёмным фототипам `FST V–VI`** и более широкой таксономией дерматозов;
   - Вывод обученного `1920D` Open-Set OOD-детектора и `Mondrian Conformal` (`08e`) непосредственно в боевой ONNX-пайплайн для явной пометки `OOD / нетипичный дерматоз`.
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
