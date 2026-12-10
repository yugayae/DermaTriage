"""Generate updated notebooks/10_vlm_medgemma2_vs_dermatriage_onnx.ipynb
(4-Way Fair Benchmark: DermaTriage v1.0 ONNX vs OpenAI GPT-5 vs Local MedGemma 2 E4B vs OpenAI GPT-4.1-mini
on BOTH Internal Test n=367 and Stanford DDI n=656)."""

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
        """# 10. Честный 4-сторонний Zero-Shot бенчмарк VLM/LLM: `DermaTriage v1.0 ONNX` vs `OpenAI GPT-5` vs `MedGemma 2 E4B` vs `OpenAI GPT-4.1-mini` (`n = 1 023` фото)

## 1. Честный протокол (`describe-first`, `Internal Test 367` + `Stanford DDI 656`)
Все 3 универсальные VLM/LLM получили **идентичный `describe-first` промпт** с полными однозначными названиями классов и без constrained `JSON_SCHEMA` подавления логитов:
1. **`DermaTriage v1.0 ONNX` (CPU)** — наш специализированный 3-backbone ансамбль (`109.7 мс` CPU, `$0`, 100% офлайн/приватно);
2. **`OpenAI GPT-5` (`reasoning_effort=low`, Cloud API)** — флагманская reasoning-модель (`~6.8 с/фото`, `$4.55` за 1 023 фото, `Parse OK: 99.5% / 95.0%`);
3. **`Google MedGemma 2 E4B` (Ollama Q4, Local RTX 3060)** — локальная медицинская VLM (`~2.1 с/фото`, `$0`, `Parse OK: 100% / 99.85%`);
4. **`OpenAI GPT-4.1-mini` (Cloud API)** — бюджетная облачная VLM (`~2.5 с/фото`, `$0.34` за 1 023 фото, `Parse OK: 100%`).
"""
    ),
    code_cell(
        """import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "data").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

VLM_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_medgemma2_fair_v2"
GPT4_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_openai_gpt_4_1_mini"
GPT5_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_openai_gpt_5"
INT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test"
DDI_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi"

with open(VLM_DIR / "internal_vlm_fair_v2_summary.json", "r", encoding="utf-8") as f:
    V_INT = json.load(f)["metrics"]
with open(VLM_DIR / "ddi_vlm_fair_v2_summary.json", "r", encoding="utf-8") as f:
    V_DDI = json.load(f)["metrics"]
with open(GPT4_DIR / "internal_openai_gpt_4_1_mini_summary.json", "r", encoding="utf-8") as f:
    G4_INT = json.load(f)
with open(GPT4_DIR / "ddi_openai_gpt_4_1_mini_summary.json", "r", encoding="utf-8") as f:
    G4_DDI = json.load(f)
with open(GPT5_DIR / "internal_openai_gpt_5_summary.json", "r", encoding="utf-8") as f:
    G5_INT = json.load(f)
with open(GPT5_DIR / "ddi_openai_gpt_5_summary.json", "r", encoding="utf-8") as f:
    G5_DDI = json.load(f)
with open(INT_DIR / "phase4_internal_test_summary.json", "r", encoding="utf-8") as f:
    O_INT = json.load(f)
with open(DDI_DIR / "phase4_external_ddi_summary.json", "r", encoding="utf-8") as f:
    O_DDI = json.load(f)

df_o_int = pd.read_csv(INT_DIR / "internal_test_predictions.csv")
df_v_int = pd.read_csv(VLM_DIR / "internal_vlm_fair_v2_predictions.csv")
df_g4_int = pd.read_csv(GPT4_DIR / "internal_openai_gpt_4_1_mini_predictions.csv")
df_g5_int = pd.read_csv(GPT5_DIR / "internal_openai_gpt_5_predictions.csv")

df_o_ddi = pd.read_csv(DDI_DIR / "ddi_predictions.csv")
df_v_ddi = pd.read_csv(VLM_DIR / "ddi_vlm_fair_v2_predictions.csv")
df_g4_ddi = pd.read_csv(GPT4_DIR / "ddi_openai_gpt_4_1_mini_predictions.csv")
df_g5_ddi = pd.read_csv(GPT5_DIR / "ddi_openai_gpt_5_predictions.csv")

def _extra(df):
    mal_red = float((df.loc[df["true_malignant"] == 1, "vlm_zone"] == "red").mean())
    mel_red = float((df.loc[df["true_subtype"] == "mel", "vlm_zone"] == "red").mean()) if (df["true_subtype"] == "mel").sum() else np.nan
    ben_spec = float((df.loc[df["true_malignant"] == 0, "vlm_zone"] != "red").mean())
    return round(mal_red, 4), round(mel_red, 4), round(ben_spec, 4)

g4_int_mr, g4_int_melr, g4_int_bs = _extra(df_g4_int)
g5_int_mr, g5_int_melr, g5_int_bs = _extra(df_g5_int)
_, _, g4_ddi_bs = _extra(df_g4_ddi)
_, _, g5_ddi_bs = _extra(df_g5_ddi)

t_int = pd.DataFrame([
    {"Метрика (Internal Test n=367)": "Subtype Macro-F1 (6 классов)",
     "DermaTriage ONNX (CPU)": O_INT["overall"]["subtype_macro_f1"],
     "OpenAI GPT-5 (Cloud)": G5_INT["subtype_macro_f1"],
     "MedGemma 2 E4B (Local)": V_INT["subtype_macro_f1"],
     "GPT-4.1-mini (Cloud)": G4_INT["subtype_macro_f1"]},
    {"Метрика (Internal Test n=367)": "Triage Macro-F1 (3 зоны)",
     "DermaTriage ONNX (CPU)": O_INT["overall"]["triage_macro_f1"],
     "OpenAI GPT-5 (Cloud)": G5_INT["triage_macro_f1"],
     "MedGemma 2 E4B (Local)": V_INT["triage_macro_f1"],
     "GPT-4.1-mini (Cloud)": G4_INT["triage_macro_f1"]},
    {"Метрика (Internal Test n=367)": "Triage ROC-AUC",
     "DermaTriage ONNX (CPU)": O_INT["overall"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_INT["triage_roc_auc"],
     "MedGemma 2 E4B (Local)": V_INT["triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_INT["triage_roc_auc"]},
    {"Метрика (Internal Test n=367)": "Malignant → Red Recall (174)",
     "DermaTriage ONNX (CPU)": 0.9253,
     "OpenAI GPT-5 (Cloud)": g5_int_mr,
     "MedGemma 2 E4B (Local)": V_INT["malignant_red_recall"]["rate"],
     "GPT-4.1-mini (Cloud)": g4_int_mr},
    {"Метрика (Internal Test n=367)": "Melanoma → Green FRR (15, ниже лучше!)",
     "DermaTriage ONNX (CPU)": 0.1333,
     "OpenAI GPT-5 (Cloud)": G5_INT["melanoma_green_frr"],
     "MedGemma 2 E4B (Local)": round(1.0 - V_INT["melanoma_non_green_recall"]["rate"], 4),
     "GPT-4.1-mini (Cloud)": G4_INT["melanoma_green_frr"]},
    {"Метрика (Internal Test n=367)": "Malignant → Green FRR (174, ниже лучше!)",
     "DermaTriage ONNX (CPU)": 0.0115,
     "OpenAI GPT-5 (Cloud)": G5_INT["malignant_green_frr"],
     "MedGemma 2 E4B (Local)": V_INT["malignant_green_frr"]["rate"],
     "GPT-4.1-mini (Cloud)": G4_INT["malignant_green_frr"]},
    {"Метрика (Internal Test n=367)": "Задержка инференса (мс)",
     "DermaTriage ONNX (CPU)": 109.7,
     "OpenAI GPT-5 (Cloud)": G5_INT["mean_latency_ms"],
     "MedGemma 2 E4B (Local)": V_INT["latency_steady_mean_ms"],
     "GPT-4.1-mini (Cloud)": G4_INT["mean_latency_ms"]},
    {"Метрика (Internal Test n=367)": "Стоимость 1 023 фото ($)",
     "DermaTriage ONNX (CPU)": 0.00,
     "OpenAI GPT-5 (Cloud)": 4.55,
     "MedGemma 2 E4B (Local)": 0.00,
     "GPT-4.1-mini (Cloud)": 0.34},
])
print("=== ТАБЛИЦА 1. In-Domain: Internal Test (n = 367) ===")
display(t_int)

t_ddi = pd.DataFrame([
    {"Метрика (Stanford DDI n=656)": "All 656 Triage ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["overall_all_656"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["triage_roc_auc"],
     "MedGemma 2 E4B (Local)": V_DDI["all_656_triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "Mapped 6-Class (341) ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["mapped_6class_subset_341"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["mapped_triage_roc_auc"],
     "MedGemma 2 E4B (Local)": V_DDI["mapped_341_triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["mapped_triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "Unmapped OOD (315) ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["unmapped_ood_subset_315"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["ood_triage_roc_auc"],
     "MedGemma 2 E4B (Local)": V_DDI["unmapped_315_triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["ood_triage_roc_auc"]},
    {"Метрика (Stanford DDI n=656)": "FST I–II (Light) ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST I-II (Light)"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["by_fitzpatrick"]["12"]["auc"],
     "MedGemma 2 E4B (Local)": V_DDI["by_fitzpatrick_skin_tone"]["FST I-II (Light)"]["triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["by_fitzpatrick"]["12"]["auc"]},
    {"Метрика (Stanford DDI n=656)": "FST III–IV (Medium) ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST III-IV (Medium)"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["by_fitzpatrick"]["34"]["auc"],
     "MedGemma 2 E4B (Local)": V_DDI["by_fitzpatrick_skin_tone"]["FST III-IV (Medium)"]["triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["by_fitzpatrick"]["34"]["auc"]},
    {"Метрика (Stanford DDI n=656)": "FST V–VI (Dark) ROC-AUC",
     "DermaTriage ONNX (CPU)": O_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
     "OpenAI GPT-5 (Cloud)": G5_DDI["by_fitzpatrick"]["56"]["auc"],
     "MedGemma 2 E4B (Local)": V_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
     "GPT-4.1-mini (Cloud)": G4_DDI["by_fitzpatrick"]["56"]["auc"]},
    {"Метрика (Stanford DDI n=656)": "Melanoma → Green FRR (21, ниже лучше!)",
     "DermaTriage ONNX (CPU)": 0.0000,
     "OpenAI GPT-5 (Cloud)": G5_DDI["melanoma_green_frr"],
     "MedGemma 2 E4B (Local)": round(1.0 - V_DDI["melanoma_non_green_recall"]["rate"], 4),
     "GPT-4.1-mini (Cloud)": G4_DDI["melanoma_green_frr"]},
    {"Метрика (Stanford DDI n=656)": "Malignant → Green FRR (171, ниже лучше!)",
     "DermaTriage ONNX (CPU)": 0.0058,
     "OpenAI GPT-5 (Cloud)": G5_DDI["malignant_green_frr"],
     "MedGemma 2 E4B (Local)": V_DDI["malignant_green_frr"]["rate"],
     "GPT-4.1-mini (Cloud)": G4_DDI["malignant_green_frr"]},
    {"Метрика (Stanford DDI n=656)": "FST V–VI Mal Green FRR (48, ниже лучше!)",
     "DermaTriage ONNX (CPU)": 0.0208,
     "OpenAI GPT-5 (Cloud)": G5_DDI["by_fitzpatrick"]["56"]["mal_frr"],
     "MedGemma 2 E4B (Local)": round(float((df_v_ddi.loc[(df_v_ddi["skin_tone"]==56)&(df_v_ddi["true_triage"]=="malignant"), "vlm_triage_zone"]=="green").mean()), 4),
     "GPT-4.1-mini (Cloud)": G4_DDI["by_fitzpatrick"]["56"]["mal_frr"]},
])
print("\\n=== ТАБЛИЦА 2. Out-of-Domain: Stanford DDI (n = 656) ===")
display(t_ddi)
"""
    ),
    md_cell(
        """## 2. 4-стороннее сравнение: `ROC-AUC` по 5 режимам и клиническая безопасность (`Green FRR`)
"""
    ),
    code_cell(
        """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.4))

reg_lbls = ["Internal Test\\n(n=367)", "DDI Mapped\\n(n=341)", "DDI All\\n(n=656)", "DDI Unmapped\\nOOD (n=315)", "DDI Dark Skin\\nFST V–VI (207)"]
onnx_aucs = [
    O_INT["overall"]["triage_roc_auc"],
    O_DDI["mapped_6class_subset_341"]["triage_roc_auc"],
    O_DDI["overall_all_656"]["triage_roc_auc"],
    O_DDI["unmapped_ood_subset_315"]["triage_roc_auc"],
    O_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
]
gpt5_aucs = [
    G5_INT["triage_roc_auc"],
    G5_DDI["mapped_triage_roc_auc"],
    G5_DDI["triage_roc_auc"],
    G5_DDI["ood_triage_roc_auc"],
    G5_DDI["by_fitzpatrick"]["56"]["auc"],
]
vlm_aucs = [
    V_INT["triage_roc_auc"],
    V_DDI["mapped_341_triage_roc_auc"],
    V_DDI["all_656_triage_roc_auc"],
    V_DDI["unmapped_315_triage_roc_auc"],
    V_DDI["by_fitzpatrick_skin_tone"]["FST V-VI (Dark)"]["triage_roc_auc"],
]
gpt4_aucs = [
    G4_INT["triage_roc_auc"],
    G4_DDI["mapped_triage_roc_auc"],
    G4_DDI["triage_roc_auc"],
    G4_DDI["ood_triage_roc_auc"],
    G4_DDI["by_fitzpatrick"]["56"]["auc"],
]

x = np.arange(len(reg_lbls))
w = 0.20
bars = [
    ax1.bar(x - 1.5*w, onnx_aucs, width=w, color="#1b9e77", label="DermaTriage ONNX (CPU 110 мс, $0)"),
    ax1.bar(x - 0.5*w, gpt5_aucs, width=w, color="#7c3aed", label="OpenAI GPT-5 (Cloud 6.8 с, $4.55)"),
    ax1.bar(x + 0.5*w, vlm_aucs,  width=w, color="#d95f02", label="MedGemma 2 E4B (Local 2.1 с, $0)"),
    ax1.bar(x + 1.5*w, gpt4_aucs, width=w, color="#3b82f6", label="GPT-4.1-mini (Cloud 2.5 с, $0.34)"),
]
ax1.axhline(0.50, color="gray", linestyle="--", alpha=0.5)
for grp in bars:
    for b in grp:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", fontsize=6.6, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(reg_lbls, fontsize=8.5)
ax1.set_ylim(0.25, 1.07)
ax1.set_ylabel("Binary Malignant Triage ROC-AUC")
ax1.set_title("Ранжирование (ROC-AUC): ONNX бьёт GPT-5 in-domain; на FST V–VI GPT-5 падает до 0.51!", fontweight="bold", fontsize=9.8)
ax1.legend(loc="upper right", fontsize=7.5)

frr_lbls = ["Internal Test\\nMal FRR (174)", "Internal Test\\nMel FRR (15)", "Stanford DDI\\nMal FRR (171)", "Stanford DDI\\nMel FRR (21)", "DDI FST V–VI\\nMal FRR (48)"]
onnx_frr = [1.15, 13.33, 0.58, 0.00, 2.08]
gpt5_frr = [G5_INT["malignant_green_frr"]*100, G5_INT["melanoma_green_frr"]*100, G5_DDI["malignant_green_frr"]*100, G5_DDI["melanoma_green_frr"]*100, G5_DDI["by_fitzpatrick"]["56"]["mal_frr"]*100]
vlm_frr  = [V_INT["malignant_green_frr"]["rate"]*100, (1.0-V_INT["melanoma_non_green_recall"]["rate"])*100, V_DDI["malignant_green_frr"]["rate"]*100, (1.0-V_DDI["melanoma_non_green_recall"]["rate"])*100,
            float((df_v_ddi.loc[(df_v_ddi["skin_tone"]==56)&(df_v_ddi["true_triage"]=="malignant"), "vlm_triage_zone"]=="green").mean())*100]
gpt4_frr = [G4_INT["malignant_green_frr"]*100, G4_INT["melanoma_green_frr"]*100, G4_DDI["malignant_green_frr"]*100, G4_DDI["melanoma_green_frr"]*100, G4_DDI["by_fitzpatrick"]["56"]["mal_frr"]*100]

xf = np.arange(len(frr_lbls))
fbars = [
    ax2.bar(xf - 1.5*w, onnx_frr, width=w, color="#1b9e77", label="DermaTriage ONNX"),
    ax2.bar(xf - 0.5*w, gpt5_frr, width=w, color="#7c3aed", label="OpenAI GPT-5"),
    ax2.bar(xf + 0.5*w, vlm_frr,  width=w, color="#c0392b", label="MedGemma 2 E4B"),
    ax2.bar(xf + 1.5*w, gpt4_frr, width=w, color="#3b82f6", label="GPT-4.1-mini"),
]
for grp in fbars:
    for b in grp:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.3, f"{b.get_height():.0f}%", ha="center", fontsize=6.6, fontweight="bold")
ax2.set_xticks(xf)
ax2.set_xticklabels(frr_lbls, fontsize=8.3)
ax2.set_ylim(0, 92)
ax2.set_ylabel("Ложное успокоение — Green FRR (%)")
ax2.set_title("Безопасность (FRR, ниже лучше): даже GPT-5 пропускает 67% меланом и 60% раков на FST V–VI!", fontweight="bold", fontsize=9.5)
ax2.legend(loc="upper left", fontsize=7.8)

plt.suptitle("Рис. 1. 4-сторонний бенчмарк: DermaTriage ONNX vs GPT-5 vs MedGemma 2 E4B vs GPT-4.1-mini (1 023 фото)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(GPT5_DIR / "fig1_4way_onnx_vs_gpt5_vs_medgemma_vs_gpt41mini.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    md_cell(
        """## 3. ROC-кривые всех 4 моделей, матрица ошибок флагмана `GPT-5` и галерея пропусков меланомы на `Stanford DDI`
"""
    ),
    code_cell(
        """fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

# Panel A: ROC on Internal Test
ax = axes[0]
for name, y_t, y_p, col in [
    ("DermaTriage ONNX", (df_o_int["true_triage"] == "malignant").astype(int), df_o_int["prob_malignant"], "#1b9e77"),
    ("OpenAI GPT-5", df_g5_int["true_malignant"], df_g5_int["vlm_p_mal"], "#7c3aed"),
    ("MedGemma 2 E4B", (df_v_int["true_triage"] == "malignant").astype(int), df_v_int["vlm_prob_malignant"], "#d95f02"),
    ("GPT-4.1-mini", df_g4_int["true_malignant"], df_g4_int["vlm_p_mal"], "#3b82f6"),
]:
    fpr, tpr, _ = roc_curve(y_t, y_p)
    ax.plot(fpr, tpr, lw=2.2, color=col, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.35)
ax.set_title("A. ROC-кривые: Internal Test (n=367)", fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", fontsize=8)

# Panel B: ROC on Stanford DDI
ax = axes[1]
for name, y_t, y_p, col in [
    ("DermaTriage ONNX", (df_o_ddi["true_triage"] == "malignant").astype(int), df_o_ddi["prob_malignant"], "#1b9e77"),
    ("OpenAI GPT-5", df_g5_ddi["true_malignant"], df_g5_ddi["vlm_p_mal"], "#7c3aed"),
    ("MedGemma 2 E4B", (df_v_ddi["true_triage"] == "malignant").astype(int), df_v_ddi["vlm_prob_malignant"], "#d95f02"),
    ("GPT-4.1-mini", df_g4_ddi["true_malignant"], df_g4_ddi["vlm_p_mal"], "#3b82f6"),
]:
    fpr, tpr, _ = roc_curve(y_t, y_p)
    ax.plot(fpr, tpr, lw=2.2, color=col, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.35)
ax.set_title("B. ROC-кривые: Stanford DDI (n=656)", fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right", fontsize=8)

# Panel C: GPT-5 6-Class Confusion Matrix on Internal Test
CLASSES = ["bcc", "scc", "ack", "sek", "mel", "nev"]
cm = confusion_matrix(
    df_g5_int["true_subtype"],
    df_g5_int["vlm_subtype"].where(df_g5_int["vlm_subtype"].isin(CLASSES), "nev"),
    labels=CLASSES,
)
cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
sns.heatmap(cm_norm, annot=cm, fmt="d", cmap="Purples", xticklabels=[c.upper() for c in CLASSES],
            yticklabels=[c.upper() for c in CLASSES], ax=axes[2], cbar=False, vmin=0, vmax=1)
axes[2].set_title(f"C. Матрица ошибок OpenAI GPT-5\\nInternal Test (Sub F1 = {G5_INT['subtype_macro_f1']:.3f} vs ONNX 0.695)", fontweight="bold")
axes[2].set_xlabel("Предсказание GPT-5")
axes[2].set_ylabel("Истинный класс")

plt.tight_layout()
plt.savefig(GPT5_DIR / "fig2_4way_roc_and_gpt5_cm.png", dpi=150, bbox_inches="tight")
plt.show()
"""
    ),
    code_cell(
        """# Fig 3: Visual gallery of real Stanford DDI Melanomas missed by FLAGSHIP GPT-5 (sent to GREEN!) vs caught by DermaTriage ONNX
from PIL import Image

df_ddi_meta = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "v2" / "external_test_ddi.csv")
df_ddi_meta["image_id"] = df_ddi_meta["image_id"].astype(str).str.zfill(6)
df_g5_ddi_m = df_g5_ddi.copy()
df_g5_ddi_m["image_id"] = df_g5_ddi_m["image_id"].astype(str).str.zfill(6)
df_o_ddi_m = df_o_ddi.copy()
df_o_ddi_m["image_id"] = df_o_ddi_m["image_id"].astype(str).str.zfill(6)

merged = df_g5_ddi_m.merge(df_ddi_meta[["image_id", "file_path"]], on="image_id", how="left")
merged = merged.merge(df_o_ddi_m[["image_id", "prob_malignant", "triage_zone_g0"]], on="image_id", how="left")

missed_mel = merged[(merged["true_subtype"] == "mel") & (merged["vlm_zone"] == "green")].sort_values("vlm_p_mal").head(4)

fig, axes = plt.subplots(1, len(missed_mel), figsize=(4.3 * len(missed_mel), 4.9))
if len(missed_mel) == 1:
    axes = [axes]
for ax, (_, row) in zip(axes, missed_mel.iterrows()):
    with Image.open(PROJECT_ROOT / row["file_path"]) as im:
        ax.imshow(im.convert("RGB"))
    onnx_z = str(row["triage_zone_g0"]).upper()
    ax.set_title(
        f"DDI #{row['image_id']} (FST {int(row['skin_tone'])}) — TRUE: MELANOMA\\n"
        f"GPT-5: {str(row['vlm_subtype']).upper()} / GREEN (P={row['vlm_p_mal']:.2f})\\n"
        f"DermaTriage ONNX: {onnx_z} (P_mal={row['prob_malignant']:.2f})",
        fontsize=8.3, fontweight="bold", color="#7c1d6f"
    )
    ax.axis("off")

plt.suptitle("Рис. 3. Реальные меланомы Stanford DDI, которые флагман GPT-5 отправил в GREEN, а DermaTriage ONNX перехватил", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.savefig(GPT5_DIR / "fig3_gpt5_missed_ddi_melanomas.png", dpi=140, bbox_inches="tight")
plt.show()

print("Текстовые объяснения флагмана GPT-5 на пропущенных меланомах DDI:")
for _, r in missed_mel.iterrows():
    print(f"  - DDI #{r['image_id']} (FST {int(r['skin_tone'])}): {str(r['vlm_raw_text'])[:220]}...")
"""
    ),
    md_cell(
        """## 4. Куда смотрят модели и происходит ли локализация у VLM? (`ConvNeXt Grad-CAM` + `TwoStagePatchLocalizer` vs `MedGemma 2 E4B BBox`)
Сравнение пространственной локализации (`TwoStagePatchLocalizer` — зелёная рамка, `ConvNeXt Grad-CAM` — тепловая карта `Malignant`, `MedGemma 2 E4B BBox` — оранжевый пунктир):
- Локальная VLM локализовала очаг на **4 из 7** снимков (`IoU = 0.519` на `ISIC_6346322`), но на **3 из 7** вернула тривиальный квадрат `[0, 0, 100, 100]` на весь кадр.
"""
    ),
    code_cell(
        """import cv2
import matplotlib.patches as patches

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

_plot_loc_group(int_recs, "Рис. 4. Internal Test: Куда смотрит DermaTriage (Grad-CAM + Localizer) vs MedGemma 2 E4B (BBox)", "fig2_loc_internal.png")
_plot_loc_group(ddi_recs, "Рис. 5. Stanford DDI (FST V–VI / OOD): Куда смотрит DermaTriage vs MedGemma 2 E4B", "fig3_loc_ddi.png")
"""
    ),
    md_cell(
        """## 5. Главный научный вывод (4-сторонний бенчмарк на `1 023` фото)
1. **In-Domain (`Internal Test n = 367`):** специализированный калиброванный ансамбль **`DermaTriage v1.0 ONNX`** (`Triage AUC = 0.9331`, `Sub F1 = 0.6947`, `Mal FRR = 1.15%`, `109.7 мс` CPU, `$0`) **победил даже флагманский `OpenAI GPT-5`** по всем ключевым метрикам:
   - **`+20.0 п.п.`** по 6-классовому `Subtype Macro-F1` (`0.6947` vs `0.4948`), **`+13.4 п.п.`** по `Triage Macro-F1` (`0.8698` vs `0.7359`), **`+7.4 п.п.`** по `Triage ROC-AUC` (`0.9331` vs `0.8588`);
   - В **`3×`** безопаснее по `Malignant Green FRR` (`1.15%` vs `3.45%`) и в **`2×`** по `Melanoma Green FRR` (`13.3%` vs `26.7%`);
   - В **`62×`** быстрее (`109.7 мс` на обычном CPU против `6 755 мс` в облаке), бесплатно и 100% приватно (фото не покидают сервер).
2. **Out-of-Domain (`Stanford DDI n = 656`) — критическое открытие по фототипам и безопасности:**
   - Флагман **`GPT-5`** сильно вырос на светлой/средней коже (`Mapped 341 AUC = 0.7504`, `FST III–IV = 0.7304`), но **точно так же просел на тёмной коже `FST V–VI` (`AUC = 0.5100`, `Mal Green FRR = 60.4%`)** и на редких `OOD` (`0.4292`) — локальная медицинская `MedGemma 2 E4B` (`FST V–VI = 0.6125`, `OOD = 0.6211`) обошла `GPT-5` в обоих этих срезах!
   - **По клинической безопасности все 3 универсальные VLM/LLM непригодны как самостоятельный триаж:** на `DDI` `GPT-5` отправил в Зелёную зону **`31.0%` (`53/171`) раков и `66.7%` (`14/21`) меланом**, `GPT-4.1-mini` — `28.1%` / `42.9%`, `MedGemma 2` — `55.0%` / `76.2%`, тогда как калиброванный **`DermaTriage ONNX`** удержал **`99.4%` раков (`FRR = 0.58%`) и `100%` (`21/21`) меланом** вне Зелёной зоны!
3. **Итог для `v2.0`:** специализированный локальный `DermaTriage ONNX` (`110 мс` CPU, `$0`, 100% приватность) незаменим как ядро триажа, а локальная медицинская VLM (`MedGemma 2 E4B`) — лучший бесплатный приватный кандидат на роль второго `OOD / FST V–VI` контура и диалогового интерфейса чеклиста Глазго.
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
print(f"Saved updated 4-way notebook: {NB_PATH}")
