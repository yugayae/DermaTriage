"""Render 2 ultra-clean visual charts to replace text-heavy tables/bullets on Slides 5 & 6:
1. artifacts/visualizations/slide5_data_cleaning_funnel.png
2. artifacts/visualizations/slide6_model_progression.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "artifacts" / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"

C_NAVY = "#0F2942"
C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_AMBER = "#B45309"
C_RED = "#B91C1C"
C_SLATE = "#334155"


def build_slide5_funnel() -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")

    # Left: Horizontal cleaning funnel
    ax_l.set_facecolor("#F8FAFC")
    stages = [
        ("Исходные кандидаты\n(до аудита)", 9106, "#64748B", "9 106"),
        ("После удаления SFS\n(Fitzpatrick17k, −595)", 8511, "#0284C7", "8 511"),
        ("После удаления unmapped\n(ISIC шум, −1 220)", 7291, C_BLUE, "7 291"),
        ("Dev Pool (5-Fold CV)\nстрого по patient_id", 6924, C_TEAL, "6 924"),
        ("Internal Test (слепой)\n231 новый пациент", 367, C_AMBER, "367"),
        ("Stanford DDI (внешний)\nFST I–VI + 315 OOD", 656, C_RED, "656"),
    ]
    y = np.arange(len(stages))[::-1]
    vals = [s[1] for s in stages]
    cols = [s[2] for s in stages]
    lbls = [s[0] for s in stages]

    bars = ax_l.barh(y, vals, height=0.62, color=cols, edgecolor="none", alpha=0.92)
    for b, s in zip(bars, stages):
        ax_l.text(b.get_width() + 140, b.get_y() + b.get_height() / 2, s[3], va="center", ha="left", fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(lbls, fontsize=8.8, fontweight="bold", color=C_NAVY)
    ax_l.set_xlim(0, 10800)
    ax_l.set_xlabel("Количество клинических снимков", fontsize=9, color=C_SLATE)
    ax_l.set_title("Воронка очистки данных и 0% утечки пациентов", fontsize=11, fontweight="bold", color=C_NAVY, pad=10)
    ax_l.grid(axis="x", alpha=0.25)
    for sp in ("top", "right"):
        ax_l.spines[sp].set_visible(False)

    # Right: Stacked composition by dataset & role
    ax_r.set_facecolor("#F8FAFC")
    ds_names = ["ISIC MILK\n(CC BY-NC)", "PAD-UFES-20\n(CC BY 4.0)", "Stanford DDI\n(CC BY-NC)", "MED-NODE\n(UMCG)", "ISIC Clinical\n(CC0/CC BY)"]
    ds_counts = [4744, 2298, 656, 170, 79]
    ds_roles = ["Только Train/CV", "Dev + Test + k-NN", "Только External Test", "Dev + Test", "Dev + Test + k-NN"]
    ds_cols = ["#3B82F6", C_TEAL, C_RED, "#6366F1", "#10B981"]

    yr = np.arange(len(ds_names))[::-1]
    bars2 = ax_r.barh(yr, ds_counts, height=0.58, color=ds_cols, alpha=0.92)
    for b, cnt, role in zip(bars2, ds_counts, ds_roles):
        ax_r.text(b.get_width() + 90, b.get_y() + b.get_height() / 2, f"{cnt:,}  •  {role}".replace(",", " "),
                  va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_NAVY)
    ax_r.set_yticks(yr)
    ax_r.set_yticklabels(ds_names, fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax_r.set_xlim(0, 7600)
    ax_r.set_xlabel("Снимки в финальной базе", fontsize=9, color=C_SLATE)
    ax_r.set_title("5 открытых источников и их роль в системе", fontsize=11, fontweight="bold", color=C_NAVY, pad=10)
    ax_r.grid(axis="x", alpha=0.25)
    for sp in ("top", "right"):
        ax_r.spines[sp].set_visible(False)

    plt.tight_layout(pad=1.6)
    out = OUT_DIR / "slide5_data_cleaning_funnel.png"
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def build_slide6_progression() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.45), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")

    models = [
        "Baseline:\nEfficientNet-B0",
        "Weighted CE\n+ Strong Aug",
        "DINOv2-Small\n(Optuna FT)",
        "Swin-Tiny\n(Optuna FT)",
        "ConvNeXt-Tiny\n(Optuna FT)",
        "Ансамбль (3×)\nDev Pool (6 924)",
    ]
    sub_f1 = [0.5905, 0.6000, 0.6562, 0.6590, 0.6682, 0.6898]
    tri_auc = [0.8823, 0.8878, 0.9097, 0.9089, 0.9054, 0.9216]
    cols = ["#94A3B8", "#64748B", "#7C3AED", "#4F46E5", "#2563EB", C_TEAL]

    y = np.arange(len(models))
    ax1.set_facecolor("#F8FAFC")
    bars = ax1.barh(y, sub_f1, height=0.60, color=cols, alpha=0.95)
    for i, (b, v) in enumerate(zip(bars, sub_f1)):
        extra = "  (+9.93 п.п.)" if i == 5 else ""
        ax1.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}{extra}", va="center", ha="left",
                 fontsize=9.4, fontweight="bold", color=C_NAVY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax1.set_xlim(0.50, 0.785)
    ax1.set_xlabel("Subtype Macro-F1 (6 классов, 5-Fold OOF на n = 6 924)", fontsize=9.5, color=C_SLATE)
    ax1.set_title("Рост 6-классовой точности: Baseline → Ансамбль", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax1.grid(axis="x", alpha=0.25)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    ax2.set_facecolor("#F8FAFC")
    ax2.plot(tri_auc, y, marker="o", linewidth=2.8, markersize=8.5, color=C_TEAL, label="Triage ROC-AUC")
    for v, yi in zip(tri_auc, y):
        ax2.text(v + 0.0022, yi, f"{v:.4f}", va="center", ha="left", fontsize=9.2, fontweight="bold", color=C_NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(models))
    ax2.set_xlim(0.872, 0.942)
    ax2.set_xlabel("Triage ROC-AUC (5-Fold OOF на n = 6 924)", fontsize=9.5, color=C_SLATE)
    ax2.set_title("Рост Triage ROC-AUC (0.882 → 0.922)", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax2.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    plt.tight_layout(pad=1.5)
    out = OUT_DIR / "slide6_model_progression.png"
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def build_slide8_generalization_clean2() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 4.45), dpi=220)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    metrics = [
        "Subtype\nMacro-F1",
        "Balanced\nAccuracy",
        "Triage\nMacro-F1",
        "Triage\nROC-AUC",
        "Melanoma Recall\n(argmax)",
    ]
    dev_vals = [0.6898, 0.6800, 0.8058, 0.9216, 0.5810]
    test_vals = [0.6947, 0.7053, 0.8698, 0.9331, 0.8000]
    ci_low = [0.6217, 0.6347, 0.8265, 0.8976, 0.5333]
    ci_high = [0.7607, 0.7757, 0.9070, 0.9638, 1.0000]
    yerr_low = [t - lo for t, lo in zip(test_vals, ci_low)]
    yerr_high = [hi - t for t, hi in zip(test_vals, ci_high)]

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, dev_vals, width=w, color="#94A3B8", edgecolor="#64748B", linewidth=0.9, label="Dev Pool 5-Fold OOF (n = 6 924)")
    b2 = ax.bar(
        x + w / 2,
        test_vals,
        width=w,
        color=C_TEAL,
        edgecolor=C_NAVY,
        linewidth=1.0,
        yerr=[yerr_low, yerr_high],
        capsize=5,
        error_kw={"elinewidth": 1.6, "ecolor": C_NAVY},
        label="Слепой Internal Test (n = 367, 95% CI)",
    )

    for bar, v in zip(b1, dev_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#475569")
    for bar, v, hi in zip(b2, test_vals, ci_high):
        ax.text(bar.get_x() + bar.get_width() / 2, hi + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.5, fontweight="bold", color=C_NAVY)
    ax.set_ylim(0.40, 1.08)
    ax.set_ylabel("Значение метрики", fontsize=10.5, fontweight="bold", color=C_SLATE)
    ax.set_title("Обобщающая способность: Dev Pool 5-Fold OOF vs Слепой Internal Test (n = 367)", fontsize=12.5, fontweight="bold", color=C_NAVY, pad=12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    plt.tight_layout(pad=1.4)
    out = OUT_DIR / "slide8_generalization_clean2.png"
    fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_slide5_funnel()
    build_slide6_progression()
    build_slide8_generalization_clean2()
