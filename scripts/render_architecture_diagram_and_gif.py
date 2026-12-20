"""Render crisp 300-DPI static architecture blueprint (PNG) and 7-step animated dataflow (GIF)
for DermaTriage v1.0 defense presentation.

Shows the exact end-to-end journey of a smartphone photo:
1. Input photo + ImageValidator + preprocessing (224x224, ImageNet norm)
2. 3 parallel backbones -> embeddings: ConvNeXt-Tiny (768D), Swin-Tiny (768D), DINOv2-Small (384D)
3. Branch A (Classification): 2 Linear Heads per backbone (6 subtypes + 3 triage) -> Softmax
4. Equal-Weight Soft Voting (1/3 + 1/3 + 1/3) -> Temperature Scaling (T_sub=0.826, T_tri=0.858)
5. Branch B (Case-Based XAI, parallel BEFORE heads): Concat(768+768+384 = 1920D) -> L2-Norm -> Top-3 k-NN
6. Clinical Triage Engine: Frozen thresholds + Glasgow 7-Point Checklist (NICE NG12, CB-2/CB-3)
7. Final Output: Red / Yellow / Green routing + Top-3 k-NN reference + Zero-Anchoring PDF memo.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "artifacts" / "visualizations"
OUT_PNG = OUT_DIR / "dermatriage_pipeline_full.png"
OUT_GIF = OUT_DIR / "dermatriage_pipeline_animated.gif"

plt.rcParams["font.family"] = "DejaVu Sans"

# Palette
C_NAVY = "#0F2942"
C_BLUE = "#1D4ED8"
C_TEAL = "#0F766E"
C_PURPLE = "#6D28D9"
C_AMBER = "#B45309"
C_RED = "#B91C1C"
C_GREEN = "#15803D"
C_SLATE = "#334155"
C_BG = "#F8FAFC"
C_WHITE = "#FFFFFF"
C_HL = "#FACC15"  # bright gold highlight for active step

STEPS = [
    (
        1,
        "STEP 1: Input & Quality Control",
        "Smartphone photo passes ImageValidator (format, sharpness, lighting) and is resized to tensor (1, 3, 224, 224). If Glasgow >= 3, urgent priority triggers immediately!",
    ),
    (
        2,
        "STEP 2: 3 Parallel Backbones -> Multi-Dim Embeddings",
        "The same (3x224x224) tensor goes in parallel into 3 distinct architectures: ConvNeXt-Tiny -> 768D, Swin-Tiny -> 768D, DINOv2-Small -> 384D.",
    ),
    (
        3,
        "STEP 3: Branch A — 2 Linear Heads (6 & 3 Classes) + Softmax",
        "Each backbone vector feeds 2 separate linear heads (Dropout+Linear): 6 subtypes and 3 triage zones, followed by Softmax.",
    ),
    (
        4,
        "STEP 4: Equal-Weight Soft Voting (1/3) + Temperature Scaling",
        "Probabilities from the 3 models are averaged element-wise with equal 1/3 weights (3x6 and 3x3 matrices) and calibrated with T_sub = 0.8262 and T_tri = 0.8583.",
    ),
    (
        5,
        "STEP 5: Branch B (BEFORE Heads!) — 1920D Concat + L2-Norm -> Top-3 k-NN",
        "In parallel, raw embeddings from all 3 backbones are concatenated (768 + 768 + 384 = 1920D), L2-normalized, and queried for Top-3 neighbors in knn_index.npz (2,033 photos).",
    ),
    (
        6,
        "STEP 6: Threshold Matrix + Glasgow Checklist (NICE NG12)",
        "Calibrated probabilities are checked against thresholds (tau_mal=0.35, tau_mel=0.20, tau_ben=0.75, H<=0.75) and combined with Glasgow score G (0..9) under Red > Yellow > Green priority.",
    ),
    (
        7,
        "STEP 7: Final Routing + k-NN Reference + PDF (Zero Anchoring)",
        "Bot outputs zone (RED / YELLOW / GREEN), advisory Top-3 k-NN visual analogs (do not alter zone!), and a doctor PDF memo;\nthe original photo is immediately purged from RAM.",
    ),
]


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = C_WHITE,
    edgecolor: str = C_NAVY,
    title_color: str = C_NAVY,
    sub_color: str = C_SLATE,
    lw: float = 1.6,
    title_fs: float = 9.2,
    sub_fs: float = 7.6,
    active: bool = False,
    dim: bool = False,
    zorder: int = 3,
) -> None:
    alpha = 0.30 if dim else 1.0
    ec = "#D97706" if active else edgecolor
    lw_use = 3.2 if active else lw
    fc = "#FEF9C3" if active else facecolor

    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw_use,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(rect)

    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            alpha=alpha,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2,
            y + h * 0.27,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            alpha=alpha,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            alpha=alpha,
            zorder=zorder + 1,
        )


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_SLATE,
    lw: float = 1.5,
    rad: float = 0.0,
    ls: str = "-",
    active: bool = False,
    dim: bool = False,
    zorder: int = 2,
) -> None:
    alpha = 0.22 if dim else 0.95
    c = "#D97706" if active else color
    lw_use = 2.6 if active else lw
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=c,
        linewidth=lw_use,
        linestyle=ls,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_diagram(active_step: Optional[int] = None, dpi: int = 220) -> plt.Figure:
    """Render either the full static blueprint (active_step=None) or a highlighted step frame (1..7)."""
    fig = plt.figure(figsize=(14.0, 7.2), dpi=dpi)
    fig.patch.set_facecolor(C_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def is_act(s: int) -> bool:
        return active_step == s

    def is_dim(s: int) -> bool:
        return active_step is not None and active_step != s

    # Top title banner
    title_txt = (
        "DermaTriage v1.0 — End-to-End Image Pipeline: Smartphone Photo to Dual Classifiers, k-NN & Clinical Triage"
        if active_step is None
        else f"DermaTriage v1.0 Pipeline Animation  •  {STEPS[active_step - 1][1]}"
    )
    ax.add_patch(patches.Rectangle((0.0, 0.925), 1.0, 0.075, facecolor=C_NAVY, edgecolor="none", zorder=1))
    ax.text(0.02, 0.962, title_txt, ha="left", va="center", fontsize=12.2, fontweight="bold", color=C_WHITE, zorder=2)

    # Outer dashed container for unified model.onnx
    onnx_box = patches.FancyBboxPatch(
        (0.175, 0.14),
        0.475,
        0.755,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#EEF6FF",
        edgecolor=C_BLUE,
        linewidth=1.8,
        linestyle="--",
        alpha=0.65,
        zorder=1,
    )
    ax.add_patch(onnx_box)
    ax.text(
        0.412,
        0.880,
        "Unified model.onnx Graph (CPU ONNX Runtime ~109.7 ms  •  SHA-256 Verified)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=C_BLUE,
        zorder=2,
    )

    # ==================== STEP 1: Input & Preprocessing ====================
    _box(
        ax, 0.015, 0.65, 0.135, 0.16,
        "1. Smartphone Photo",
        "JPEG/PNG <= 15 MB\nImageValidator\n(blur, exposure, >=128px)",
        facecolor="#E0F2FE", edgecolor=C_BLUE, title_color=C_NAVY,
        active=is_act(1), dim=is_dim(1),
    )
    _box(
        ax, 0.015, 0.44, 0.135, 0.15,
        "Preprocessing",
        "Resize -> 224x224\nImageNet Mean/Std\nTensor (1, 3, 224, 224)",
        facecolor="#E0F2FE", edgecolor=C_BLUE, title_color=C_NAVY,
        active=is_act(1), dim=is_dim(1),
    )
    _box(
        ax, 0.015, 0.17, 0.135, 0.17,
        "Glasgow Checklist\n(NICE NG12)",
        "7 questions (G = 0..9)\nCB-2: G >= 3 -> Red!\nCB-3: Green only if 7/7 No",
        facecolor="#FEF3C7", edgecolor=C_AMBER, title_color="#92400E",
        active=is_act(1) or is_act(6), dim=(active_step is not None and active_step not in (1, 6)),
        title_fs=7.9, sub_fs=6.5,
    )
    _arrow(ax, 0.082, 0.65, 0.082, 0.59, color=C_BLUE, active=is_act(1), dim=is_dim(1))

    # ==================== STEP 2: 3 Backbones & Embeddings ====================
    bb_specs = [
        (0.735, "ConvNeXt-Tiny", "CNN • 8 epochs\nEmbedding: 768D", "#DBEAFE", C_BLUE),
        (0.545, "Swin-Tiny", "Window ViT • 10 epochs\nEmbedding: 768D", "#E0E7FF", "#4338CA"),
        (0.355, "DINOv2-Small", "Self-Sup ViT • 11 epochs\nEmbedding: 384D", "#EDE9FE", C_PURPLE),
    ]
    for y_b, name, sub, fc, ec in bb_specs:
        _box(ax, 0.195, y_b, 0.132, 0.115, name, sub, facecolor=fc, edgecolor=ec, title_color=C_NAVY,
             active=is_act(2), dim=is_dim(2), title_fs=9.0, sub_fs=7.3)
        _arrow(ax, 0.150, 0.515, 0.195, y_b + 0.058, color=C_BLUE, active=is_act(1) or is_act(2), dim=is_dim(1) and is_dim(2))

    # ==================== STEP 3: Branch A — 2 Linear Heads + Softmax ====================
    head_y = [0.735, 0.545, 0.355]
    for idx_h, y_b in enumerate(head_y):
        _box(
            ax, 0.355, y_b + 0.062, 0.120, 0.053,
            "Head 1 (6) -> Softmax",
            "Linear(D->6)",
            facecolor=C_WHITE, edgecolor=C_TEAL, title_color=C_TEAL,
            title_fs=7.7, sub_fs=6.8, active=is_act(3), dim=is_dim(3),
        )
        _box(
            ax, 0.355, y_b, 0.120, 0.053,
            "Head 2 (3) -> Softmax",
            "Linear(D->3)",
            facecolor=C_WHITE, edgecolor=C_RED, title_color=C_RED,
            title_fs=7.7, sub_fs=6.8, active=is_act(3), dim=is_dim(3),
        )
        _arrow(ax, 0.327, y_b + 0.078, 0.355, y_b + 0.088, color=C_TEAL, active=is_act(3), dim=is_dim(3))
        _arrow(ax, 0.327, y_b + 0.036, 0.355, y_b + 0.026, color=C_RED, active=is_act(3), dim=is_dim(3))

    # ==================== STEP 4: Soft Voting (1/3) + Temperature Scaling ====================
    _box(
        ax, 0.502, 0.655, 0.135, 0.165,
        "Soft Voting (1/3)\nHead 1: 6 Subtypes",
        "3x6 matrix -> mean\nTemp Scaling T=0.8262\n-> probs_subtype (6)",
        facecolor="#CCFBF1", edgecolor=C_TEAL, title_color=C_NAVY,
        title_fs=8.4, sub_fs=7.1, active=is_act(4), dim=is_dim(4),
    )
    _box(
        ax, 0.502, 0.435, 0.135, 0.165,
        "Soft Voting (1/3)\nHead 2: 3 Zones",
        "3x3 matrix -> mean\nTemp Scaling T=0.8583\n-> probs_triage (3)",
        facecolor="#FEE2E2", edgecolor=C_RED, title_color=C_NAVY,
        title_fs=8.4, sub_fs=7.1, active=is_act(4), dim=is_dim(4),
    )
    for y_b in head_y:
        _arrow(ax, 0.475, y_b + 0.088, 0.502, 0.735, color=C_TEAL, lw=1.2, active=is_act(4), dim=is_dim(4))
        _arrow(ax, 0.475, y_b + 0.026, 0.502, 0.515, color=C_RED, lw=1.2, active=is_act(4), dim=is_dim(4))

    # ==================== STEP 5: Branch B — Concat 1920D + L2-Norm (inside ONNX) -> k-NN (outside ONNX) ====================
    _box(
        ax, 0.275, 0.165, 0.345, 0.130,
        "Branch B (BEFORE Heads): Concat 1920D + L2-Norm",
        "ConvNeXt (768) + Swin (768) + DINOv2 (384) = 1920D\nL2 normalization -> embedding (1920) output from model.onnx",
        facecolor="#F3E8FF", edgecolor=C_PURPLE, title_color="#581C87",
        title_fs=8.5, sub_fs=7.2, active=is_act(5), dim=is_dim(5),
    )
    # Arrows from the 3 backbones down into Concat 1920D
    _arrow(ax, 0.235, 0.735, 0.305, 0.295, color=C_PURPLE, lw=1.2, ls="--", rad=0.18, active=is_act(5), dim=is_dim(5))
    _arrow(ax, 0.255, 0.545, 0.340, 0.295, color=C_PURPLE, lw=1.2, ls="--", rad=0.10, active=is_act(5), dim=is_dim(5))
    _arrow(ax, 0.265, 0.355, 0.380, 0.295, color=C_PURPLE, lw=1.4, ls="--", rad=0.0, active=is_act(5), dim=is_dim(5))

    _box(
        ax, 0.672, 0.165, 0.155, 0.130,
        "Top-3 k-NN (XAI)",
        "Cosine Similarity\nknn_index.npz (2,033 photos)\n0% test leakage",
        facecolor="#F3E8FF", edgecolor=C_PURPLE, title_color="#581C87",
        title_fs=8.5, sub_fs=7.1, active=is_act(5), dim=is_dim(5),
    )
    _arrow(ax, 0.620, 0.230, 0.672, 0.230, color=C_PURPLE, active=is_act(5), dim=is_dim(5))

    # ==================== STEP 6: Clinical Triage Engine + Glasgow ====================
    _box(
        ax, 0.672, 0.405, 0.155, 0.385,
        "Triage Engine\n(Decoupled)",
        "Head 2 (primary):\n• P(mal) >= 0.35 -> Red\n• P(pre) >= 0.25 -> Yellow\n• P(ben) >= 0.75 &\n  Entropy <= 0.75 -> Green\n\nHead 1 (safety fuse):\n• P(mel) >= 0.20 -> Red!\n\nGlasgow rules:\n• G >= 3 -> always Red\n• Green only if G = 0\n  (all 7 answers 'No')",
        facecolor="#FFFBEB", edgecolor=C_AMBER, title_color="#92400E",
        title_fs=8.5, sub_fs=6.7, active=is_act(6), dim=is_dim(6),
    )
    # From Classifier 1 (6 subtypes):
    # 1) Safety fuse arrow into Triage Engine (P(mel) >= 0.20 -> Red!)
    _arrow(ax, 0.637, 0.700, 0.672, 0.665, color=C_RED, lw=1.8, ls="--", active=is_act(6), dim=is_dim(6))
    ax.text(
        0.654,
        0.735,
        "Safety fuse\nP(mel)>=0.20",
        ha="center",
        va="bottom",
        fontsize=5.8,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FEE2E2", edgecolor=C_RED, lw=0.8),
        alpha=0.25 if is_dim(6) else 1.0,
        zorder=6,
    )
    # 2) Clean top-routed line for 6-subtype probabilities -> Telegram / PDF report (no crossing behind boxes!)
    alpha_sub = 0.25 if (is_dim(4) and is_dim(7)) else 0.95
    c_sub = "#D97706" if (is_act(4) or is_act(7)) else C_TEAL
    ax.plot(
        [0.637, 0.662, 0.662, 0.993, 0.993, 0.987],
        [0.805, 0.805, 0.848, 0.848, 0.360, 0.360],
        color=c_sub,
        lw=1.7 if not (is_act(4) or is_act(7)) else 2.5,
        ls="--",
        alpha=alpha_sub,
        zorder=4,
    )
    ax.text(
        0.825,
        0.856,
        "6-subtype scores (bcc..nev) -> directly to Telegram / PDF report",
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#CCFBF1", edgecolor=C_TEAL, lw=0.8),
        alpha=0.25 if (is_dim(4) and is_dim(7)) else 1.0,
        zorder=6,
    )
    # From Classifier 2 (3 zones) -> Triage Engine (main signal)
    _arrow(ax, 0.637, 0.515, 0.672, 0.530, color=C_RED, lw=2.0, active=is_act(6), dim=is_dim(6))
    # Glasgow arrow cleanly routing under ONNX up into Triage Engine
    _arrow(ax, 0.150, 0.170, 0.715, 0.405, color=C_AMBER, lw=1.6, ls="-.", rad=0.26, active=is_act(6), dim=is_dim(6))

    # ==================== STEP 7: Final Outputs ====================
    _box(
        ax, 0.855, 0.715, 0.132, 0.088,
        "● RED (Urgent)",
        "In-person specialist",
        facecolor="#FEE2E2", edgecolor=C_RED, title_color=C_RED,
        title_fs=7.8, sub_fs=6.6, active=is_act(7), dim=is_dim(7),
    )
    _box(
        ax, 0.855, 0.595, 0.132, 0.088,
        "● YELLOW (Routine)",
        "Consult / uncertain",
        facecolor="#FEF3C7", edgecolor=C_AMBER, title_color="#92400E",
        title_fs=7.8, sub_fs=6.6, active=is_act(7), dim=is_dim(7),
    )
    _box(
        ax, 0.855, 0.475, 0.132, 0.088,
        "● GREEN (Low Risk)",
        "Self-monitor (if G=0)",
        facecolor="#DCFCE7", edgecolor=C_GREEN, title_color=C_GREEN,
        title_fs=7.8, sub_fs=6.6, active=is_act(7), dim=is_dim(7),
    )
    _box(
        ax, 0.855, 0.165, 0.132, 0.275,
        "Telegram Reply\n+ Doctor PDF Memo",
        "• 6-subtype scores\n• Triage zone\n• Top-3 k-NN analogs\n  (never alters zone!)\n• Zero-Anchoring PDF\n• Photo purged from RAM",
        facecolor="#E0F2FE", edgecolor=C_NAVY, title_color=C_NAVY,
        title_fs=7.7, sub_fs=6.4, active=is_act(7), dim=is_dim(7),
    )
    _arrow(ax, 0.827, 0.720, 0.855, 0.758, color=C_RED, active=is_act(7), dim=is_dim(7))
    _arrow(ax, 0.827, 0.635, 0.855, 0.639, color=C_AMBER, active=is_act(7), dim=is_dim(7))
    _arrow(ax, 0.827, 0.540, 0.855, 0.519, color=C_GREEN, active=is_act(7), dim=is_dim(7))
    # k-NN straight to Telegram / PDF (explicitly bypassing Triage Engine!)
    _arrow(ax, 0.827, 0.230, 0.855, 0.230, color=C_PURPLE, lw=1.7, ls="--", active=is_act(5) or is_act(7), dim=is_dim(5) and is_dim(7))
    ax.text(
        0.750,
        0.310,
        "Advisory XAI (does not alter zone!)",
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
        color=C_PURPLE,
        alpha=0.30 if (is_dim(5) and is_dim(7)) else 1.0,
        zorder=4,
    )

    # Bottom caption bar
    if active_step is None:
        footer_txt = (
            "2 parallel branches inside model.onnx: Branch A (2 linear heads -> Softmax -> Soft Voting 1/3 -> Temp Scaling -> Thresholds + Glasgow)\n"
            "and Branch B (BEFORE heads: Concat 768 + 768 + 384 = 1920D -> L2-Norm -> Top-3 k-NN advisory). Full CPU latency ~ 109.7 ms."
        )
        bar_fc = "#E2E8F0"
        txt_col = C_NAVY
    else:
        footer_txt = STEPS[active_step - 1][2]
        bar_fc = "#FEF08A"
        txt_col = "#713F12"

    ax.add_patch(patches.Rectangle((0.0, 0.0), 1.0, 0.098, facecolor=bar_fc, edgecolor="none", zorder=5))
    ax.text(0.5, 0.049, footer_txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col, zorder=6)

    return fig


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Static 300-DPI blueprint PNG
    fig_static = draw_diagram(active_step=None, dpi=260)
    fig_static.savefig(OUT_PNG, dpi=260)
    plt.close(fig_static)
    print(f"Saved static diagram: {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")

    # 2. 7-step animated GIF (+ final overview frame)
    frames = []
    for step_id in list(range(1, 8)) + [None]:
        fig_f = draw_diagram(active_step=step_id, dpi=115)
        buf = io.BytesIO()
        fig_f.savefig(buf, format="png", dpi=115)
        plt.close(fig_f)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=256))

    durations = [2600] * 7 + [3500]  # ms per frame
    frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF: {OUT_GIF} ({OUT_GIF.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
