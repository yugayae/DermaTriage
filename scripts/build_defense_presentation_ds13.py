"""Generate the clean, visual-first 13-slide Data Science Defense Presentation for DermaTriage v1.0.

Output:
    docs/DermaTriage_v1_Defense_Presentation_DS13.pptx
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = PROJECT_ROOT / "docs" / "DermaTriage_v1_Defense_Presentation_DS13.pptx"

NAVY = RGBColor(15, 41, 66)
TEAL = RGBColor(15, 118, 110)
BLUE = RGBColor(29, 78, 216)
CRIMSON = RGBColor(185, 28, 28)
AMBER = RGBColor(180, 83, 9)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
DARK_TXT = RGBColor(30, 41, 59)
MUTED_TXT = RGBColor(100, 116, 139)
BORDER_GRAY = RGBColor(203, 213, 225)

FONT_MAIN = "Segoe UI"


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_header(slide, title: str, subtitle: str, slide_num: int, total: int = 13) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.95), Inches(13.333), Inches(0.05))
    acc.fill.solid()
    acc.fill.fore_color.rgb = TEAL
    acc.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.10), Inches(11.6), Inches(0.48))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tb_sub = slide.shapes.add_textbox(Inches(0.45), Inches(0.57), Inches(12.4), Inches(0.32))
    tf_s = tb_sub.text_frame
    tf_s.word_wrap = True
    tf_s.margin_left = tf_s.margin_top = tf_s.margin_right = tf_s.margin_bottom = 0
    ps = tf_s.paragraphs[0]
    ps.text = subtitle
    ps.font.name = FONT_MAIN
    ps.font.size = Pt(12)
    ps.font.color.rgb = RGBColor(203, 224, 240)

    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.16), Inches(12.4), Inches(0.26))
    pf = ft.text_frame.paragraphs[0]
    pf.text = "DermaTriage v1.0  •  Data Science Capstone Project  •  Not a medical device"
    pf.font.name = FONT_MAIN
    pf.font.size = Pt(9)
    pf.font.color.rgb = MUTED_TXT


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    big_val: str,
    label: str,
    accent: RGBColor,
    sub: str = "",
    big_pt: int = 24,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.11), Inches(height))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.30), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = big_val
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(big_pt)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = label
    p2.space_before = Pt(2)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(12.5)
    p2.font.bold = True
    p2.font.color.rgb = DARK_TXT

    if sub:
        p3 = tf.add_paragraph()
        p3.text = sub
        p3.space_before = Pt(3)
        p3.font.name = FONT_MAIN
        p3.font.size = Pt(10.5)
        p3.font.color.rgb = MUTED_TXT


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    highlight_row: int | None = None,
    font_size: int = 11,
) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, r_vals in enumerate(rows, start=1):
        hl = (highlight_row is not None and (r_idx - 1) == highlight_row)
        bg = RGBColor(225, 245, 238) if hl else (WHITE if r_idx % 2 == 1 else LIGHT_BG)
        for c_idx, val in enumerate(r_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.bold = hl or (c_idx == 0)
            p.font.color.rgb = NAVY if hl else DARK_TXT


def build_ds13_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Clean Title Slide (No jargon, no metrics!)
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(5.15))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.15), Inches(13.333), Inches(0.09))
    acc.fill.solid()
    acc.fill.fore_color.rgb = TEAL
    acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.15), Inches(11.6), Inches(3.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "DermaTriage"
    p.font.name = FONT_MAIN
    p.font.size = Pt(52)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Hybrid System for Smartphone Skin Lesion Analysis\nand 3-Zone Clinical Triage"
    p2.space_before = Pt(16)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(23)
    p2.font.color.rgb = RGBColor(210, 232, 245)

    p3 = tf.add_paragraph()
    p3.text = "Multi-Task Ensemble (ConvNeXt + Swin + DINOv2)  •  Patch Localizer  •  k-NN XAI  •  Glasgow Checklist (NICE NG12)"
    p3.space_before = Pt(24)
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(145, 225, 200)

    # Bottom clean meta + medical disclaimer
    tb_m = s1.shapes.add_textbox(Inches(0.85), Inches(5.55), Inches(11.6), Inches(1.3))
    tfm = tb_m.text_frame
    tfm.word_wrap = True
    pm1 = tfm.paragraphs[0]
    pm1.text = "Data Science Capstone Project  •  Version 1.0  •  2026"
    pm1.font.name = FONT_MAIN
    pm1.font.size = Pt(15)
    pm1.font.bold = True
    pm1.font.color.rgb = NAVY

    pm2 = tfm.add_paragraph()
    pm2.text = "Experimental research prototype for clinical triage routing. Not a medical device and does not provide a clinical diagnosis."
    pm2.space_before = Pt(10)
    pm2.font.name = FONT_MAIN
    pm2.font.size = Pt(11.5)
    pm2.font.color.rgb = MUTED_TXT
    set_notes(s1, "Slide 1: Introducing our Data Science capstone — DermaTriage v1.0. It analyzes everyday smartphone lesion photos to support safe 3-zone clinical routing. Up front disclaimer: experimental research prototype, not a clinical diagnosis.")

    # ------------------------------------------------------------------
    # SLIDE 2: Actual Problem Visualization + Project Goal
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem & Project Goal", "Why a standard binary 'cancer / non-cancer' classifier is not enough", 2)

    # Left: 3 Visual Problem Cards
    add_card(
        s2, 0.45, 1.25, 6.05, 1.7,
        "1. Asymmetric Cost of Error",
        "Missing melanoma can be life-threatening",
        CRIMSON,
        "Yet referring 100% of healthy users overwhelms clinics -> we need a calibrated risk vs specificity balance.",
        big_pt=18,
    )
    add_card(
        s2, 0.45, 3.15, 6.05, 1.7,
        "2. Challenging Smartphone Photos",
        "Distant shots, blur, and variable lighting",
        AMBER,
        "Without a dermoscope a lesion often occupies < 2% of the frame, and early melanoma mimics a nevus.",
        big_pt=18,
    )
    add_card(
        s2, 0.45, 5.05, 6.05, 1.7,
        "3. Limits of a Single Snapshot",
        "Even dermatologists need lesion history",
        BLUE,
        "Patient-reported symptoms (growth, bleeding, color change) must be combined via the Glasgow checklist.",
        big_pt=18,
    )

    # Right: Goal + 3 Triage Zones Table
    add_card(
        s2, 6.8, 1.25, 6.05, 2.35,
        "DermaTriage Goal",
        "Safe routing across 3 triage zones + 6 subtypes",
        TEAL,
        "Combine a Multi-Task vision ensemble, automatic lesion localization, advisory k-NN, and the 7-point Glasgow checklist (NICE NG12).",
        big_pt=20,
    )
    add_table(
        s2, 6.8, 3.9, 6.05, 2.85,
        ["Triage Zone", "Subtypes", "Patient Pathway"],
        [
            ["● RED (Malignant)", "mel, bcc, scc", "Urgent dermatologist visit"],
            ["● YELLOW (Precancer)", "ack / uncertain", "Routine consultation"],
            ["● GREEN (Benign)", "nev, sek", "Self-monitoring (G=0 only)"],
        ],
        col_widths=[2.05, 1.65, 2.35],
        font_size=11.5,
    )
    set_notes(s2, "Slide 2: Three core challenges solved by DermaTriage: asymmetric clinical risk, uncontrolled smartphone photography, and the need for symptom history alongside a single image. Hence 3-zone routing + 6 subtypes + Glasgow checklist.")

    # ------------------------------------------------------------------
    # SLIDE 3: Static Full Dataflow Blueprint (Enlarged Fonts!)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "Architecture: End-to-End Image Journey to Triage & k-NN",
        "Two parallel branches: Branch A (2 heads -> Softmax -> Soft Voting 1/3) and Branch B (1920D -> Top-3 k-NN)",
        3,
    )
    add_picture_fit(s3, PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_full.png", 0.18, 1.04, 12.97, 6.05)
    set_notes(s3, "Slide 3: Walkthrough of the unified ONNX graph. A 224x224 photo enters 3 backbones (768D / 768D / 384D). Branch A runs 2 linear heads (6 and 3 classes), Softmax, equal 1/3 Soft Voting, and Temperature Scaling. Head 1 outputs 6 subtypes and backs up Head 2 with P(mel)>=0.20. Branch B concatenates pre-head embeddings into 1920D, applies L2 normalization, and retrieves advisory Top-3 k-NN neighbors (never altering the triage zone).")

    # ------------------------------------------------------------------
    # SLIDE 4: Datasets, Cleaning & 0% Leakage
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Data, Cleaning & 0% Patient Leakage (Phase 1)", "Public clinical (non-dermoscopic) cohorts only, zero manual relabeling", 4)

    add_picture_fit(s4, PROJECT_ROOT / "artifacts/visualizations/slide5_data_cleaning_funnel.png", 0.30, 1.12, 12.73, 4.38)
    add_card(s4, 0.45, 5.65, 3.9, 1.32, "0% Leakage", "StratifiedGroupKFold", TEAL, "Grouped strictly by patient_id + SHA-256", big_pt=22)
    add_card(s4, 4.72, 5.65, 3.9, 1.32, "-1,815 Photos", "Removed in EDA", CRIMSON, "Fitzpatrick17k (SFS watermark) + unmapped", big_pt=22)
    add_card(s4, 8.98, 5.65, 3.9, 1.32, "656 DDI", "Locked External Test", BLUE, "Strictly isolated until final blind test", big_pt=22)
    set_notes(s4, "Slide 4: Data cleaning funnel: from 9,106 candidates we excluded Fitzpatrick17k (SFS watermark shortcut) and 1,220 unmapped ISIC photos, leaving 7,291 working images (6,924 Dev Pool + 367 Internal Test) plus 656 external Stanford DDI images with 0% patient leakage.")

    # ------------------------------------------------------------------
    # SLIDE 5: Model Evolution (Baseline -> Ensemble)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Model Evolution: Baseline to 3-Backbone Ensemble", "5-Fold CV across the full Dev Pool (n = 6,924) under identical splits", 5)

    add_picture_fit(s5, PROJECT_ROOT / "artifacts/visualizations/slide6_model_progression.png", 0.30, 1.12, 12.73, 4.38)
    add_card(s5, 0.45, 5.65, 3.9, 1.32, "+9.93 pp", "Over Baseline (p < 0.001)", TEAL, "Ensemble beats best single model (+2.34 pp)", big_pt=22)
    add_card(s5, 4.72, 5.65, 3.9, 1.32, "1/3 • 1/3 • 1/3", "Equal Soft Voting", BLUE, "Backbones within ~1% — no weight overfitting", big_pt=21)
    add_card(s5, 8.98, 5.65, 3.9, 1.32, "Linear > MLP", "5-Fold Head Ablation", NAVY, "MLP over 1920D overfits (-3.18 pp)", big_pt=21)
    set_notes(s5, "Slide 5: Progression from EfficientNet-B0 (0.5905) through Weighted CE and Optuna tuning to our heterogeneous ConvNeXt + Swin + DINOv2 ensemble (0.6898 full pool / 0.7353 clean patient_id pool). Linear heads outperformed MLP and equal 1/3 weights prevented overfitting.")

    # ------------------------------------------------------------------
    # SLIDE 6: Simple Calibration + Thresholds + Glasgow (NO Mondrian/CRC/DCA!)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Probability Calibration, Triage Thresholds & Glasgow Checklist", "Well-calibrated probabilities (Temperature Scaling) + clinical safety gates", 6)

    add_picture_fit(s6, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig5_calibration_reliability.png", 0.35, 1.15, 6.75, 5.75)

    add_table(
        s6, 7.3, 1.25, 5.6, 2.75,
        ["Frozen Threshold (Dev OOF)", "Value"],
        [
            ["P(malignant) -> RED (Head 2)", ">= 0.35"],
            ["P(melanoma) -> RED (Head 1 fuse)", ">= 0.20"],
            ["P(precancer) -> YELLOW", ">= 0.25"],
            ["P(benign) & Entropy -> GREEN", ">= 0.75 / <= 0.75"],
        ],
        col_widths=[3.85, 1.75],
        font_size=11.5,
    )
    add_card(
        s6, 7.3, 4.25, 5.6, 1.25,
        "ECE: 0.06 -> 0.03",
        "Temperature Scaling (T = 0.83 / 0.86)",
        TEAL,
        "Probabilities match empirical error rates",
        big_pt=20,
    )
    add_card(
        s6, 7.3, 5.65, 5.6, 1.25,
        "Glasgow (NICE NG12)",
        "G >= 3 -> RED  •  Green only if 7/7 'No'",
        CRIMSON,
        "Catches hard cases even when photos are blurry",
        big_pt=18,
    )
    set_notes(s6, "Slide 6: Temperature Scaling cuts ECE from 0.06 to ~0.03 so thresholds behave reliably. Right: frozen Dev OOF thresholds (including the P(mel)>=0.20 safety fuse) and the two Glasgow checklist rules.")

    # ------------------------------------------------------------------
    # SLIDE 7: Patch-Localizer — PatchCore Mini-Pipeline + REAL BEFORE->AFTER!
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Patch-Localizer (Auto-Crop): Adapting PatchCore to Skin", "Locates tiny lesions (< 1% frame) via healthy-skin k-Center Coreset and extracts macro crop", 7)

    # Compact 4-step PatchCore-inspired pipeline strip
    pc_steps = [
        ("1. Patch Grid", "12D CIE L*a*b* + Sobel\nat 320-448 px scan (CPU)", NAVY),
        ("2. Healthy Skin Bank", "PatchCore: k-Center Coreset\nof normal skin references", BLUE),
        ("3. Anomaly Map", "Distance to skin bank\n+ 8-way radial contrast", AMBER),
        ("4. Auto-Crop (+25%)", "Crop from raw original\n3264x2448 -> x12.1 zoom", TEAL),
    ]
    box_w, box_h, gap = 2.84, 0.86, 0.36
    start_x, strip_y = 0.45, 1.08
    for idx, (st_title, st_desc, st_col) in enumerate(pc_steps):
        bx = start_x + idx * (box_w + gap)
        box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(strip_y), Inches(box_w), Inches(box_h))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT_BG
        box.line.color.rgb = st_col
        box.line.width = Pt(1.5)

        bar_top = s7.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(bx), Inches(strip_y), Inches(box_w), Inches(0.08))
        bar_top.fill.solid()
        bar_top.fill.fore_color.rgb = st_col
        bar_top.line.fill.background()

        tb = s7.shapes.add_textbox(Inches(bx + 0.10), Inches(strip_y + 0.11), Inches(box_w - 0.20), Inches(0.72))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p1 = tf.paragraphs[0]
        p1.text = st_title
        p1.alignment = PP_ALIGN.CENTER
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(11.5)
        p1.font.bold = True
        p1.font.color.rgb = st_col

        p2 = tf.add_paragraph()
        p2.text = st_desc
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(2)
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = DARK_TXT

        if idx < len(pc_steps) - 1:
            arr = s7.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(bx + box_w + 0.06),
                Inches(strip_y + 0.31),
                Inches(gap - 0.12),
                Inches(0.24),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED_TXT
            arr.line.fill.background()

    add_picture_fit(s7, PROJECT_ROOT / "artifacts/visualizations/slide7_localizer_before_after.png", 0.35, 2.02, 12.63, 3.72)
    add_card(s7, 0.45, 5.82, 3.9, 1.24, "x12.1 Zoom", "From 3264x2448 Original", TEAL, "Preserves lesion texture lost on naive resize", big_pt=21)
    add_card(s7, 4.72, 5.82, 3.9, 1.24, "+52 pp F1", "At 4.0x Distance", BLUE, "Melanoma Red Recall: 55% -> 97.5%", big_pt=21)
    add_card(s7, 8.98, 5.82, 3.9, 1.24, "Adaptive", "Distant Shots Only", NAVY, "71% of macro photos stay uncropped", big_pt=20)
    set_notes(s7, "Slide 7: How our Patch-Localizer adapts PatchCore: instead of industrial defects, we build a k-Center Coreset bank of healthy skin using 12D CIE L*a*b* + Sobel descriptors (within-image + global Dev Pool) combined with 8-way radial CIE L*a*b* contrast. On wide clinical photo ISIC_5009385 it locates the <1% lesion and extracts a +25% padded macro crop, recovering +52 pp F1 on distant views.")

    # ------------------------------------------------------------------
    # SLIDE 8: Blind Internal Test (n = 367) — Clean 2-Bar Dev vs Test!
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Blind Internal Test (n = 367, 231 Unseen Patients)", "Single-shot evaluation of frozen model — zero overfitting!", 8)

    add_picture_fit(s8, PROJECT_ROOT / "artifacts/visualizations/slide8_generalization_clean2.png", 0.35, 1.12, 12.6, 4.38)
    add_card(s8, 0.45, 5.65, 2.95, 1.32, "0.9331", "Triage ROC-AUC", TEAL, "95% CI [0.898, 0.964]", big_pt=24)
    add_card(s8, 3.62, 5.65, 2.95, 1.32, "0.8698", "Triage Macro-F1", BLUE, "Above Dev OOF (0.806)", big_pt=24)
    add_card(s8, 6.79, 5.65, 2.95, 1.32, "0.6947", "Subtype Macro-F1", NAVY, "Balanced Acc = 0.705", big_pt=24)
    add_card(s8, 9.96, 5.65, 2.95, 1.32, "1.15%", "Malignant FRR (G=0)", CRIMSON, "2/174 (0% no checklist)", big_pt=24)
    set_notes(s8, "Slide 8: Headline result — single-shot blind test on 367 photos from 231 unseen patients. Metrics held steady or improved relative to CV: Triage ROC-AUC 0.9331, Triage F1 0.8698, and malignant FRR only 1.15%.")

    # ------------------------------------------------------------------
    # SLIDE 9: Internal Test — Full-Width Enlarged Confusion Matrices
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Internal Test (367): Confusion Matrices (6 Subtypes & 3 Zones)", "SCC <-> BCC confusion stays inside the malignant group (92.5% of cancers routed to Red)", 9)

    add_picture_fit(s9, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig2_confusion_matrices.png", 0.35, 1.08, 12.63, 5.95)
    set_notes(s9, "Slide 9: Enlarged 6-subtype (left) and 3-zone triage (right) confusion matrices. Most misclassifications occur between SCC and BCC — both map to Red, so clinical triage routing remains safe.")

    # ------------------------------------------------------------------
    # SLIDE 10: Visual Error Analysis — Large Readable 2x3 Gallery!
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Internal Test (367): Visual Error Analysis", "Top row: 3 hard non-Red melanomas • Bottom row: false alarm & confident TP", 10)

    add_picture_fit(s10, PROJECT_ROOT / "artifacts/visualizations/slide10_internal_errors_large6.png", 0.25, 1.08, 12.83, 6.0)
    set_notes(s10, "Slide 10: Six representative examples. Top row shows all 3 non-Red melanomas: visually they mimic benign keratosis or flat nevi, showing why the Glasgow symptom checklist is vital. Bottom row shows an atypical keratosis false alarm and two confident cancer detections (P=0.99).")

    # ------------------------------------------------------------------
    # SLIDE 11: External Stress-Test Stanford DDI (Unified Single Slide!)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "External Stress-Test: Stanford DDI (n = 656) & Phototypes FST I-VI", "Honest audit of scope boundaries on an unseen clinic without threshold retuning", 11)

    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig1_domain_shift_progression.png", 0.25, 1.10, 6.35, 4.35)
    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig2_fitzpatrick_disparity.png", 6.72, 1.10, 6.35, 4.35)

    add_card(s11, 0.45, 5.62, 3.9, 1.35, "0.653 AUC", "Mapped 6 Known Classes", BLUE, "All 656 = 0.567 (48% rare OOD diseases)", big_pt=22)
    add_card(s11, 4.72, 5.62, 3.9, 1.35, "0.437 AUC", "Dark Skin FST V-VI", CRIMSON, "Mirrors Science Advances 2022 (training gap)", big_pt=22)
    add_card(s11, 8.98, 5.62, 3.9, 1.35, "100% / 99.4%", "FRR Safety Held!", TEAL, "21/21 melanomas & 170/171 cancers non-Green", big_pt=21)
    set_notes(s11, "Slide 11: External Stanford DDI stress test (656 photos). AUC drops due to 48% rare unseen diagnoses and FST V-VI under-representation (0.437) — reproducing Stanford's Science Advances 2022 paper. Crucially, 3-zone safety kept 100% of melanomas (21/21) and 99.4% of all cancers (170/171, FRR=0.58%) out of Green!")

    # ------------------------------------------------------------------
    # SLIDE 12: 4-Way VLM / LLM Benchmark (Single Clean Enlarged Slide!)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "VLM / LLM Comparison (n = 1,023): DermaTriage vs GPT-5 & MedGemma 2", "Identical describe-first prompt across both blind tests (Internal 367 + DDI 656)", 12)

    add_picture_fit(s12, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig1_4way_onnx_vs_gpt5_vs_medgemma_vs_gpt41mini.png", 0.25, 1.06, 12.83, 4.18)

    add_table(
        s12, 0.35, 5.30, 12.63, 1.78,
        ["Model", "Internal Sub F1", "Internal AUC", "Internal FRR", "DDI FST V-VI AUC", "DDI Mel FRR"],
        [
            ["DermaTriage v1.0 (Our Ensemble)", "0.6947", "0.9331", "1.15%", "0.4368 (FRR 2.1%)", "0.0% (0/21)"],
            ["OpenAI GPT-5 (flagship, Cloud)", "0.4948", "0.8588", "3.45%", "0.5100 (FRR 60.4%)", "66.7% (14/21)"],
            ["Google MedGemma 2 E4B (Local)", "0.3433", "0.7520", "9.77%", "0.6125 (OOD 0.621)", "76.2% (16/21)"],
            ["OpenAI GPT-4.1-mini (Cloud)", "0.3056", "0.6916", "1.72%", "0.5776 (FRR 31.3%)", "42.9% (9/21)"],
        ],
        col_widths=[3.65, 1.55, 1.45, 1.45, 2.45, 2.08],
        highlight_row=0,
        font_size=10.5,
    )
    set_notes(s12, "Slide 12: 4-way zero-shot VLM/LLM benchmark across all 1,023 test photos. On Internal Test our compact CPU ensemble outperformed even OpenAI GPT-5 (+20 pp Sub F1, +7.4 pp AUC, 3x lower FRR). On DDI all 3 VLMs failed safety: GPT-5 dropped to 0.51 AUC on dark skin and sent 14/21 melanomas (66.7%) to Green! Local MedGemma 2 beat GPT-5 on OOD and FST V-VI.")

    # ------------------------------------------------------------------
    # SLIDE 13: Summary (Proposal Target -> Achieved) & Detailed Roadmap v2.0
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Project Summary (Target -> Achieved) & v2.0 Roadmap", "Verification against Project Proposal targets and concrete next steps", 13)

    add_table(
        s13, 0.45, 1.14, 12.43, 3.25,
        ["Project Proposal Metric", "Target", "Achieved (Internal Test 367)"],
        [
            ["Clean dataset without patient_id leakage", ">= 5,000 photos", "7,291 + 656 DDI (0% leakage)"],
            ["Classifier 1 (6 subtypes, Macro-F1)", ">= 0.65", "0.6947 (Balanced Acc 0.705)"],
            ["Classifier 2 (3 zones, Macro-F1 / AUC)", ">= 0.70 / >= 0.85", "0.8698 / 0.9331"],
            ["Dangerous misses (Malignant Green FRR)", "<= 3.0%", "1.15% (DDI: 0.58%, 0/21 melanomas)"],
            ["Probability calibration (ECE)", "<= 0.05", "0.038 / 0.032 (untuned)"],
            ["Gain vs Baseline and VLM / LLM", "Improve over Baseline", "+9.93 pp • outperforms OpenAI GPT-5"],
        ],
        col_widths=[5.20, 2.75, 4.48],
        highlight_row=2,
        font_size=11,
    )

    lbl = s13.shapes.add_textbox(Inches(0.45), Inches(4.52), Inches(12.4), Inches(0.36))
    lp = lbl.text_frame.paragraphs[0]
    lp.text = "v2.0 Development Roadmap:"
    lp.font.name = FONT_MAIN
    lp.font.size = Pt(14)
    lp.font.bold = True
    lp.font.color.rgb = NAVY

    roadmap_cards = [
        (
            "1. Data & Equity",
            CRIMSON,
            [
                "Expand dark phototypes (FST V-VI) and rare dermatoses to close Domain Shift.",
                "Retrain without ISIC MILK (CC BY-NC) on a permissive CC-BY pool for commercial readiness.",
            ],
        ),
        (
            "2. Local Hybrid ONNX + VLM",
            BLUE,
            [
                "Keep calibrated ONNX as the safe triage core (FRR ~1%, 110 ms CPU).",
                "Add local MedGemma 2 as a private OOD and dialogue layer with zero cloud upload.",
            ],
        ),
        (
            "3. Longitudinal (t1 -> t2) & Skin Map",
            TEAL,
            [
                "Compare paired lesion photos over time (evolution — criterion E in ABCDE).",
                "Multi-lesion 'Ugly Duckling' screening and risk-zone-filtered k-NN.",
            ],
        ),
    ]
    cw, ch, cgap = 3.94, 2.08, 0.305
    for idx, (ctitle, ccol, cbullets) in enumerate(roadmap_cards):
        cx = 0.45 + idx * (cw + cgap)
        cy = 4.94
        card = s13.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(cy), Inches(cw), Inches(ch))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT_BG
        card.line.color.rgb = BORDER_GRAY
        card.line.width = Pt(1.0)

        top_bar = s13.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx), Inches(cy), Inches(cw), Inches(0.09))
        top_bar.fill.solid()
        top_bar.fill.fore_color.rgb = ccol
        top_bar.line.fill.background()

        tb = s13.shapes.add_textbox(Inches(cx + 0.16), Inches(cy + 0.16), Inches(cw - 0.32), Inches(ch - 0.24))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p0 = tf.paragraphs[0]
        p0.text = ctitle
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(13)
        p0.font.bold = True
        p0.font.color.rgb = ccol

        for btxt in cbullets:
            pb = tf.add_paragraph()
            pb.text = f"• {btxt}"
            pb.space_before = Pt(6)
            pb.font.name = FONT_MAIN
            pb.font.size = Pt(10.5)
            pb.font.color.rgb = DARK_TXT

    set_notes(s13, "Slide 13: Summary strictly mapped to Project Proposal targets — every primary objective was met or exceeded on blind tests. Bottom shows 3 concrete v2.0 directions. Thank you for your attention — happy to take questions!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved clean 13-slide DS presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_ds13_deck()
