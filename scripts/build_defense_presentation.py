"""Generate clean 20-slide 16:9 PowerPoint presentation for DermaTriage v1.0 Defense.

Follows docs/MENTOR_REQUIREMENTS_AND_PRESENTATION_PLAN.md:
- Widescreen slides (20-25 min defense)
- Zero code screenshots, 100% English, clean typography, generous whitespace
- Real high-res charts embedded directly from artifacts/ with aspect-ratio preservation
- Full English speaker notes embedded in every slide
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PPTX = PROJECT_ROOT / "docs" / "DermaTriage_v1_Defense_Presentation.pptx"

# Clean Clinical Color Palette
NAVY = RGBColor(15, 41, 66)        # #0F2942
TEAL = RGBColor(27, 158, 119)      # #1B9E77
BLUE = RGBColor(43, 92, 143)       # #2B5C8F
CRIMSON = RGBColor(192, 57, 43)    # #C0392B
AMBER = RGBColor(214, 137, 16)     # #D68910
DARK_TXT = RGBColor(33, 37, 41)    # #212529
MUTED_TXT = RGBColor(95, 107, 122) # #5F6B7A
LIGHT_BG = RGBColor(244, 247, 250) # #F4F7FA
WHITE = RGBColor(255, 255, 255)
BORDER_CLR = RGBColor(216, 224, 232)

FONT_MAIN = "Segoe UI"


def set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_header(slide, title: str, subtitle: str, slide_num: int, total: int = 16) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.92))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Teal accent line under header
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.92), Inches(13.333), Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.10), Inches(11.8), Inches(0.46))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_MAIN
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Subtitle
    stb = slide.shapes.add_textbox(Inches(0.45), Inches(0.56), Inches(11.8), Inches(0.30))
    stf = stb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_MAIN
    sp.font.size = Pt(12)
    sp.font.color.rgb = RGBColor(198, 214, 230)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.15), Inches(10.5), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fp.text = "DermaTriage v1.0  |  Research prototype for clinical triage (not a medical device)"
    fp.font.name = FONT_MAIN
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED_TXT

    num_tb = slide.shapes.add_textbox(Inches(12.0), Inches(7.13), Inches(0.95), Inches(0.30))
    ntf = num_tb.text_frame
    ntf.margin_right = 0
    np_ = ntf.paragraphs[0]
    np_.text = f"{slide_num} / {total}"
    np_.alignment = PP_ALIGN.RIGHT
    np_.font.name = FONT_MAIN
    np_.font.size = Pt(10)
    np_.font.bold = True
    np_.font.color.rgb = NAVY


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: List[Tuple[str, str]],
    font_size: int = 13,
    bg_card: bool = True,
) -> None:
    if bg_card:
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT_BG
        card.line.color.rgb = BORDER_CLR
        card.line.width = Pt(1)
        pad = 0.18
    else:
        pad = 0.0

    tb = slide.shapes.add_textbox(Inches(left + pad), Inches(top + pad), Inches(width - 2 * pad), Inches(height - 2 * pad))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    for idx, (bold_prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        p.line_spacing = 1.18
        r0 = p.add_run()
        r0.text = "• "
        r0.font.name = FONT_MAIN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = TEAL

        if bold_prefix:
            r1 = p.add_run()
            r1.text = bold_prefix + " "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK_TXT


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent_color: RGBColor = TEAL,
    sublabel: str = "",
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent_color
    card.line.width = Pt(1.8)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.10), Inches(width - 0.24), Inches(height - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.text = value
    p1.alignment = PP_ALIGN.CENTER
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = accent_color

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(3)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(11.5)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    if sublabel:
        p3 = tf.add_paragraph()
        p3.text = sublabel
        p3.alignment = PP_ALIGN.CENTER
        p3.space_before = Pt(2)
        p3.font.name = FONT_MAIN
        p3.font.size = Pt(9.5)
        p3.font.color.rgb = MUTED_TXT


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.exists():
        box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(max_w), Inches(max_h))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT_BG
        box.text_frame.text = f"[Missing image: {img_path.name}]"
        return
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


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    highlight_row: Optional[int] = None,
    font_size: int = 10.5,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        is_hl = (highlight_row is not None and (r_idx - 1) == highlight_row)
        bg = RGBColor(225, 245, 238) if is_hl else (WHITE if r_idx % 2 == 1 else LIGHT_BG)
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            p.font.name = FONT_MAIN
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or (c_idx == 0)
            p.font.color.rgb = NAVY if is_hl else DARK_TXT


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.55))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    acc = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.55), Inches(13.333), Inches(0.08))
    acc.fill.solid()
    acc.fill.fore_color.rgb = TEAL
    acc.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.7), Inches(0.85), Inches(11.9), Inches(1.2))
    p = tb.text_frame.paragraphs[0]
    p.text = "DermaTriage v1.0"
    p.font.name = FONT_MAIN
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tb.text_frame.add_paragraph()
    p2.text = "Hybrid System for Smartphone Skin Lesion Analysis\nand Risk-Controlled 3-Zone Clinical Triage"
    p2.space_before = Pt(12)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(200, 224, 236)

    p3 = tb.text_frame.add_paragraph()
    p3.text = "Multi-Task Ensemble (ConvNeXt + Swin + DINOv2) • Patch Localizer • Mondrian Conformal • Glasgow Checklist (NICE NG12) • ONNX CPU"
    p3.space_before = Pt(16)
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(145, 220, 195)

    add_kpi_card(s1, 0.7, 4.95, 2.8, 1.45, "0.9331", "Triage ROC-AUC", TEAL, "Blind Internal Test (n=367)")
    add_kpi_card(s1, 3.75, 4.95, 2.8, 1.45, "1.15%", "Malignant FRR (G=0)", BLUE, "0.00% without checklist (0/174)")
    add_kpi_card(s1, 6.8, 4.95, 2.8, 1.45, "109.7 ms", "ONNX Runtime CPU", TEAL, "p95 = 125.6 ms (CPU only)")
    add_kpi_card(s1, 9.85, 4.95, 2.8, 1.45, "0%", "Data Leakage", NAVY, "6,924 Dev + 367 Int + 656 DDI")

    disc = s1.shapes.add_textbox(Inches(0.7), Inches(6.65), Inches(11.9), Inches(0.5))
    dp = disc.text_frame.paragraphs[0]
    dp.text = "Experimental research prototype for clinical triage routing. Not a medical device and does not provide clinical diagnoses."
    dp.alignment = PP_ALIGN.CENTER
    dp.font.name = FONT_MAIN
    dp.font.size = Pt(10.5)
    dp.font.color.rgb = MUTED_TXT

    set_notes(s1, "Slide 1 (1 min): Introducing DermaTriage v1.0 — an early clinical routing system for skin lesions captured with standard smartphone cameras. Up front disclaimer: the system does not diagnose; it triages cases into 3 risk zones. Bottom strip shows blind evaluation on 231 unseen patients: Triage ROC-AUC 0.9331, false reassurance 1.15%, and 109.7 ms CPU inference.")

    # ------------------------------------------------------------------
    # SLIDE 2: Problem, Asymmetric Cost & 2-Head + 3-Zone Architecture (Visual Cards)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem & 3-Zone Triage + Glasgow Checklist", "Asymmetric error cost: missing cancer is far more dangerous than a false alarm", 2)

    add_kpi_card(s2, 0.45, 1.25, 5.75, 1.55, "2 Heads", "Classifier 1 (6 Subtypes) + Classifier 2 (3 Zones)", TEAL, "Head 1 backs up Head 2 with safety fuse P(mel) >= 0.20")
    add_kpi_card(s2, 0.45, 3.05, 5.75, 1.55, "Glasgow >= 3 -> RED", "NICE NG12 Symptom Priority (CB-2)", CRIMSON, "Urgent referral triggers even if photo is blurry")
    add_kpi_card(s2, 0.45, 4.85, 5.75, 1.55, "7/7 'No' -> GREEN", "Incomplete Questionnaire Guard (CB-3)", BLUE, "Green zone locked unless all 7 checklist items are 'No'")

    add_styled_table(
        s2, 6.55, 1.25, 6.3, 2.35,
        ["Triage Zone", "Subtypes", "Action"],
        [
            ["🔴 RED (Malignant)", "mel, bcc, scc", "Urgent dermatologist visit"],
            ["🟡 YELLOW (Precancer)", "ack / uncertain", "Routine consultation"],
            ["🟢 GREEN (Benign)", "nev, sek", "Self-monitoring (G=0)"],
        ],
        col_widths=[2.1, 1.8, 2.4],
        font_size=11.5,
    )

    add_styled_table(
        s2, 6.55, 3.95, 6.3, 2.45,
        ["Threshold (frozen on Dev OOF)", "Value"],
        [
            ["P(malignant) -> RED", ">= 0.35"],
            ["P(melanoma) -> RED (safety fuse)", ">= 0.20"],
            ["P(precancer) -> YELLOW", ">= 0.25"],
            ["P(benign) & Entropy -> GREEN", ">= 0.75 / <= 0.75"],
        ],
        col_widths=[4.3, 2.0],
        font_size=11,
    )
    set_notes(s2, "Slide 2 (1.5 min): Why binary classification is insufficient. Our model uses two heads (6 subtypes + 3 triage zones) plus an independent Glasgow checklist. All thresholds were selected on Dev Pool OOF and frozen prior to blind testing.")

    # ------------------------------------------------------------------
    # SLIDE 3 (NEW): Static Full Dataflow Blueprint (Photo -> 2 Heads + k-NN + Glasgow)
    # ------------------------------------------------------------------
    s3_flow = prs.slides.add_slide(blank)
    add_header(
        s3_flow,
        "End-to-End Image Journey: Photo to Dual Classifiers, k-NN & Triage",
        "Two parallel branches inside model.onnx: Branch A (Soft Voting 1/3 + Temp Scaling) and Branch B (1920D -> k-NN)",
        3,
    )
    add_picture_fit(
        s3_flow,
        PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_full.png",
        0.25, 1.05, 12.83, 6.25,
    )
    set_notes(
        s3_flow,
        "Slide 3 (1.5 min): Complete dataflow architecture. The 224x224 photo passes in parallel through 3 distinct backbones: ConvNeXt-Tiny (768D), Swin-Tiny (768D), and DINOv2-Small (384D). Two independent branches follow: Branch A runs 2 linear heads (6 subtypes & 3 zones) per backbone, Softmax, equal 1/3 Soft Voting, and Temperature Scaling; Branch B concatenates pre-head embeddings into 1920D (768+768+384), applies L2 normalization, and retrieves advisory Top-3 k-NN neighbors (which never alter the triage zone). Branch A probabilities combine with Glasgow checklist rules in the triage engine.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4 (NEW): Animated 7-Step Walkthrough GIF
    # ------------------------------------------------------------------
    s4_anim = prs.slides.add_slide(blank)
    add_header(
        s4_anim,
        "Step-by-Step Animated Dataflow (Steps 1 -> 7)",
        "Automatic stage-by-stage highlight during slideshow: from ImageValidator to Doctor PDF Memo",
        4,
    )
    # Embed animated GIF directly (preserves animation in PowerPoint!)
    gif_path = PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_animated.gif"
    s4_anim.shapes.add_picture(str(gif_path), Inches(0.28), Inches(1.08), width=Inches(12.77))
    set_notes(
        s4_anim,
        "Slide 4 (1 min): In PowerPoint presentation mode this plays a 7-step walkthrough animation automatically: 1) Input & ImageValidator, 2) 3 backbones (768/768/384D), 3) 2 linear heads & Softmax, 4) Equal 1/3 Soft Voting & Temperature Scaling, 5) 1920D concat & Top-3 k-NN, 6) Thresholds + Glasgow checklist, 7) Final triage zone & Zero-Anchoring PDF with immediate RAM purge.",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: Datasets, Cleaning & Zero-Leakage Splits (Visual Funnel)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Dataset Cleaning & 0% Patient Leakage (Phase 1)", "Public clinical (non-dermoscopic) cohorts only, zero manual relabeling", 5)

    add_picture_fit(s3, PROJECT_ROOT / "artifacts/visualizations/slide5_data_cleaning_funnel.png", 0.35, 1.12, 12.6, 4.35)

    add_kpi_card(s3, 0.45, 5.62, 3.9, 1.32, "0% Leakage", "StratifiedGroupKFold", TEAL, "Strictly by patient_id + SHA-256 + DINOv2")
    add_kpi_card(s3, 4.7, 5.62, 3.9, 1.32, "-1,815 Photos", "Removed During EDA", CRIMSON, "Fitzpatrick17k (SFS watermark shortcut) + unmapped")
    add_kpi_card(s3, 8.95, 5.62, 3.9, 1.32, "0.29%", "Dermoscope Vignette", BLUE, "Dermoscopic artifacts kept out of clinical pool")
    set_notes(s3, "Slide 5 (1.5 min): Strict data provenance across 5 peer-reviewed public cohorts. ISIC MILK lacks patient_id and is strictly isolated from Internal Test and the k-NN index; Fitzpatrick17k was excluded due to the SFS watermark shortcut.")

    # ------------------------------------------------------------------
    # SLIDE 6: Model Progression (Visual Chart + 3 KPI Cards)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Model Evolution: Baseline to 3-Backbone Ensemble (Phase 2)", "5-Fold CV on full Dev Pool (n = 6,924) under identical splits", 6)

    add_picture_fit(s4, PROJECT_ROOT / "artifacts/visualizations/slide6_model_progression.png", 0.35, 1.12, 12.6, 4.35)

    add_kpi_card(s4, 0.45, 5.62, 3.9, 1.32, "+9.93 pp", "Over Baseline (p < 0.001)", TEAL, "Ensemble beats best single backbone by +2.34 pp")
    add_kpi_card(s4, 4.7, 5.62, 3.9, 1.32, "1/3 • 1/3 • 1/3", "Equal Soft Voting", BLUE, "Backbones within ~1% — zero weight overfitting")
    add_kpi_card(s4, 8.95, 5.62, 3.9, 1.32, "Linear > MLP", "5-Fold Head Ablation", NAVY, "MLP over 1920D overfits (-3.18 pp, p < 0.001)")
    set_notes(s4, "Slide 6 (1.5 min): Progression from EfficientNet-B0 baseline (0.5905) via Weighted CE and 15-trial Optuna TPE to the 3-backbone ensemble (0.6898 full pool / 0.7353 clean patient_id pool, +9.93 pp). All 3 backbones are trained independently, combined with equal 1/3 Soft Voting, and their 768+768+384 = 1920D embeddings power advisory k-NN.")

    # ------------------------------------------------------------------
    # SLIDE 7: Calibration, Mondrian 95% Conformal & CRC (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Calibration, Mondrian 95% Conformal & CRC", "Mathematical control of false-reassurance risk (Dev Pool OOF)", 7)

    add_picture_fit(s5, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_1_conformal_mondrian_and_crc.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s5, 9.5, 1.25, 3.4, 1.65, "ECE ~ 0.01", "Temperature Scaling", TEAL, "5-7x reduction in calibration error")
    add_kpi_card(s5, 9.5, 3.15, 3.4, 1.65, ">= 94.5%", "Mondrian 95% Coverage", BLUE, "Equalized across mel (95.3%) and all ITA bands")
    add_kpi_card(s5, 9.5, 5.05, 3.4, 1.65, "<= 0.84%", "Conformal Risk Control", CRIMSON, "Malignant Green FRR < 1% (mel: 2.25%)")
    set_notes(s5, "Slide 7 (1.5 min): Raw Softmax probabilities are overconfident. Out-of-fold Temperature Scaling lowers ECE to ~0.01, and Mondrian class-conditional conformal prediction equalizes 95% coverage across melanoma and all ITA skin-tone bands while keeping FRR below 1%.")

    # ------------------------------------------------------------------
    # SLIDE 8: Decision-Curve Analysis (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Clinical Utility (DCA) & Glasgow Anamnesis", "Positive Net Benefit (> Refer All) across 1%-50% prevalence", 8)

    add_picture_fit(s6, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_2_decision_curve_analysis.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s6, 9.5, 1.25, 3.4, 1.65, "-66.9 / 100", "Primary Care (pi=3%)", TEAL, "Unnecessary referrals avoided per 100 patients")
    add_kpi_card(s6, 9.5, 3.15, 3.4, 1.65, "+0.1764", "Net Benefit (pi=25%)", BLUE, "vs +0.0625 for 'Refer All'")
    add_kpi_card(s6, 9.5, 5.05, 3.4, 1.65, "81% -> 96%", "Glasgow Checklist Gain", AMBER, "Melanoma Recall increase (G=0 -> G=5)")
    set_notes(s6, "Slide 8 (1 min): Decision-Curve Analysis proves clinical utility: DermaTriage consistently beats both 'Refer All' and 'Refer None' across the entire realistic 1%-50% prevalence range.")

    # ------------------------------------------------------------------
    # SLIDE 9: Patch-Localizer on Distant Shots (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Patch-Localizer (Auto-Crop) on Distant Shots", "Recovering accuracy at 3x-4x camera distance (08c & 08e)", 9)

    add_picture_fit(s7, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_4_autocrop_honest_baselines.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s7, 9.5, 1.25, 3.4, 1.65, "0.824 F1", "4.0x Distant View", TEAL, "vs 0.314 Full-Frame and 0.504 Center-Crop")
    add_kpi_card(s7, 9.5, 3.15, 3.4, 1.65, "97.5%", "Mel Red Recall (4.0x)", CRIMSON, "DINOv2 + Coreset (<9 KB) + CIE L*a*b*")
    add_kpi_card(s7, 9.5, 5.05, 3.4, 1.65, "813 ms", "Faster than 3x3 Tiling", BLUE, "3x3 Tiling: 1,205 ms and F1 = 0.508")
    set_notes(s7, "Slide 9 (1.3 min): Our original distant-shot localization module compared honestly against simple baselines. At 2x zoom Center-Crop wins, while on realistic 3x-4x distant frames our patch localizer decisively beats every alternative.")

    # ------------------------------------------------------------------
    # SLIDE 10: Full Dev Pool Ablation (08g) (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Auto-Crop Pretraining Ablation (08g): Raw vs v1->v2 vs Mixed", "Full 5-Fold CV experiment across all 6,924 Dev Pool photos", 10)

    add_picture_fit(s8, PROJECT_ROOT / "artifacts/experiments/s35g_v2_autocrop_vs_mixed_summary/fig1_v1_vs_v2_vs_raw.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s8, 9.5, 1.25, 3.4, 1.65, "+7.08 pp", "v1 -> v2 Bug Fix", AMBER, "71% macro shots kept Raw via CIE L*a*b* DeltaE")
    add_kpi_card(s8, 9.5, 3.15, 3.4, 1.65, "p = 0.958", "Mixed v2 (2-View TTA)", BLUE, "Statistically tied with Raw (0.6894 vs 0.6898), 2x cost")
    add_kpi_card(s8, 9.5, 5.05, 3.4, 1.65, "Raw v1.0", "Final Selection", TEAL, "109.7 ms CPU + Auto-Crop on distant shots only")
    set_notes(s8, "Slide 10 (1.5 min): Direct empirical test of training exclusively on auto-cropped inputs. We uncovered and fixed a v1 over-cropping bug (+7.08 pp recovery in v2), then proved on full 5-fold CV that the Raw ensemble remains optimal for v1.0 while Mixed v2 2-View TTA is a strong v1.1 candidate.")

    # ------------------------------------------------------------------
    # SLIDE 11: Personal Skin Map & Capture Advisor (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Multi-Lesion Screening (Skin Map) & Capture Advisor", "Detecting up to 4 lesions per frame and the 'Ugly Duckling' sign (08f)", 11)

    add_picture_fit(s9, PROJECT_ROOT / "artifacts/experiments/personal_skin_map_08f/figures/fig08f_2_multi_roi_recall_and_artifact_stress.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s9, 9.5, 1.25, 3.4, 1.65, "87.1%", "Top-1 Malignant Hit", TEAL, "On 62 real patients with >=3 lesions")
    add_kpi_card(s9, 9.5, 3.15, 3.4, 1.65, "69.4%", "Multi-ROI Recall@3", BLUE, "2.15x higher than single-ROI (32.2%)")
    add_kpi_card(s9, 9.5, 5.05, 3.4, 1.65, "0.0%", "Pen Mark False Capture", NAVY, "Skin crease: 3.3% • Capture Advisor: 95-100%")
    set_notes(s9, "Slide 11 (1 min): Practical UX enhancements for the Telegram bot: multi-ROI detection up to 4 lesions with ink/crease filtering plus an automated Capture Advisor.")

    # ------------------------------------------------------------------
    # SLIDE 12: Phase 4 Blind Internal Test (367) — Clean Visual + KPI Strip
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Blind Internal Test (n = 367, 231 Unseen Patients)", "Single-shot evaluation of frozen model.onnx on raw originals (0% leakage)", 12)

    add_picture_fit(s10, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig1_generalization_dev_vs_internal.png", 0.35, 1.12, 8.95, 4.35)

    add_kpi_card(s10, 9.5, 1.2, 3.4, 1.35, "0.6947", "Subtype Macro-F1", NAVY, "Balanced Acc = 0.7053")
    add_kpi_card(s10, 9.5, 2.7, 3.4, 1.35, "74.7%", "Benign Non-Red Spec", BLUE, "71 / 95 benign cases")
    add_kpi_card(s10, 9.5, 4.2, 3.4, 1.35, "0.032", "Triage ECE (untuned)", TEAL, "Brier = 0.0962")

    add_kpi_card(s10, 0.45, 5.68, 2.9, 1.28, "0.9331", "Triage ROC-AUC", TEAL, "95% CI [0.898, 0.964]")
    add_kpi_card(s10, 3.55, 5.68, 2.9, 1.28, "0.8698", "Triage Macro-F1", BLUE, "Above Dev OOF (0.839)")
    add_kpi_card(s10, 6.65, 5.68, 2.9, 1.28, "92.5%", "Malignant Red Rec", CRIMSON, "161 / 174 (Mel: 12 / 15)")
    add_kpi_card(s10, 9.75, 5.68, 3.15, 1.28, "1.15%", "Malignant FRR (G=0)", TEAL, "2/174 (0.00% no checklist)")
    set_notes(s10, "Slide 12 (1.5 min): Single-shot blind test on 367 raw originals from 231 unseen patients. Zero overfitting: Triage ROC-AUC 0.9331, Triage F1 0.8698, malignant false reassurance only 1.15% (2/174 at G=0, 0/174 without checklist).")

    # ------------------------------------------------------------------
    # SLIDE 13: Internal Test — Confusion Matrices & 3-Zone Routing (Pure Visual!)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Internal Test (367): Confusion Matrices & 3-Zone Triage", "Mel OvR AUC = 0.961 • Nev = 0.986 • Primary confusion stays inside Red (SCC <-> BCC)", 13)

    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig2_confusion_matrices.png", 0.35, 1.15, 6.45, 5.75)
    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig4_triage_zones_stacked.png", 6.9, 1.15, 6.1, 5.75)

    set_notes(s11, "Slide 13 (1.3 min): Left: 6-subtype and 3-zone confusion matrices. Most confusions occur between SCC and BCC — both map to Red, preserving clinical triage safety. Right: 100% stacked Red/Yellow/Green bars at G=0 (92.5% malignant in Red, 74.7% benign non-Red).")

    # ------------------------------------------------------------------
    # SLIDE 14: Internal Test — Visual Error Analysis (Enlarged Gallery + 3 Compact Cards)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Internal Test (367): Visual Error Analysis", "Row 1: 3 non-Red melanomas • Row 2: Top-5 false alarms • Row 3: Confident TP", 14)

    add_picture_fit(s12, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig9_visual_error_gallery.png", 0.35, 1.1, 9.65, 5.95)

    add_kpi_card(s12, 10.15, 1.25, 2.8, 1.65, "Row 1", "3 Hard Melanomas", CRIMSON, "Mimic benign nevi -> caught by Glasgow")
    add_kpi_card(s12, 10.15, 3.15, 2.8, 1.65, "Row 2", "False Alarms (FP)", AMBER, "Atypical lesions -> safe referral")
    add_kpi_card(s12, 10.15, 5.05, 2.8, 1.65, "Row 3", "Confident TP", TEAL, "P(mal) > 0.85 + accurate k-NN analog")
    set_notes(s12, "Slide 14 (1.3 min): Real error cases. The 3 non-Red melanomas visually mimic benign nevi or keratoses without dermoscopy — demonstrating why the Glasgow symptom checklist is clinically essential.")

    # ------------------------------------------------------------------
    # SLIDE 15: External Stress-Test Stanford DDI (656) — Pure Visual + 3 KPI Strip
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "External Stress-Test: Stanford DDI (n = 656) & FST I-VI", "Honest Domain Shift audit (reproducing Science Advances 2022)", 15)

    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig1_domain_shift_progression.png", 0.35, 1.12, 6.25, 4.3)
    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig2_fitzpatrick_disparity.png", 6.7, 1.12, 6.3, 4.3)

    add_kpi_card(s13, 0.45, 5.62, 3.9, 1.32, "0.653 AUC", "Mapped 6-Class (n=341)", BLUE, "All 656 = 0.567 (48% rare OOD diseases)")
    add_kpi_card(s13, 4.7, 5.62, 3.9, 1.32, "0.437 AUC", "Dark Skin FST V-VI", CRIMSON, "vs 0.627 on FST III-IV")
    add_kpi_card(s13, 8.95, 5.62, 3.9, 1.32, "Untuned", "Zero Threshold Retuning", NAVY, "Honest applicability boundaries of v1.0")
    set_notes(s13, "Slide 15 (1.5 min): Honest disclosure of Stanford DDI domain shift! The drop from 0.933 to 0.653/0.567 and the FST V-VI disparity directly reproduce Daneshjou et al. (Science Advances 2022) and establish clear scope boundaries for v1.0.")

    # ------------------------------------------------------------------
    # SLIDE 16: Stanford DDI — Open-World OOD & Safety Containment (Enlarged + 3 Cards)
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Stanford DDI (656): Open-World OOD & FRR Containment", "3-zone safety architecture kept cancers out of Green even under Domain Shift", 16)

    add_picture_fit(s14, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig3_4_roc_and_triage_zones_ddi.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s14, 9.5, 1.25, 3.4, 1.65, "100%", "Melanoma Containment", TEAL, "21 / 21 (14 Red + 7 Yellow, 0 Green)")
    add_kpi_card(s14, 9.5, 3.15, 3.4, 1.65, "0.58%", "Malignant Green FRR", TEAL, "170/171 cancers (47/48 OOD cancers!)")
    add_kpi_card(s14, 9.5, 5.05, 3.4, 1.65, "46.4%", "Benign Non-Red Spec", AMBER, "Honest over-triage cost under shift")
    set_notes(s14, "Slide 16 (1.3 min): Why the 3-zone uncertainty-gated safety engine matters: even on 48 rare unseen cancer types from an external clinic, 99.4% of malignancies and 100% of melanomas stayed out of the Green zone.")

    # ------------------------------------------------------------------
    # SLIDE 15: 4-Way Zero-Shot VLM / LLM Benchmark (n = 1,023)
    # ------------------------------------------------------------------
    s15_vlm = prs.slides.add_slide(blank)
    add_header(s15_vlm, "4-Way Zero-Shot VLM / LLM Benchmark (n = 1,023 Photos, Notebook 10)", "DermaTriage ONNX (CPU) vs OpenAI GPT-5 vs Google MedGemma 2 E4B vs GPT-4.1-mini", 17)

    add_picture_fit(s15_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig1_4way_onnx_vs_gpt5_vs_medgemma_vs_gpt41mini.png", 0.35, 1.1, 12.6, 4.15)

    add_styled_table(
        s15_vlm, 0.4, 5.32, 12.5, 1.75,
        ["Model (describe-first prompt)", "Int. Sub F1", "Int. AUC", "Int. FRR", "DDI FST V-VI AUC", "DDI Mel FRR", "Latency / Cost (1k)"],
        [
            ["DermaTriage ONNX (CPU, offline)", "0.6947", "0.9331", "1.15%", "0.4368 (FRR 2.1%)", "0.0% (0/21)", "109.7 ms / $0"],
            ["OpenAI GPT-5 (low, Cloud API)", "0.4948", "0.8588", "3.45%", "0.5100 (FRR 60.4%)", "66.7% (14/21)", "6,755 ms (62x) / $4.55"],
            ["MedGemma 2 E4B (Local GPU)", "0.3433", "0.7520", "9.77%", "0.6125 (OOD 0.621)", "76.2% (16/21)", "2,096 ms (19x) / $0"],
            ["OpenAI GPT-4.1-mini (Cloud API)", "0.3056", "0.6916", "1.72%", "0.5776 (FRR 31.3%)", "42.9% (9/21)", "2,477 ms (23x) / $0.34"],
        ],
        col_widths=[3.15, 1.15, 1.05, 1.0, 2.05, 1.55, 2.55],
        highlight_row=0,
        font_size=9.5,
    )
    set_notes(s15_vlm, "Slide 17 (1.5 min): Direct answer to 'why train a compact ensemble when GPT-5 and MedGemma 2 exist?'. On Internal Test our 110 ms CPU ensemble beat even OpenAI GPT-5 (+20 pp Sub F1, +7.4 pp AUC, 3x lower FRR, 62x faster, $0 cost, zero cloud upload). On external DDI all 3 VLMs failed safety: GPT-5 dropped to 0.51 AUC on FST V-VI and sent 14/21 melanomas (66.7%) to Green!")

    # ------------------------------------------------------------------
    # SLIDE 16: GPT-5 ROC Curves & Real Missed Melanomas on Stanford DDI
    # ------------------------------------------------------------------
    s16_vlm = prs.slides.add_slide(blank)
    add_header(s16_vlm, "Why GPT-5 Cannot Replace DermaTriage: ROC & Missed Melanomas", "Visual audit: where GPT-5 fails and calibrated ONNX triage protects the patient", 18)

    add_picture_fit(s16_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig2_4way_roc_and_gpt5_cm.png", 0.35, 1.1, 12.6, 3.05)
    add_picture_fit(s16_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig3_gpt5_missed_ddi_melanomas.png", 0.35, 4.2, 12.6, 2.85)
    set_notes(s16_vlm, "Slide 18 (1 min): Top: overlaid 4-model ROC curves on Internal Test and DDI plus GPT-5 confusion matrix. Bottom: real Stanford DDI melanomas (including FST 56 dark skin) confidently sent to Green by GPT-5 (P_mal = 0.05-0.12) yet intercepted by DermaTriage ONNX. Meanwhile, free local MedGemma 2 E4B beat GPT-5 on OOD (0.621 vs 0.429) and FST V-VI (0.613 vs 0.510).")

    # ------------------------------------------------------------------
    # SLIDE 19: Engineering Architecture, Quality Gate & CPU Latency (Visual Cards)
    # ------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "Engineering Architecture, Quality Gate & CPU Latency", "Telegram (RU/EN/KO) -> FastAPI -> ONNX Runtime -> PostgreSQL + PDF", 19)

    add_picture_fit(s15, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig8_degradation_and_latency.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s15, 9.5, 1.25, 3.4, 1.65, "100% / 94%", "Bad Photo Rejection", CRIMSON, "100% Blur • 94% dark • 88% low contrast")
    add_kpi_card(s15, 9.5, 3.15, 3.4, 1.65, "109.7 ms", "CPU ONNX Runtime", TEAL, "p95 = 125.6 ms • SHA-256 verified")
    add_kpi_card(s15, 9.5, 5.05, 3.4, 1.65, "RAM + 106", "Privacy & Tests", BLUE, "No photo storage • 106 passed pytest")
    set_notes(s15, "Slide 19 (1.3 min): Full Dockerized stack, trilingual Telegram bot (RU/EN/KO), Zero-Anchoring PDF memo, image quality gate stress test, and 109.7 ms CPU latency.")

    # ------------------------------------------------------------------
    # SLIDE 20: Summary & v2.0 Roadmap (Clean 4+4 Visual Card Grid — Zero Walls of Text!)
    # ------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "DermaTriage v1.0 Summary & v2.0 Roadmap", "Proven results, honest limitations, and next steps", 20)

    # Top row: 4 Achievement Cards
    add_kpi_card(s16, 0.45, 1.35, 2.95, 2.25, "0.9331", "Internal Test AUC", TEAL, "Zero overfitting • FRR 1.15%\n109.7 ms CPU • 0% leakage")
    add_kpi_card(s16, 3.62, 1.35, 2.95, 2.25, "21 / 21", "DDI Melanomas Non-Green", TEAL, "99.4% of all cancers (170/171)\ncontained under Domain Shift")
    add_kpi_card(s16, 6.79, 1.35, 2.95, 2.25, "62x", "Faster than GPT-5", BLUE, "+20 pp Sub F1 in-domain\n$0 cost & 100% private")
    add_kpi_card(s16, 9.96, 1.35, 2.95, 2.25, "106 / 106", "Green Automated Tests", NAVY, "25 notebooks (01-10)\nFastAPI + Bot + Docker")

    # Divider label
    lbl = s16.shapes.add_textbox(Inches(0.45), Inches(3.85), Inches(12.4), Inches(0.45))
    lp = lbl.text_frame.paragraphs[0]
    lp.text = "v1.0 Limitations  ->  v2.0 Development Roadmap"
    lp.font.name = FONT_MAIN
    lp.font.size = Pt(15)
    lp.font.bold = True
    lp.font.color.rgb = NAVY

    # Bottom row: 4 Roadmap Cards
    add_kpi_card(s16, 0.45, 4.4, 2.95, 2.35, "FST V-VI", "Dark Skin Phototypes", CRIMSON, "Add permissive FST V-VI\ntraining cohorts")
    add_kpi_card(s16, 3.62, 4.4, 2.95, 2.35, "OOD + CRC", "Open-World Safety", AMBER, "Embed 1920D OOD +\nMondrian into ONNX")
    add_kpi_card(s16, 6.79, 4.4, 2.95, 2.35, "CC-BY", "Commercial Pool", BLUE, "Retrain without CC BY-NC\n+ prospective clinic study")
    add_kpi_card(s16, 9.96, 4.4, 2.95, 2.35, "Hybrid VLM", "Local MedGemma 2", TEAL, "Private OOD companion +\nvoice Glasgow intake")
    set_notes(s16, "Slide 20 (1.5 min): Honest summary of blind test evidence, the 4-way benchmark vs GPT-5 and MedGemma 2, four explicitly documented v1.0 limitations, and the v2.0 roadmap. Thank you — happy to answer questions!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 20-slide presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
