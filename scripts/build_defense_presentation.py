"""Generate clean 16-slide 16:9 PowerPoint presentation for DermaTriage v1.0 Defense.

Follows docs/MENTOR_REQUIREMENTS_AND_PRESENTATION_PLAN.md:
- 16 widescreen slides (20-25 min defense)
- Zero code screenshots, 100% Russian, clean typography, generous whitespace
- Real high-res charts embedded directly from artifacts/ with aspect-ratio preservation
- Full Russian speaker notes embedded in every slide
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
    fp.text = "DermaTriage v1.0  |  Исследовательский прототип клинического триажа (не является медицинским изделием)"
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
    p2.text = "Гибридная система анализа кожных образований по фото со смартфона\nи риск-контролируемого 3-зонного клинического триажа"
    p2.space_before = Pt(12)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(21)
    p2.font.color.rgb = RGBColor(200, 224, 236)

    p3 = tb.text_frame.add_paragraph()
    p3.text = "Multi-Task ансамбль (ConvNeXt + Swin + DINOv2) • Патч-Локализатор • Mondrian Conformal • Чеклист Глазго (NICE NG12) • ONNX CPU"
    p3.space_before = Pt(16)
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(145, 220, 195)

    add_kpi_card(s1, 0.7, 4.95, 2.8, 1.45, "0.9331", "Triage ROC-AUC", TEAL, "Слепой Internal Test (n=367)")
    add_kpi_card(s1, 3.75, 4.95, 2.8, 1.45, "1.15%", "Malignant FRR (G=0)", BLUE, "0.00% без опросника (0/174)")
    add_kpi_card(s1, 6.8, 4.95, 2.8, 1.45, "109.7 мс", "ONNX Runtime CPU", TEAL, "p95 = 125.6 мс (без GPU)")
    add_kpi_card(s1, 9.85, 4.95, 2.8, 1.45, "0%", "Data Leakage", NAVY, "6 924 Dev + 367 Int + 656 DDI")

    disc = s1.shapes.add_textbox(Inches(0.7), Inches(6.65), Inches(11.9), Inches(0.5))
    dp = disc.text_frame.paragraphs[0]
    dp.text = "Экспериментальный исследовательский прототип поддержки маршрутизации. Не является медицинским изделием и не ставит диагноз."
    dp.alignment = PP_ALIGN.CENTER
    dp.font.name = FONT_MAIN
    dp.font.size = Pt(10.5)
    dp.font.color.rgb = MUTED_TXT

    set_notes(s1, "Слайд 1 (1 мин): Представляем DermaTriage v1.0 — систему ранней маршрутизации кожных новообразований по обычным фото со смартфона. Сразу фиксируем дисклеймер: система не ставит диагноз, а распределяет случаи по 3 зонам риска. Внизу — итоговые слепые показатели на 231 новом пациенте: Triage ROC-AUC 0.9331, ложное успокоение 1.15% и инференс 109.7 мс на обычном CPU.")

    # ------------------------------------------------------------------
    # SLIDE 2: Problem, Asymmetric Cost & 2-Head + 3-Zone Architecture (Visual Cards)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Проблема и 3-зонный триаж + опросник Глазго", "Асимметричная цена ошибки: пропуск рака критичнее ложной тревоги", 2)

    add_kpi_card(s2, 0.45, 1.25, 5.75, 1.55, "2 головы", "Классификатор 1 (6 подтипов) + Классификатор 2 (3 зоны)", TEAL, "Кл. 1 страхует Кл. 2 порогом P(mel) ≥ 0.20")
    add_kpi_card(s2, 0.45, 3.05, 5.75, 1.55, "Глазго ≥ 3 → RED", "Приоритет симптомов NICE NG12 (CB-2)", CRIMSON, "Срочное направление даже при размытом фото")
    add_kpi_card(s2, 0.45, 4.85, 5.75, 1.55, "7/7 «Нет» → GREEN", "Защита от неполной анкеты (CB-3)", BLUE, "Зелёная зона закрыта без всех 7 ответов")

    add_styled_table(
        s2, 6.55, 1.25, 6.3, 2.35,
        ["Зона триажа", "Подтипы", "Действие"],
        [
            ["🔴 RED (Malignant)", "mel, bcc, scc", "Срочно к врачу"],
            ["🟡 YELLOW (Precancer)", "ack / неясность", "Плановый осмотр"],
            ["🟢 GREEN (Benign)", "nev, sek", "Наблюдение (G=0)"],
        ],
        col_widths=[2.1, 1.8, 2.4],
        font_size=11.5,
    )

    add_styled_table(
        s2, 6.55, 3.95, 6.3, 2.45,
        ["Порог (заморожен на Dev OOF)", "Значение"],
        [
            ["P(malignant) → RED", "≥ 0.35"],
            ["P(melanoma) → RED (страховка)", "≥ 0.20"],
            ["P(precancer) → YELLOW", "≥ 0.25"],
            ["P(benign) & Entropy → GREEN", "≥ 0.75 / ≤ 0.75"],
        ],
        col_widths=[4.3, 2.0],
        font_size=11,
    )
    set_notes(s2, "Слайд 2 (1.5 мин): Объясняем, почему нельзя ограничиваться бинарной классификацией. Наша сеть имеет две головы (6 подтипов и 3 зоны триажа) плюс независимый чеклист Глазго. Все пороги математически выбраны на Dev Pool OOF и заморожены до финальных тестов.")

    # ------------------------------------------------------------------
    # SLIDE 3 (NEW): Static Full Dataflow Blueprint (Photo -> 2 Heads + k-NN + Glasgow)
    # ------------------------------------------------------------------
    s3_flow = prs.slides.add_slide(blank)
    add_header(
        s3_flow,
        "Сквозной путь снимка: от фото до 2 классификаторов, k-NN и триажа",
        "Две параллельные ветки внутри model.onnx: Ветка А (Soft Voting 1/3 + Temp Scaling) и Ветка Б (1920D → k-NN)",
        3,
    )
    add_picture_fit(
        s3_flow,
        PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_full.png",
        0.25, 1.05, 12.83, 6.25,
    )
    set_notes(
        s3_flow,
        "Слайд 3 (1.5 мин): Подробная архитектура движения изображения. Фото (224×224) параллельно идёт в 3 разных бэкбона: ConvNeXt-Tiny (768D), Swin-Tiny (768D) и DINOv2-Small (384D). Дальше идут две независимые ветки: Ветка А — у каждого бэкбона по 2 линейные головы (6 подтипов и 3 зоны), затем Softmax, поэлементное усреднение 1/3 (Soft Voting) и Temperature Scaling; Ветка Б — ещё ДО голов эмбеддинги всех 3 моделей склеиваются в общий вектор 1920D (768+768+384), L2-нормализуются и идут в справочный Top-3 k-NN (не влияющий на зону!). Вероятности Ветки А соединяются с опросником Глазго в движке триажа.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4 (NEW): Animated 7-Step Walkthrough GIF
    # ------------------------------------------------------------------
    s4_anim = prs.slides.add_slide(blank)
    add_header(
        s4_anim,
        "Пошаговая анимация движения данных (Шаги 1 → 7)",
        "Автоматическая подсветка каждого этапа при показе слайдов: от ImageValidator до PDF-памятки",
        4,
    )
    # Embed animated GIF directly (preserves animation in PowerPoint!)
    gif_path = PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_animated.gif"
    s4_anim.shapes.add_picture(str(gif_path), Inches(0.28), Inches(1.08), width=Inches(12.77))
    set_notes(
        s4_anim,
        "Слайд 4 (1 мин): В режиме показа слайдов PowerPoint здесь автоматически проигрывается пошаговая анимация (Шаги 1→7). Можно спокойно прокомментировать каждый подсвеченный блок по очереди: 1) Вход и ImageValidator, 2) 3 бэкбона и размерности 768/768/384, 3) 2 линейные головы и Softmax, 4) Soft Voting 1/3 и Temperature Scaling, 5) Склейка 1920D и Top-3 k-NN, 6) Пороги + опросник Глазго, 7) Итоговая зона и PDF без сохранения фото.",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: Datasets, Cleaning & Zero-Leakage Splits (Visual Funnel)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Очистка датасетов и 0% утечки пациентов (Phase 1)", "Только открытые клинические (недерматоскопические) наборы без ручной переразметки", 5)

    add_picture_fit(s3, PROJECT_ROOT / "artifacts/visualizations/slide5_data_cleaning_funnel.png", 0.35, 1.12, 12.6, 4.35)

    add_kpi_card(s3, 0.45, 5.62, 3.9, 1.32, "0% утечки", "StratifiedGroupKFold", TEAL, "Строго по patient_id + SHA-256 + DINOv2")
    add_kpi_card(s3, 4.7, 5.62, 3.9, 1.32, "−1 815 фото", "Отброшено на EDA", CRIMSON, "Fitzpatrick17k (шорткат SFS) + unmapped")
    add_kpi_card(s3, 8.95, 5.62, 3.9, 1.32, "0.29%", "Виньетка макро-линзы", BLUE, "Дерматоскопия не просочилась в пул")
    set_notes(s3, "Слайд 5 (1.5 мин): Показываем строгое происхождение данных. Все 5 источников имеют научные публикации. Отдельно подчёркиваем, что ISIC MILK не имеет patient_id и поэтому строго изолирован от Internal Test и k-NN, а Fitzpatrick17k удалён из-за шортката водяного знака SFS.")

    # ------------------------------------------------------------------
    # SLIDE 6: Model Progression (Visual Chart + 3 KPI Cards)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Эволюция моделей: от Baseline к ансамблю (Phase 2)", "5-Fold CV на полном Dev Pool (n = 6 924) в равных условиях", 6)

    add_picture_fit(s4, PROJECT_ROOT / "artifacts/visualizations/slide6_model_progression.png", 0.35, 1.12, 12.6, 4.35)

    add_kpi_card(s4, 0.45, 5.62, 3.9, 1.32, "+9.93 п.п.", "К Baseline (p < 0.001)", TEAL, "Ансамбль бьёт лучший одиночный бэкбон на +2.34 п.п.")
    add_kpi_card(s4, 4.7, 5.62, 3.9, 1.32, "1/3 • 1/3 • 1/3", "Равный Soft Voting", BLUE, "Бэкбоны в пределах ~1% — без переобучения весов")
    add_kpi_card(s4, 8.95, 5.62, 3.9, 1.32, "Linear > MLP", "5-Fold абляция голов", NAVY, "MLP на 1920D переобучился (−3.18 п.п., p < 0.001)")
    set_notes(s4, "Слайд 6 (1.5 мин): График прогрессии вместо таблицы: от 0.5905 на бейзлайне через Weighted CE и 15-триальную Optuna TPE к ансамблю 0.6898 (+9.93 п.п. на всём пуле и 0.7353 на чистом patient_id пуле). Все 3 модели обучались независимо, объединены равным Soft Voting (1/3 после Softmax), а их эмбеддинги (768+768+384 = 1920D) склеиваются для справочного k-NN.")

    # ------------------------------------------------------------------
    # SLIDE 7: Calibration, Mondrian 95% Conformal & CRC (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Калибровка, Mondrian 95% и Conformal Risk Control", "Математический контроль риска ложного успокоения (Dev Pool OOF)", 7)

    add_picture_fit(s5, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_1_conformal_mondrian_and_crc.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s5, 9.5, 1.25, 3.4, 1.65, "ECE ~ 0.01", "Temperature Scaling", TEAL, "Снижение ошибки калибровки в 5–7×")
    add_kpi_card(s5, 9.5, 3.15, 3.4, 1.65, "≥ 94.5%", "Mondrian 95% покрытие", BLUE, "Выровнено для mel (95.3%) и всех ITA°")
    add_kpi_card(s5, 9.5, 5.05, 3.4, 1.65, "≤ 0.84%", "Conformal Risk Control", CRIMSON, "Malignant Green FRR < 1% (mel: 2.25%)")
    set_notes(s5, "Слайд 7 (1.5 мин): Обычный Softmax даёт переуверенные вероятности. Вложенный Temperature Scaling снижает ECE до ~0.01, а переход с маргинальной на класс-условную конформность Mondrian выравнивает 95%-покрытие на меланоме и всех оттенках кожи ITA°, снижая FRR ниже 1%.")

    # ------------------------------------------------------------------
    # SLIDE 8: Decision-Curve Analysis (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Клиническая польза (DCA) и анамнез Глазго", "Положительная чистая выгода (Net Benefit > Refer All) при превалентности 1%–50%", 8)

    add_picture_fit(s6, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_2_decision_curve_analysis.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s6, 9.5, 1.25, 3.4, 1.65, "−66.9 / 100", "Первичное звено (π=3%)", TEAL, "Предотвращённых лишних направлений")
    add_kpi_card(s6, 9.5, 3.15, 3.4, 1.65, "+0.1764", "Net Benefit (π=25%)", BLUE, "Против +0.0625 у «Направлять всех»")
    add_kpi_card(s6, 9.5, 5.05, 3.4, 1.65, "81% → 96%", "Вклад чеклиста Глазго", AMBER, "Рост Mel Recall (G=0 → G=5)")
    set_notes(s6, "Слайд 8 (1 мин): Decision-Curve Analysis доказывает реальную клиническую полезность: система стабильно превосходит тривиальные стратегии «направлять всех» и «никого не направлять» во всём диапазоне реалистичной превалентности 1%–50%.")

    # ------------------------------------------------------------------
    # SLIDE 9: Patch-Localizer on Distant Shots (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Патч-Локализатор (Auto-Crop) на дальних снимках", "Восстановление качества при удалении камеры 3×–4× (08c & 08e)", 9)

    add_picture_fit(s7, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_4_autocrop_honest_baselines.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s7, 9.5, 1.25, 3.4, 1.65, "0.824 F1", "Дальний план 4.0×", TEAL, "Против 0.314 Full-Frame и 0.504 Center-Crop")
    add_kpi_card(s7, 9.5, 3.15, 3.4, 1.65, "97.5%", "Mel Red Recall (4.0×)", CRIMSON, "DINOv2 + Coreset (<9 КБ) + CIE L*a*b*")
    add_kpi_card(s7, 9.5, 5.05, 3.4, 1.65, "813 мс", "Быстрее 3×3 Tiling", BLUE, "3×3 Tiling: 1 205 мс и F1 = 0.508")
    set_notes(s7, "Слайд 9 (1.3 мин): Показываем наш оригинальный модуль локализации на дальних снимках и честное сравнение с простыми бейзлайнами. Мы не скрываем, что на 2× выигрывает Center-Crop, но на реальных дальних кадрах 3×–4× наш локализатор уверенно бьёт все альтернативы.")

    # ------------------------------------------------------------------
    # SLIDE 10: Full Dev Pool Ablation (08g) (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Гипотеза ментора (08g): Raw vs Auto-Crop v1→v2 vs Mixed", "Полный 5-Fold эксперимент на всех 6 924 фото Dev Pool", 10)

    add_picture_fit(s8, PROJECT_ROOT / "artifacts/experiments/s35g_v2_autocrop_vs_mixed_summary/fig1_v1_vs_v2_vs_raw.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s8, 9.5, 1.25, 3.4, 1.65, "+7.08 п.п.", "Фикс бага v1 → v2", AMBER, "71% макро сохранены Raw по CIE L*a*b* ΔE")
    add_kpi_card(s8, 9.5, 3.15, 3.4, 1.65, "p = 0.958", "Mixed v2 (2-View TTA)", BLUE, "Паритет с Raw (0.6894 vs 0.6898), но 2× время")
    add_kpi_card(s8, 9.5, 5.05, 3.4, 1.65, "Raw v1.0", "Итоговый выбор", TEAL, "109.7 мс CPU + Auto-Crop только на дальних")
    set_notes(s8, "Слайд 10 (1.5 мин): Это прямой ответ на идею ментора обучить ансамбль только на увеличенных кропах. Сначала нашли баг v1 (92-й перцентиль обрезал 99.9% фото), починили его в v2 (вернув +7 п.п.), и на полном 5-Fold CV доказали, что Raw-ансамбль остаётся лучшим для v1.0, а Mixed v2 2-View TTA — сильный кандидат для v1.1.")

    # ------------------------------------------------------------------
    # SLIDE 11: Personal Skin Map & Capture Advisor (Enlarged Chart + 3 Cards)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Многоочаговый скрининг (Skin Map) и Capture Advisor", "Поиск до 4 очагов на кадре и симптом «гадкого утёнка» (08f)", 11)

    add_picture_fit(s9, PROJECT_ROOT / "artifacts/experiments/personal_skin_map_08f/figures/fig08f_2_multi_roi_recall_and_artifact_stress.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s9, 9.5, 1.25, 3.4, 1.65, "87.1%", "Top-1 Malignant Hit", TEAL, "На 62 реальных пациентах с ≥3 очагами")
    add_kpi_card(s9, 9.5, 3.15, 3.4, 1.65, "69.4%", "Multi-ROI Recall@3", BLUE, "В 2.15× выше одиночного ROI (32.2%)")
    add_kpi_card(s9, 9.5, 5.05, 3.4, 1.65, "0.0%", "Ложный захват ручки", NAVY, "Складка: 3.3% • Capture Advisor: 95–100%")
    set_notes(s9, "Слайд 11 (1 мин): Показываем прикладные UX-улучшения для Telegram-бота: обнаружение до 4 отдельных очагов на одном кадре с фильтрацией синей ручки и складок кожи, а также советник по качеству съёмки Capture Advisor.")

    # ------------------------------------------------------------------
    # SLIDE 12: Phase 4 Blind Internal Test (367) — Clean Visual + KPI Strip
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Слепой Internal Test (n = 367, 231 новый пациент)", "Однократный прогон замороженного model.onnx на оригиналах (0% утечки)", 12)

    add_picture_fit(s10, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig1_generalization_dev_vs_internal.png", 0.35, 1.12, 8.95, 4.35)

    add_kpi_card(s10, 9.5, 1.2, 3.4, 1.35, "0.6947", "Subtype Macro-F1", NAVY, "Balanced Acc = 0.7053")
    add_kpi_card(s10, 9.5, 2.7, 3.4, 1.35, "74.7%", "Benign Non-Red Spec", BLUE, "71 / 95 доброкачественных")
    add_kpi_card(s10, 9.5, 4.2, 3.4, 1.35, "0.032", "Triage ECE (без подгонки)", TEAL, "Brier = 0.0962")

    add_kpi_card(s10, 0.45, 5.68, 2.9, 1.28, "0.9331", "Triage ROC-AUC", TEAL, "95% CI [0.898, 0.964]")
    add_kpi_card(s10, 3.55, 5.68, 2.9, 1.28, "0.8698", "Triage Macro-F1", BLUE, "Выше Dev OOF (0.839)")
    add_kpi_card(s10, 6.65, 5.68, 2.9, 1.28, "92.5%", "Malignant Red Rec", CRIMSON, "161 / 174 (Mel: 12 / 15)")
    add_kpi_card(s10, 9.75, 5.68, 3.15, 1.28, "1.15%", "Malignant FRR (G=0)", TEAL, "2/174 (0.00% без анкеты)")
    set_notes(s10, "Слайд 12 (1.5 мин): Главный момент защиты — результаты однократного слепого теста на 367 оригиналах 231 нового пациента. Модель не переобучилась: Triage ROC-AUC 0.9331, Triage F1 0.8698, ложное успокоение злокачественных всего 1.15% (2 из 174 при G=0 и 0 из 174 без опросника).")

    # ------------------------------------------------------------------
    # SLIDE 13: Internal Test — Confusion Matrices & 3-Zone Routing (Pure Visual!)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Internal Test (367): Матрицы ошибок и 3-зонный триаж", "Mel OvR AUC = 0.961 • Nev = 0.986 • Главная путаница внутри Red (SCC ↔ BCC)", 13)

    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig2_confusion_matrices.png", 0.35, 1.15, 6.45, 5.75)
    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig4_triage_zones_stacked.png", 6.9, 1.15, 6.1, 5.75)

    set_notes(s11, "Слайд 13 (1.3 мин): Слева — матрицы ошибок по 6 классам и 3 зонам триажа. Главная путаница внутри злокачественных (SCC ↔ BCC), что не вредит маршрутизации, так как оба ведут в Красную зону. Справа — 100%-бары распределения Red/Yellow/Green при G=0: 92.5% злокачественных в Красной зоне, 74.7% доброкачественных не в Красной.")

    # ------------------------------------------------------------------
    # SLIDE 14: Internal Test — Visual Error Analysis (Enlarged Gallery + 3 Compact Cards)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Internal Test (367): Визуальный разбор ошибок", "Ряд 1: 3 не-Красные меланомы • Ряд 2: Топ-5 ложных тревог • Ряд 3: Верные TP", 14)

    add_picture_fit(s12, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig9_visual_error_gallery.png", 0.35, 1.1, 9.65, 5.95)

    add_kpi_card(s12, 10.15, 1.25, 2.8, 1.65, "Ряд 1", "3 сложные меланомы", CRIMSON, "Мимикрируют под невус → ловит Глазго")
    add_kpi_card(s12, 10.15, 3.15, 2.8, 1.65, "Ряд 2", "Ложные тревоги (FP)", AMBER, "Атипичные пятна → безопасный осмотр")
    add_kpi_card(s12, 10.15, 5.05, 2.8, 1.65, "Ряд 3", "Уверенные TP", TEAL, "P(mal) > 0.85 + верный k-NN аналог")
    set_notes(s12, "Слайд 14 (1.3 мин): Показываем реальные оригиналы ошибок. Видно, что 3 пропущенные в Красную зону меланомы визуально действительно почти неотличимы от доброкачественных пятен без дерматоскопа — именно поэтому клинический опросник Глазго является обязательной частью системы.")

    # ------------------------------------------------------------------
    # SLIDE 15: External Stress-Test Stanford DDI (656) — Pure Visual + 3 KPI Strip
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Внешний стресс-тест: Stanford DDI (n = 656) и FST I–VI", "Честная фиксация Domain Shift (воспроизведение Science Advances 2022)", 15)

    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig1_domain_shift_progression.png", 0.35, 1.12, 6.25, 4.3)
    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig2_fitzpatrick_disparity.png", 6.7, 1.12, 6.3, 4.3)

    add_kpi_card(s13, 0.45, 5.62, 3.9, 1.32, "0.653 AUC", "Mapped 6-Class (n=341)", BLUE, "All 656 = 0.567 (48% — редкие OOD)")
    add_kpi_card(s13, 4.7, 5.62, 3.9, 1.32, "0.437 AUC", "Тёмная кожа FST V–VI", CRIMSON, "Против 0.627 на FST III–IV")
    add_kpi_card(s13, 8.95, 5.62, 3.9, 1.32, "Честно", "Без подгонки порогов", NAVY, "Границы применимости v1.0")
    set_notes(s13, "Слайд 15 (1.5 мин): Не скрываем просадку на внешнем Stanford DDI! Наша просадка с 0.933 до 0.653/0.567 и резкий сдвиг на FST V–VI полностью воспроизводят знаменитую статью Daneshjou et al. (Science Advances 2022) для топовых моделей дерматологии. Это честная граница применимости v1.0.")

    # ------------------------------------------------------------------
    # SLIDE 16: Stanford DDI — Open-World OOD & Safety Containment (Enlarged + 3 Cards)
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Stanford DDI (656): Открытый мир и защита от FRR", "3-зонная защита не отпустила раки в Зелёную зону даже под Domain Shift", 16)

    add_picture_fit(s14, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig3_4_roc_and_triage_zones_ddi.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s14, 9.5, 1.25, 3.4, 1.65, "100%", "Удержание меланом", TEAL, "21 из 21 (14 Red + 7 Yellow, 0 Green)")
    add_kpi_card(s14, 9.5, 3.15, 3.4, 1.65, "0.58%", "Malignant Green FRR", TEAL, "170/171 раков (47/48 OOD-раков!)")
    add_kpi_card(s14, 9.5, 5.05, 3.4, 1.65, "46.4%", "Benign Non-Red Spec", AMBER, "Честная цена перестраховки при сдвиге")
    set_notes(s14, "Слайд 16 (1.3 мин): Вот зачем мы строили 3-зонную архитектуру безопасности с гейтами неопределённости! Даже когда классификатор сталкивается с 48 редкими незнакомыми видами рака на чужой клинике, 99.4% злокачественных случаев и 100% меланом не попадают в Зелёную зону.")

    # ------------------------------------------------------------------
    # SLIDE 15: 4-Way Zero-Shot VLM / LLM Benchmark (n = 1 023)
    # ------------------------------------------------------------------
    s15_vlm = prs.slides.add_slide(blank)
    add_header(s15_vlm, "Честный 4-сторонний бенчмарк VLM / LLM (n = 1 023 фото, ноутбук 10)", "DermaTriage ONNX (CPU) vs OpenAI GPT-5 vs Google MedGemma 2 E4B vs GPT-4.1-mini", 17)

    add_picture_fit(s15_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig1_4way_onnx_vs_gpt5_vs_medgemma_vs_gpt41mini.png", 0.35, 1.1, 12.6, 4.15)

    add_styled_table(
        s15_vlm, 0.4, 5.32, 12.5, 1.75,
        ["Модель (промпт describe-first)", "Int. Sub F1", "Int. AUC", "Int. FRR", "DDI FST V–VI AUC", "DDI Mel FRR", "Скорость / Цена (1k)"],
        [
            ["DermaTriage ONNX (CPU, офлайн)", "0.6947", "0.9331", "1.15%", "0.4368 (FRR 2.1%)", "0.0% (0/21)", "109.7 мс / $0"],
            ["OpenAI GPT-5 (low, Cloud API)", "0.4948", "0.8588", "3.45%", "0.5100 (FRR 60.4%)", "66.7% (14/21)", "6 755 мс (62×) / $4.55"],
            ["MedGemma 2 E4B (Local GPU)", "0.3433", "0.7520", "9.77%", "0.6125 (OOD 0.621)", "76.2% (16/21)", "2 096 мс (19×) / $0"],
            ["OpenAI GPT-4.1-mini (Cloud API)", "0.3056", "0.6916", "1.72%", "0.5776 (FRR 31.3%)", "42.9% (9/21)", "2 477 мс (23×) / $0.34"],
        ],
        col_widths=[3.15, 1.15, 1.05, 1.0, 2.05, 1.55, 2.55],
        highlight_row=0,
        font_size=9.5,
    )
    set_notes(s15_vlm, "Слайд 15 (1.5 мин): Прямой ответ на вопрос «зачем обучать компактный ансамбль, если есть GPT-5 и MedGemma 2?». Мы честно прогнали 3 универсальные VLM/LLM на всех 1 023 тестовых фото с одинаковым describe-first промптом. На Internal Test наш 110-мс CPU-ансамбль обыграл даже флагман OpenAI GPT-5 (+20 п.п. по Sub F1, +7.4 п.п. по AUC, в 3 раза ниже FRR, в 62 раза быстрее, бесплатно и без отправки фото в облако). А на внешнем DDI все 3 VLM/LLM провалили безопасность: даже GPT-5 просел на тёмной коже FST V–VI до 0.51 и отправил 14 из 21 меланом (66.7%) в Зелёную зону!")

    # ------------------------------------------------------------------
    # SLIDE 16: GPT-5 ROC Curves & Real Missed Melanomas on Stanford DDI
    # ------------------------------------------------------------------
    s16_vlm = prs.slides.add_slide(blank)
    add_header(s16_vlm, "Почему флагман GPT-5 не заменяет DermaTriage: ROC и пропуски меланомы", "Наглядный разбор: где GPT-5 ошибается, а калиброванный ONNX-триаж страхует пациента", 18)

    add_picture_fit(s16_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig2_4way_roc_and_gpt5_cm.png", 0.35, 1.1, 12.6, 3.05)
    add_picture_fit(s16_vlm, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig3_gpt5_missed_ddi_melanomas.png", 0.35, 4.2, 12.6, 2.85)
    set_notes(s16_vlm, "Слайд 16 (1 мин): Сверху — наложенные ROC-кривые всех 4 моделей на Internal Test и DDI плюс матрица ошибок GPT-5. Снизу — реальные меланомы из Stanford DDI (в том числе на тёмной коже FST 56), которые флагман GPT-5 уверенно отправил в Зелёную зону (P_mal = 0.05–0.12), тогда как наш DermaTriage ONNX их перехватил. При этом бесплатная локальная MedGemma 2 E4B обогнала GPT-5 на OOD (0.621 vs 0.429) и на тёмной коже FST V–VI (0.613 vs 0.510).")

    # ------------------------------------------------------------------
    # SLIDE 19: Engineering Architecture, Quality Gate & CPU Latency (Visual Cards)
    # ------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "Инженерная архитектура, защита от брака и скорость CPU", "Telegram (RU/EN/KO) → FastAPI → ONNX Runtime → PostgreSQL + PDF", 19)

    add_picture_fit(s15, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig8_degradation_and_latency.png", 0.35, 1.12, 8.95, 5.9)

    add_kpi_card(s15, 9.5, 1.25, 3.4, 1.65, "100% / 94%", "Отсев брака фото", CRIMSON, "100% Blur • 94% темнота • 88% контраст")
    add_kpi_card(s15, 9.5, 3.15, 3.4, 1.65, "109.7 мс", "CPU ONNX Runtime", TEAL, "p95 = 125.6 мс • SHA-256 контроль")
    add_kpi_card(s15, 9.5, 5.05, 3.4, 1.65, "RAM + 106", "Приватность и тесты", BLUE, "Фото не хранятся • 106 passed pytest")
    set_notes(s15, "Слайд 19 (1.3 мин): Инженерная реализация: полный стек в Docker, мультиязычный Telegram-бот (RU/EN/KO), PDF-памятка Zero Anchoring, стресс-тест фильтра брака и реальная скорость 109.7 мс на обычном CPU.")

    # ------------------------------------------------------------------
    # SLIDE 20: Summary & v2.0 Roadmap (Clean 4+4 Visual Card Grid — Zero Walls of Text!)
    # ------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "Итоги DermaTriage v1.0 и дорожная карта v2.0", "Доказанные результаты, честные границы и следующие шаги", 20)

    # Top row: 4 Achievement Cards
    add_kpi_card(s16, 0.45, 1.35, 2.95, 2.25, "0.9331", "Internal Test AUC", TEAL, "Нет переобучения • FRR 1.15%\n109.7 мс CPU • 0% утечки")
    add_kpi_card(s16, 3.62, 1.35, 2.95, 2.25, "21 / 21", "Меланомы DDI вне Green", TEAL, "99.4% всех раков (170/171)\nудержаны под Domain Shift")
    add_kpi_card(s16, 6.79, 1.35, 2.95, 2.25, "62×", "Быстрее флагмана GPT-5", BLUE, "+20 п.п. Sub F1 in-domain\n$0 и 100% приватность")
    add_kpi_card(s16, 9.96, 1.35, 2.95, 2.25, "106 / 106", "Зелёные автотесты", NAVY, "25 ноутбуков (01–10)\nFastAPI + Bot + Docker")

    # Divider label
    lbl = s16.shapes.add_textbox(Inches(0.45), Inches(3.85), Inches(12.4), Inches(0.45))
    lp = lbl.text_frame.paragraphs[0]
    lp.text = "Ограничения v1.0  →  План развития v2.0"
    lp.font.name = FONT_MAIN
    lp.font.size = Pt(15)
    lp.font.bold = True
    lp.font.color.rgb = NAVY

    # Bottom row: 4 Roadmap Cards
    add_kpi_card(s16, 0.45, 4.4, 2.95, 2.35, "FST V–VI", "Тёмные фототипы", CRIMSON, "Пополнение пермиссивными\nданными FST V–VI")
    add_kpi_card(s16, 3.62, 4.4, 2.95, 2.35, "OOD + CRC", "Открытый мир", AMBER, "Встроить 1920D OOD +\nMondrian в боевой ONNX")
    add_kpi_card(s16, 6.79, 4.4, 2.95, 2.35, "CC-BY", "Коммерческий пул", BLUE, "Переобучение без CC BY-NC\n+ проспективная клиника")
    add_kpi_card(s16, 9.96, 4.4, 2.95, 2.35, "Гибрид VLM", "Локальная MedGemma 2", TEAL, "Приватный OOD-контур +\nголосовой сбор Глазго")
    set_notes(s16, "Слайд 20 (1.5 мин): Подводим честный итог: что доказано на слепых тестах и в 4-стороннем бенчмарке против GPT-5 и MedGemma 2, какие 4 ограничения мы честно фиксируем и как развивать систему в v2.0. Спасибо за внимание, готов к вопросам!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 20-slide presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
