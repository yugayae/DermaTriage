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
    # SLIDE 2: Problem, Asymmetric Cost & 2-Head + 3-Zone Architecture
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Постановка проблемы и архитектура 2 голов + 3 зоны триажа", "Асимметричная цена ошибки: почему бинарный ответ «рак / не рак» клинически опасен", 2)

    add_bullets(s2, 0.45, 1.2, 5.85, 5.7, [
        ("Проблема:", "Пропуск меланомы или карциномы в Зелёную зону (False-Reassurance) стоит жизни, но и отправка 100% здоровых к онкологу перегружает клинику."),
        ("Два выхода в одной сети:", "Классификатор 1 оценивает 6 нозологических подтипов (mel, bcc, scc, ack, nev, sek); Классификатор 2 напрямую предсказывает 3 зоны риска."),
        ("3 зоны маршрутизации:", "Красная (срочно к врачу), Жёлтая (плановый осмотр / предрак / неопределённость), Зелёная (низкий риск)."),
        ("Детерминированный чеклист Глазго (NICE NG12):", "7 вопросов симптомов работают поверх нейросети по жёсткому приоритету Red > Yellow > Green."),
        ("Защитные инварианты:", "Глазго ≥ 3 эскалирует в Красную зону даже при размытом фото (CB-2); Зелёная зона закрыта без всех 7 ответов «Нет» (CB-3)."),
    ], font_size=13)

    add_styled_table(
        s2, 6.55, 1.2, 6.3, 2.55,
        ["Зона триажа", "Подтипы (Кл. 1)", "Клиническое действие"],
        [
            ["🔴 Malignant", "mel, bcc, scc", "Срочная очная консультация"],
            ["🟡 Precancer", "ack", "Плановый осмотр дерматолога"],
            ["🟢 Benign", "nev, sek", "Наблюдение (только при G=0)"],
        ],
        col_widths=[1.75, 1.75, 2.8],
        font_size=11,
    )

    add_styled_table(
        s2, 6.55, 4.05, 6.3, 2.85,
        ["Замороженный порог (Dev Pool OOF)", "Значение", "Назначение"],
        [
            ["τ_malignant (P_mal ≥)", "0.35", "Красная зона по риску рака"],
            ["τ_melanoma (P_mel ≥)", "0.20", "Повышенный приоритет меланомы"],
            ["τ_precancer (P_pre ≥)", "0.25", "Жёлтая зона для предрака (ACK)"],
            ["τ_benign & Entropy", "≥ 0.75 / ≤ 0.75", "Допуск в Зелёную зону (при G=0)"],
        ],
        col_widths=[2.55, 1.25, 2.5],
        font_size=10.5,
    )
    set_notes(s2, "Слайд 2 (1.5 мин): Объясняем, почему нельзя ограничиваться бинарной классификацией. Наша сеть имеет две головы (6 подтипов и 3 зоны триажа) плюс независимый чеклист Глазго. Все пороги математически выбраны на Dev Pool OOF и заморожены до финальных тестов.")

    # ------------------------------------------------------------------
    # SLIDE 3: Datasets, Cleaning & Zero-Leakage Splits (Phase 1)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Аудит датасетов, очистка данных и 0% утечки пациентов (Phase 1)", "Только рецензируемые клинические (недерматоскопические) наборы без ручной переразметки", 3)

    add_styled_table(
        s3, 0.45, 1.2, 12.4, 3.05,
        ["Датасет", "Лицензия", "Снимки", "Роль в DermaTriage v1.0", "Группировка / Утечка"],
        [
            ["PAD-UFES-20", "CC BY 4.0", "2 298", "Dev Pool + Internal Test + k-NN", "patient_id (0 пересечений)"],
            ["ISIC Clinical Close-up", "CC0 / CC BY", "79", "Dev Pool + Internal Test + k-NN", "patient_id (0 пересечений)"],
            ["MED-NODE", "Research (UMCG)", "170", "Dev Pool + Internal Test", "patient_id (0 пересечений)"],
            ["ISIC MILK", "CC BY-NC", "4 744", "ТОЛЬКО Dev Pool (Train/CV)", "lesion_id (исключён из тестов/k-NN)"],
            ["Stanford DDI", "CC BY-NC 4.0", "656", "ТОЛЬКО External Test (1 прогон)", "0 совпадений SHA-256"],
        ],
        col_widths=[2.4, 1.7, 1.1, 3.8, 3.4],
        highlight_row=4,
        font_size=11,
    )

    add_bullets(s3, 0.45, 4.5, 6.05, 2.4, [
        ("Что отбросили после визуального EDA:", "Fitzpatrick17k (595 фото — водяной знак SFS и 92.8% перекос к раку), 1 220 unmapped ISIC, Google SCIN (нет гистологии), DermNet (запрет лицензии)."),
        ("Визуальный аудит виньетки:", "Проверили весь Dev Pool — дерматоскопия не просочилась (мягкая виньетка макро-линзы лишь на 0.29% кадров)."),
    ], font_size=12)

    add_bullets(s3, 6.8, 4.5, 6.05, 2.4, [
        ("Чистый рабочий пул:", "7 291 снимок (6 924 Dev Pool + 367 Internal Test из 231 пациента) + 656 внешнего Stanford DDI."),
        ("Двухуровневая защита от утечек:", "StratifiedGroupKFold строго по patient_id + проверка SHA-256 и визуальных дубликатов через DINOv2 (cos > 0.98)."),
    ], font_size=12)
    set_notes(s3, "Слайд 3 (1.5 мин): Показываем строгое происхождение данных. Все 5 источников имеют научные публикации. Отдельно подчёркиваем, что ISIC MILK не имеет patient_id и поэтому строго изолирован от Internal Test и k-NN, а Fitzpatrick17k удалён из-за шортката водяного знака SFS.")

    # ------------------------------------------------------------------
    # SLIDE 4: Model Progression (Baseline -> Optuna -> Ensemble + Linear vs MLP)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Эволюция моделей: от Baseline к 3-модельному ансамблю (Phase 2)", "5-Fold CV на полном Dev Pool (n = 6 924) в равных условиях (Apples-to-Apples)", 4)

    add_styled_table(
        s4, 0.45, 1.2, 12.4, 3.65,
        ["Этап / Модель", "Sub Macro-F1", "Balanced Acc", "Mel Recall", "Triage F1", "Triage AUC", "Прирост к Baseline"],
        [
            ["Baseline: EfficientNet-B0 (CE + basic)", "0.5905", "0.5751", "0.4021", "0.7528", "0.8823", "—"],
            ["Weighted CE + Strong Aug (exp04)", "0.6000", "0.6150", "0.4853", "0.7615", "0.8878", "+0.95 п.п. (Mel +8.3)"],
            ["Optuna TPE Full FT: DINOv2-Small", "0.6562", "0.6480", "0.5615", "0.7877", "0.9097", "+6.57 п.п."],
            ["Optuna TPE Full FT: Swin-Tiny", "0.6590", "0.6526", "0.5511", "0.7882", "0.9089", "+6.85 п.п."],
            ["Optuna TPE Full FT: ConvNeXt-Tiny", "0.6682", "0.6661", "0.5477", "0.7939", "0.9054", "+7.77 п.п."],
            ["Ансамбль: ConvNeXt + Swin + DINOv2", "0.6898 (pid 0.735)", "0.6801", "0.5806", "0.8058", "0.9216", "+9.93 п.п. (p < 0.001)"],
        ],
        col_widths=[3.65, 1.85, 1.25, 1.15, 1.15, 1.2, 2.15],
        highlight_row=5,
        font_size=10.5,
    )

    add_bullets(s4, 0.45, 5.05, 12.4, 1.9, [
        ("Почему 3 разнородных бэкбона:", "Свёрточная ConvNeXt-Tiny + иерархический Swin-Tiny + self-supervised DINOv2-Small бьют лучшую одиночную модель на +2.34 п.п. (Cluster Bootstrap p < 0.001) и медицинский BiomedCLIP (0.6177)."),
        ("Доказательство выбора линейных голов (5-Fold Linear vs MLP):", "MLP-256 помогает лишь при замороженном бэкбоне (+2.34 п.п.), при Full FT даёт 0 прироста (p = 0.746), а поверх 1920D переобучается (-3.18 п.п., p < 0.001)."),
    ], font_size=12)
    set_notes(s4, "Слайд 4 (1.5 мин): Одна сводная таблица вместо 10 разрозненных слайдов. Видим чёткую прогрессию: от 0.5905 на бейзлайне через Weighted CE и 15-триальную Optuna TPE к ансамблю 0.6898 (+9.93 п.п. на всём пуле и 0.7353 на чистом patient_id пуле). Также доказали на 5 фолдах, почему линейные головы лучше MLP.")

    # ------------------------------------------------------------------
    # SLIDE 5: Calibration, Mondrian 95% Conformal & CRC (Stage 3.5c)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Калибровка вероятностей, Mondrian 95% и Conformal Risk Control", "Математический контроль риска ложного успокоения (Stage 3.5c, Dev Pool OOF)", 5)

    add_picture_fit(s5, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_1_conformal_mondrian_and_crc.png", 0.4, 1.15, 8.2, 5.8)

    add_bullets(s5, 8.75, 1.2, 4.15, 5.7, [
        ("Вложенный Temperature Scaling:", "ECE снижен в 5–7 раз: 0.0610 → 0.0283 ± 0.0034 (Кл.1, pooled 0.0096) и 0.0336 → 0.0218 ± 0.0042 (Кл.2, pooled 0.0103)."),
        ("Проблема Marginal Conformal:", "При общем покрытии 94.99% редкий класс меланомы проседает до 91.16%."),
        ("Решение — Mondrian 95%:", "Класс-условные квантили выравнивают покрытие ≥ 94.5% во всех 6 классах (mel = 95.32%) и всех 4 группах тона кожи ITA°."),
        ("Conformal Risk Control (CRC):", "Снижает долю злокачественных в Зелёной зоне (FRR) до 0.47%–0.84% (≤ 1%), а меланом — до 2.25%."),
    ], font_size=12)
    set_notes(s5, "Слайд 5 (1.5 мин): Обычный Softmax даёт переуверенные вероятности. Вложенный Temperature Scaling снижает ECE до ~0.01, а переход с маргинальной на класс-условную конформность Mondrian выравнивает 95%-покрытие на меланоме и всех оттенках кожи ITA°, снижая FRR ниже 1%.")

    # ------------------------------------------------------------------
    # SLIDE 6: Decision-Curve Analysis (DCA) & Soft Glasgow Shift
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Клиническая польза (Decision-Curve Analysis) и анамнез Глазго", "Положительная чистая выгода (Net Benefit > Refer All) при превалентности 1%–50%", 6)

    add_picture_fit(s6, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_2_decision_curve_analysis.png", 0.4, 1.15, 8.3, 5.8)

    add_bullets(s6, 8.85, 1.2, 4.05, 5.7, [
        ("Первичное звено (π = 3%):", "Net Benefit = +0.0188 против 0.0000 у «Направлять всех» — экономия 66.9 лишних направлений на 100 обращений."),
        ("Дерм. клиника (π = 25%):", "Net Benefit = +0.1764 против +0.0625 у «Направлять всех»."),
        ("Симптоматический сдвиг логитов (α = 0.45):", "Плавный рост Mel Recall с 81.1% (G=0) до 91.5% (G=5; на patient_id пуле до 96.1%)."),
        ("Честный статус:", "Коэффициент α выбран эмпирически (в открытых датасетах нет анкет); в бою действует каноническое правило NICE NG12."),
    ], font_size=12)
    set_notes(s6, "Слайд 6 (1 мин): Decision-Curve Analysis доказывает реальную клиническую полезность: система стабильно превосходит тривиальные стратегии «направлять всех» и «никого не направлять» во всём диапазоне реалистичной превалентности 1%–50%.")

    # ------------------------------------------------------------------
    # SLIDE 7: Patch-Localizer on Distant Shots vs Honest Baselines
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Патч-Локализатор (Auto-Crop) на дальних снимках vs бейзлайны", "Восстановление качества при удалении камеры 3×–4× (Stage 3.5a–3.5c, 08c & 08e)", 7)

    add_picture_fit(s7, PROJECT_ROOT / "artifacts/experiments/methodology_hardening_08e/figures/fig08e_4_autocrop_honest_baselines.png", 0.4, 1.15, 8.3, 5.8)

    add_bullets(s7, 8.85, 1.2, 4.05, 5.7, [
        ("Как работает локализатор:", "DINOv2 патч-сетка + k-Center Greedy Coreset (<9 КБ) + 8-направленный контраст CIE L*a*b* → кроп из оригинала с 25% отступом."),
        ("Честное сравнение на 2.0×:", "На умеренной дистанции простой Center-Crop (0.8453) лидирует."),
        ("Победа на дальних планах 3×–4×:", "Фиксированные Center-Crop (0.504) и 2×2/3×3 Tiling (0.445–0.508) рушатся, а локализатор возвращает 0.757 (3×) и 0.824 (4×, Mel Recall = 97.5%)."),
        ("Быстрее тайлинга:", "813.5 мс против 1 205.3 мс у 3×3 Tiling."),
    ], font_size=12)
    set_notes(s7, "Слайд 7 (1.3 мин): Показываем наш оригинальный модуль локализации на дальних снимках и честное сравнение с простыми бейзлайнами. Мы не скрываем, что на 2× выигрывает Center-Crop, но на реальных дальних кадрах 3×–4× наш локализатор уверенно бьёт все альтернативы.")

    # ------------------------------------------------------------------
    # SLIDE 8: Full Dev Pool Ablation (08g): Raw vs Auto-Crop v1->v2 vs Mixed v2
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Проверка гипотезы ментора (08g): Raw vs Auto-Crop v1→v2 vs Mixed v2", "Полный 5-Fold эксперимент на всех 6 924 фото Dev Pool (3 бэкбона × 5 фолдов)", 8)

    add_picture_fit(s8, PROJECT_ROOT / "artifacts/experiments/s35g_v2_autocrop_vs_mixed_summary/fig1_v1_vs_v2_vs_raw.png", 0.4, 1.15, 8.35, 5.8)

    add_bullets(s8, 8.9, 1.2, 4.0, 5.7, [
        ("Находка и фикс бага (v1 → v2):", "Порог 92-го перцентиля в v1 ошибочно обрезал 99.9% фото (включая макро), уронив Sub F1 на -7.68 п.п. Фикс по CIE L*a*b* ΔE сохранил 71% макро нетронутыми и вернул +7.08 п.п.!"),
        ("Итог v2 vs Raw-чемпион:", "Даже после фикса Adaptive Auto-Crop v2 (0.6835, p=0.242) не обгоняет Raw (0.6898, AUC 0.9216)."),
        ("Mixed v2 → 2-View TTA:", "Полный паритет (0.6894, p=0.958) и +1.9 п.п. Mel Red Recall (83.0%), но 2× время инференса."),
        ("Решение для v1.0:", "Оставляем Raw-ансамбль (106 мс CPU), а Auto-Crop включаем строго по триггеру дальнего кадра."),
    ], font_size=11.5)
    set_notes(s8, "Слайд 8 (1.5 мин): Это прямой ответ на идею ментора обучить ансамбль только на увеличенных кропах. Показываем инженерную честность: сначала нашли баг v1, починили его в v2 (вернув +7 п.п.), и на полном 5-Fold CV доказали, что Raw-ансамбль остаётся лучшим для v1.0, а Mixed v2 2-View TTA — сильный кандидат для v1.1.")

    # ------------------------------------------------------------------
    # SLIDE 9: Personal Skin Map & Adaptive Capture Advisor (Stage 3.5d)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Многоочаговый скрининг (Personal Skin Map) и Capture Advisor", "Поиск нескольких очагов на одном фото и симптом «гадкого утёнка» (Stage 3.5d)", 9)

    add_picture_fit(s9, PROJECT_ROOT / "artifacts/experiments/personal_skin_map_08f/figures/fig08f_2_multi_roi_recall_and_artifact_stress.png", 0.4, 1.15, 8.3, 5.8)

    add_bullets(s9, 8.85, 1.2, 4.05, 5.7, [
        ("Реальные пациенты (n = 62 с ≥3 очагами):", "Связка Population Risk + Personal 1920D Outlier подняла Top-1 Malignant Hit Rate внутри пациента с 85.48% до 87.10%."),
        ("Multi-ROI Top-K (до 4 очагов):", "Проверка «долины здоровой кожи» и IoU ≤ 0.02 подняла Recall@3 до 69.44% против 32.22% у одного очага."),
        ("Устойчивость к артефактам:", "Ложный захват синей ручки — 0.0%, линейной складки локтя в Top-1 — 3.33%."),
        ("Adaptive Capture Advisor (n = 100):", "Автоматически подсказывает пользователю в боте, если фото размыто (95%), тёмное (97%), с бликом (87%) или снято издалека (100%)."),
    ], font_size=12)
    set_notes(s9, "Слайд 9 (1 мин): Показываем прикладные UX-улучшения для Telegram-бота: обнаружение до 4 отдельных очагов на одном кадре с фильтрацией синей ручки и складок кожи, а также советник по качеству съёмки Capture Advisor.")

    # ------------------------------------------------------------------
    # SLIDE 10: Phase 4 Blind Internal Test (367) — Generalization
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Финальный слепой тест (Phase 4): Internal Test (n = 367, 231 пациент)", "Однократный прогон замороженного model.onnx на оригиналах data/raw/ (0% утечки)", 10)

    add_picture_fit(s10, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig1_generalization_dev_vs_internal.png", 0.4, 1.15, 8.3, 4.35)

    add_kpi_card(s10, 0.45, 5.65, 2.9, 1.25, "0.9331", "Triage ROC-AUC", TEAL, "95% CI [0.898, 0.964]")
    add_kpi_card(s10, 3.55, 5.65, 2.9, 1.25, "0.8698", "Triage Macro-F1", BLUE, "Выше Dev Pool OOF (0.839)")
    add_kpi_card(s10, 6.65, 5.65, 2.9, 1.25, "92.5%", "Malignant Red Rec", CRIMSON, "161 / 174 (Mel: 12 / 15)")
    add_kpi_card(s10, 9.75, 5.65, 3.1, 1.25, "1.15%", "Malignant FRR (G=0)", TEAL, "2/174 (0.00% без анкеты)")

    add_bullets(s10, 8.85, 1.2, 4.05, 4.25, [
        ("Переобучения нет:", "На 231 новом пациенте Triage F1 (0.8698) и ROC-AUC (0.9331) даже выше валидации Dev Pool OOF!"),
        ("Subtype Macro-F1 = 0.6947:", "95% Cluster Bootstrap CI [0.6217, 0.7607], Balanced Acc = 0.7053."),
        ("Специфичность:", "74.7% (71/95) доброкачественных не попали в Красную зону (69.5% ушли в Green при G=0)."),
        ("Калибровка без подгонки:", "ECE_sub = 0.0382, ECE_tri = 0.0315, Brier = 0.0962."),
    ], font_size=12)
    set_notes(s10, "Слайд 10 (1.5 мин): Главный момент защиты — результаты однократного слепого теста на 367 оригиналах 231 нового пациента. Модель не переобучилась: Triage ROC-AUC 0.9331, Triage F1 0.8698, ложное успокоение злокачественных всего 1.15% (2 из 174 при G=0 и 0 из 174 без опросника).")

    # ------------------------------------------------------------------
    # SLIDE 11: Internal Test — Confusion Matrices & 3-Zone Routing
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Internal Test (367): Матрицы ошибок и 3-зонная маршрутизация", "Высокая точность по 6 подтипам (Mel OvR AUC = 0.961, Nev = 0.986) и безопасный триаж", 11)

    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig2_confusion_matrices.png", 0.35, 1.15, 6.45, 5.75)
    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig4_triage_zones_stacked.png", 6.9, 1.15, 6.1, 5.75)

    set_notes(s11, "Слайд 11 (1.3 мин): Слева — матрицы ошибок по 6 классам и 3 зонам триажа. Главная путаница внутри злокачественных (SCC ↔ BCC), что не вредит маршрутизации, так как оба ведут в Красную зону. Справа — 100%-бары распределения Red/Yellow/Green при G=0: 92.5% злокачественных в Красной зоне, 74.7% доброкачественных не в Красной.")

    # ------------------------------------------------------------------
    # SLIDE 12: Internal Test — Visual Error Analysis
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Internal Test (367): Честный визуальный разбор ошибок", "Все 3 не-Красные меланомы, топ-5 ложных тревог (FP) и верные срабатывания (TP)", 12)

    add_picture_fit(s12, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig9_visual_error_gallery.png", 0.35, 1.1, 9.2, 5.9)

    add_bullets(s12, 9.65, 1.2, 3.25, 5.7, [
        ("Ряд 1 (Сложные случаи):", "3 не-Красные меланомы визуально мимикрируют под плоский невус, себорейный и актинический кератоз — их перехватывает опросник Глазго!"),
        ("Ряд 2 (Ложные тревоги FP):", "Атипичные тёмные невусы и воспалённые кератозы модель консервативно отправляет на очный осмотр (Red)."),
        ("Ряд 3 (Уверенные TP):", "Типичные меланомы и карциномы уверенно получают P(mal) > 0.85 и верный k-NN аналог."),
    ], font_size=11.5)
    set_notes(s12, "Слайд 12 (1.3 мин): Показываем реальные оригиналы ошибок. Видно, что 3 пропущенные в Красную зону меланомы визуально действительно почти неотличимы от доброкачественных пятен без дерматоскопа — именно поэтому клинический опросник Глазго является обязательной частью системы.")

    # ------------------------------------------------------------------
    # SLIDE 13: External Stress-Test Stanford DDI (656) — Domain Shift & FST I-VI
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Внешний стресс-тест: Stanford DDI (n = 656) и фототипы FST I–VI", "Честная фиксация Domain Shift и диспропорции на тёмной коже (без подгонки порогов)", 13)

    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig1_domain_shift_progression.png", 0.35, 1.15, 6.25, 4.1)
    add_picture_fit(s13, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig2_fitzpatrick_disparity.png", 6.7, 1.15, 6.3, 4.1)

    add_bullets(s13, 0.45, 5.38, 12.4, 1.6, [
        ("Воспроизведение Science Advances 2022:", "На независимой клинике Стэнфорда AUC падает с 0.933 до 0.653 (на 6 известных классах) и 0.567 (на всех 656, где 48% — редкие незнакомые дерматозы вне обучения)."),
        ("Ключевая уязвимость — тёмная кожа FST V–VI:", "FST III–IV AUC = 0.627, FST I–II = 0.582, FST V–VI = 0.437 (разрыв −21.6 п.п. по Mal Red Recall) из-за дефицита тёмных фототипов в обучающем пуле."),
    ], font_size=12)
    set_notes(s13, "Слайд 13 (1.5 мин): Не скрываем просадку на внешнем Stanford DDI! Наша просадка с 0.933 до 0.653/0.567 и резкий сдвиг на FST V–VI полностью воспроизводят знаменитую статью Daneshjou et al. (Science Advances 2022) для топовых моделей дерматологии. Это честная граница применимости v1.0.")

    # ------------------------------------------------------------------
    # SLIDE 14: Stanford DDI — Open-World OOD & Safety Containment
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Stanford DDI (656): Открытый мир (315 OOD) и защита от FRR", "Даже при коллапсе классификатора 3-зонная защита не отпустила раки в Зелёную зону", 14)

    add_picture_fit(s14, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig3_4_roc_and_triage_zones_ddi.png", 0.4, 1.15, 8.35, 5.8)

    add_bullets(s14, 8.9, 1.2, 4.0, 5.7, [
        ("100% удержание меланом:", "Все 21 из 21 меланом DDI попали в Red (14) или Yellow (7) — 0 меланом в Зелёной зоне!"),
        ("99.4% удержание всех раков:", "170 из 171 злокачественных опухолей (включая 47 из 48 редких незнакомых OOD-раков!) не получили ложное успокоение (FRR = 0.58%)."),
        ("Как это сработало:", "При сдвиге домена энтропия выросла выше 0.75, и гейты неопределённости автоматически перевели спорные случаи в Жёлтую/Красную зону."),
        ("Честная цена защиты:", "Специфичность на доброкачественных снизилась до 46.4% (консервативная перестраховка)."),
    ], font_size=12)
    set_notes(s14, "Слайд 14 (1.3 мин): Вот зачем мы строили 3-зонную архитектуру безопасности с гейтами неопределённости! Даже когда классификатор сталкивается с 48 редкими незнакомыми видами рака на чужой клинике, 99.4% злокачественных случаев и 100% меланом не попадают в Зелёную зону.")

    # ------------------------------------------------------------------
    # SLIDE 15: Engineering Architecture, Quality Gate & CPU Latency
    # ------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "Инженерная архитектура, защита от брака фото и скорость CPU", "Воспроизводимый продакшен-стек без GPU: Telegram → FastAPI → ONNX → PostgreSQL + PDF", 15)

    add_picture_fit(s15, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig8_degradation_and_latency.png", 0.4, 1.15, 8.2, 5.8)

    add_bullets(s15, 8.75, 1.2, 4.15, 5.7, [
        ("Защита от брака (стресс-тест n=100×4):", "ImageValidator отсекает 100% Motion Blur, 94% сильной темноты и 88% низкого контраста до деградации классификатора."),
        ("ONNX Runtime CPU:", "109.7 мс среднее / 125.6 мс p95 на оригиналах (в 2× быстрее бюджета ≤ 250 мс), контроль SHA-256 при старте."),
        ("Приватность и Zero Anchoring:", "Фото обрабатываются строго в RAM (не пишутся в БД), аудит через HMAC-SHA256, PDF-памятка врачу без навязывания диагноза."),
        ("Качество кода:", "Модульный репозиторий (ml/, backend/, bot/), Docker Compose, 106 автотестов pytest (100% pass)."),
    ], font_size=12)
    set_notes(s15, "Слайд 15 (1.3 мин): Инженерная реализация: полный стек в Docker, мультиязычный Telegram-бот (RU/EN/KO), PDF-памятка Zero Anchoring, стресс-тест фильтра брака и реальная скорость 109.7 мс на обычном CPU.")

    # ------------------------------------------------------------------
    # SLIDE 16: Summary, Honest Limitations & v2.0 Roadmap
    # ------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "Итоги проекта, ограничения системы и план развития (v2.0)", "Честный баланс достигнутых результатов, уязвимостей и следующих шагов", 16)

    add_bullets(s16, 0.45, 1.2, 6.05, 5.7, [
        ("Главные достижения DermaTriage v1.0:", "+9.93 п.п. к Baseline; слепой Internal Test подтвердил отсутствие переобучения (Triage AUC 0.9331, Triage F1 0.8698, Mal FRR 1.15%, 109.7 мс CPU)."),
        ("Доказанная безопасность:", "Даже под экстремальным внешним сдвигом Stanford DDI 100% меланом (21/21) и 99.4% раков (170/171) удержаны от Зелёной зоны."),
        ("Полная воспроизводимость:", "24 ноутбука, 0% утечки данных, 106 зелёных автотестов, рабочий Telegram-бот и FastAPI-сервис."),
        ("Ответ на вопрос про VLM (MedGemma 2):", "Универсальные VLM проигрывают в калибровке, скорости (10–30с CPU) и чистоте претрейна, но идеальны как голосовой интерфейс поверх ONNX-ядра."),
    ], font_size=12.5)

    add_bullets(s16, 6.8, 1.2, 6.05, 5.7, [
        ("Ограничение 1 — Фототипы FST V–VI:", "Просадка на тёмной коже (DDI AUC = 0.437) → в v2.0 пополнение пермиссивными данными FST V–VI."),
        ("Ограничение 2 — Открытый мир (OOD):", "48% DDI вне 6 классов → в v2.0 встроить 1920D OOD-детектор и Mondrian Conformal прямо в боевой ONNX-бандл."),
        ("Ограничение 3 — Лицензия ISIC MILK (CC BY-NC):", "Веса v1.0 строго для исследований; коммерческий релиз требует переобучения на CC-BY пуле."),
        ("Ограничение 4 — Одиночный снимок и анкета:", "В v2.0 — продольное отслеживание динамики очага (Temporal Tracking), проспективная валидация с дерматологами и голосовой сбор Глазго через локальную VLM."),
    ], font_size=12.5)
    set_notes(s16, "Слайд 16 (1.5 мин): Подводим честный итог: что доказано на слепых тестах, какие 4 ограничения мы честно фиксируем и как развивать систему в v2.0 (пополнение FST V–VI, встраивание OOD+Mondrian, Temporal Tracking и голосовой сбор анамнеза через локальную VLM поверх нашего быстрого калиброванного ONNX-ядра). Спасибо за внимание, готов к вопросам!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 16-slide presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
