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
    pf.text = "DermaTriage v1.0  •  Финальный проект по Data Science  •  Не является медицинским изделием"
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
    p2.text = "Гибридная система анализа кожных образований по фото со смартфона\nи 3-зонного клинического триажа"
    p2.space_before = Pt(16)
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(23)
    p2.font.color.rgb = RGBColor(210, 232, 245)

    p3 = tf.add_paragraph()
    p3.text = "Multi-Task ансамбль (ConvNeXt + Swin + DINOv2)  •  Патч-Локализатор  •  k-NN XAI  •  Опросник Глазго (NICE NG12)"
    p3.space_before = Pt(24)
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(145, 225, 200)

    # Bottom clean meta + medical disclaimer
    tb_m = s1.shapes.add_textbox(Inches(0.85), Inches(5.55), Inches(11.6), Inches(1.3))
    tfm = tb_m.text_frame
    tfm.word_wrap = True
    pm1 = tfm.paragraphs[0]
    pm1.text = "Финальный проект по Data Science  •  Версия 1.0  •  2026"
    pm1.font.name = FONT_MAIN
    pm1.font.size = Pt(15)
    pm1.font.bold = True
    pm1.font.color.rgb = NAVY

    pm2 = tfm.add_paragraph()
    pm2.text = "Экспериментальная научно-исследовательская система поддержки маршрутизации. Не является медицинским изделием и не ставит клинический диагноз."
    pm2.space_before = Pt(10)
    pm2.font.name = FONT_MAIN
    pm2.font.size = Pt(11.5)
    pm2.font.color.rgb = MUTED_TXT
    set_notes(s1, "Слайд 1: Представляем финальный проект по Data Science — DermaTriage v1.0. Система анализирует обычные фото кожных образований со смартфона и помогает безопасно маршрутизировать пациента по 3 зонам риска. Сразу фиксируем дисклеймер: это исследовательский прототип, а не медицинский диагноз.")

    # ------------------------------------------------------------------
    # SLIDE 2: Actual Problem Visualization + Project Goal
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Проблема и цель проекта", "Почему стандартного бинарного классификатора «рак / не рак» недостаточно", 2)

    # Left: 3 Visual Problem Cards
    add_card(
        s2, 0.45, 1.25, 6.05, 1.7,
        "1. Асимметричная цена ошибки",
        "Пропуск меланомы опасен для жизни",
        CRIMSON,
        "Но отправка 100% здоровых пациентов перегружает онкологов → нужен баланс риска и специфичности.",
        big_pt=18,
    )
    add_card(
        s2, 0.45, 3.15, 6.05, 1.7,
        "2. Сложные фото со смартфона",
        "Дальние кадры, размытие и разный свет",
        AMBER,
        "Без дерматоскопа очаг часто занимает < 2% кадра, а ранняя меланома визуально похожа на невус.",
        big_pt=18,
    )
    add_card(
        s2, 0.45, 5.05, 6.05, 1.7,
        "3. Недостаток одного лишь фото",
        "Визуально без динамики ошибается даже врач",
        BLUE,
        "Нужно учитывать симптомы пациента (рост, кровоточивость, изменение цвета) по клинической шкале Глазго.",
        big_pt=18,
    )

    # Right: Goal + 3 Triage Zones Table
    add_card(
        s2, 6.8, 1.25, 6.05, 2.35,
        "Цель DermaTriage",
        "Безопасная маршрутизация по 3 зонам + 6 подтипам",
        TEAL,
        "Объединить Multi-Task ансамбль компьютерного зрения, авто-локализацию очага, справочный k-NN и 7-точечный чеклист Глазго (NICE NG12).",
        big_pt=20,
    )
    add_table(
        s2, 6.8, 3.9, 6.05, 2.85,
        ["Зона триажа", "Подтипы", "Маршрут пациента"],
        [
            ["● RED (Malignant)", "mel, bcc, scc", "Срочно к врачу"],
            ["● YELLOW (Precancer)", "ack / неясность", "Плановый дерматолог"],
            ["● GREEN (Benign)", "nev, sek", "Наблюдение (лишь при G=0)"],
        ],
        col_widths=[2.05, 1.65, 2.35],
        font_size=11.5,
    )
    set_notes(s2, "Слайд 2: Показываем три реальные проблемы, которые решает проект: асимметричная цена ошибки, неидеальные фото со смартфона и невозможность отличить часть ранних меланом от родинок без анамнеза. Поэтому цель — не бинарный ответ, а 3-зонная маршрутизация + 6 подтипов + чеклист Глазго.")

    # ------------------------------------------------------------------
    # SLIDE 3: Static Full Dataflow Blueprint (Enlarged Fonts!)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "Архитектура: полный путь снимка от фото до триажа и k-NN",
        "Две параллельные ветки: Ветка А (2 головы → Softmax → Soft Voting 1/3) и Ветка Б (1920D → Top-3 k-NN)",
        3,
    )
    add_picture_fit(s3, PROJECT_ROOT / "artifacts/visualizations/dermatriage_pipeline_full.png", 0.18, 1.04, 12.97, 6.05)
    set_notes(s3, "Слайд 3: Подробно проходим по схеме. Фото 224×224 идёт параллельно в 3 бэкбона (768D / 768D / 384D). Ветка А: у каждого бэкбона по 2 линейные головы (6 и 3 класса), Softmax, равный Soft Voting (1/3) и Temperature Scaling. Классификатор 1 выдаёт 6 подтипов в отчёт и страхует Классификатор 2 порогом P(mel)≥0.20. Ветка Б (ДО голов): склейка 768+768+384 = 1920D → L2-Norm → справочный Top-3 k-NN (не меняет зону!).")

    # ------------------------------------------------------------------
    # SLIDE 4: Datasets, Cleaning & 0% Leakage
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Данные, очистка и 0% утечки пациентов (Phase 1)", "Только открытые клинические (недерматоскопические) датасеты без ручной переразметки", 4)

    add_picture_fit(s4, PROJECT_ROOT / "artifacts/visualizations/slide5_data_cleaning_funnel.png", 0.30, 1.12, 12.73, 4.38)
    add_card(s4, 0.45, 5.65, 3.9, 1.32, "0% утечки", "StratifiedGroupKFold", TEAL, "Разбиение строго по patient_id + SHA-256", big_pt=22)
    add_card(s4, 4.72, 5.65, 3.9, 1.32, "−1 815 фото", "Удалено на EDA", CRIMSON, "Fitzpatrick17k (водяной знак SFS) + unmapped", big_pt=22)
    add_card(s4, 8.98, 5.65, 3.9, 1.32, "656 DDI", "Внешний тест под замком", BLUE, "Изолирован до финального слепого теста", big_pt=22)
    set_notes(s4, "Слайд 4: Показываем воронку очистки: из 9 106 кандидатов удалили Fitzpatrick17k из-за шортката водяного знака SFS и 1 220 неразмеченных ISIC. Осталось 7 291 рабочих фото (6 924 Dev Pool + 367 Internal Test) + 656 внешнего Stanford DDI. Разбиение строго по patient_id — утечка 0%.")

    # ------------------------------------------------------------------
    # SLIDE 5: Model Evolution (Baseline -> Ensemble)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Эволюция моделей: от Baseline к 3-модельному ансамблю", "5-Fold CV на всём Dev Pool (n = 6 924) в равных условиях", 5)

    add_picture_fit(s5, PROJECT_ROOT / "artifacts/visualizations/slide6_model_progression.png", 0.30, 1.12, 12.73, 4.38)
    add_card(s5, 0.45, 5.65, 3.9, 1.32, "+9.93 п.п.", "К Baseline (p < 0.001)", TEAL, "Ансамбль бьёт лучший одиночный бэкбон (+2.34 п.п.)", big_pt=22)
    add_card(s5, 4.72, 5.65, 3.9, 1.32, "1/3 • 1/3 • 1/3", "Равный Soft Voting", BLUE, "Бэкбоны в пределах ~1% — без переобучения весов", big_pt=21)
    add_card(s5, 8.98, 5.65, 3.9, 1.32, "Linear > MLP", "5-Fold абляция голов", NAVY, "MLP на 1920D переобучился (−3.18 п.п.)", big_pt=21)
    set_notes(s5, "Слайд 5: От бейзлайна EfficientNet-B0 (0.5905) через Weighted CE и подбор Optuna пришли к разнородному ансамблю ConvNeXt + Swin + DINOv2 (0.6898 на всём пуле и 0.7353 на чистом patient_id). Линейные головы победили MLP, а равные веса 1/3 исключили переобучение весов.")

    # ------------------------------------------------------------------
    # SLIDE 6: Simple Calibration + Thresholds + Glasgow (NO Mondrian/CRC/DCA!)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Калибровка вероятностей, пороги триажа и опросник Глазго", "Честные вероятности (Temperature Scaling) + правила клинической безопасности", 6)

    add_picture_fit(s6, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig5_calibration_reliability.png", 0.35, 1.15, 6.75, 5.75)

    add_table(
        s6, 7.3, 1.25, 5.6, 2.75,
        ["Замороженный порог (Dev OOF)", "Значение"],
        [
            ["P(malignant) → RED (Кл. 2)", "≥ 0.35"],
            ["P(melanoma) → RED (страховка Кл. 1)", "≥ 0.20"],
            ["P(precancer) → YELLOW", "≥ 0.25"],
            ["P(benign) & Entropy → GREEN", "≥ 0.75 / ≤ 0.75"],
        ],
        col_widths=[3.85, 1.75],
        font_size=11.5,
    )
    add_card(
        s6, 7.3, 4.25, 5.6, 1.25,
        "ECE: 0.06 → 0.03",
        "Temperature Scaling (T = 0.83 / 0.86)",
        TEAL,
        "Вероятности соответствуют реальной частоте ошибок",
        big_pt=20,
    )
    add_card(
        s6, 7.3, 5.65, 5.6, 1.25,
        "Глазго (NICE NG12)",
        "G ≥ 3 → RED  •  Green только при 7/7 «Нет»",
        CRIMSON,
        "Перехватывает сложные случаи даже при плохом фото",
        big_pt=18,
    )
    set_notes(s6, "Слайд 6: Чтобы пороги работали честно, мы откалибровали вероятности методом Temperature Scaling (ECE упала с 0.06 до ~0.03). Справа — замороженные пороги триажа (включая страховку по меланоме P(mel)≥0.20) и два правила чеклиста Глазго.")

    # ------------------------------------------------------------------
    # SLIDE 7: Patch-Localizer — PatchCore Mini-Pipeline + REAL BEFORE->AFTER!
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Патч-Локализатор (Auto-Crop): адаптация PatchCore для кожи", "Находит мелкий очаг (< 1% кадра) через k-Center Coreset здоровой кожи и вырезает макро-кроп", 7)

    # Compact 4-step PatchCore-inspired pipeline strip
    pc_steps = [
        ("1. Сетка патчей", "12D CIE L*a*b* + Sobel\nна скане 320–448 px (CPU)", NAVY),
        ("2. Банк здоровой кожи", "PatchCore: k-Center Coreset\nэталонов нормальной кожи", BLUE),
        ("3. Карта аномалии", "Дистанция до банка кожи\n+ 8-направленный контраст", AMBER),
        ("4. Авто-кроп (+25%)", "Вырезка очага из оригинала\n3264×2448 → зум ×12.1", TEAL),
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
    add_card(s7, 0.45, 5.82, 3.9, 1.24, "×12.1 зум", "Из оригинала 3264×2448", TEAL, "Сохраняет текстуру, теряемую при ресайзе", big_pt=21)
    add_card(s7, 4.72, 5.82, 3.9, 1.24, "+52 п.п. F1", "На дальнем плане 4.0×", BLUE, "Melanoma Red Recall: 55% → 97.5%", big_pt=21)
    add_card(s7, 8.98, 5.82, 3.9, 1.24, "Адаптивно", "Только для дальних фото", NAVY, "71% макроснимков остаются без обрезки", big_pt=20)
    set_notes(s7, "Слайд 7: Как устроен наш Патч-Локализатор? Мы адаптировали идею PatchCore: вместо банка нормальных деталей на заводе мы строим k-Center Coreset банк здоровой кожи по 12D патч-дескрипторам CIE L*a*b* + градиенты Собеля (внутрикадровый + глобальный из Dev Pool) и комбинируем с 8-направленным круговым контрастом CIE L*a*b*. На реальном снимке ноги (ISIC_5009385) он находит очаг (<1% кадра) и вырезает макро-кроп с 25% отступом, возвращая +52 п.п. F1 на дальних планах.")

    # ------------------------------------------------------------------
    # SLIDE 8: Blind Internal Test (n = 367) — Clean 2-Bar Dev vs Test!
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Слепой Internal Test (n = 367, 231 новый пациент)", "Однократный прогон замороженной модели — переобучения нет!", 8)

    add_picture_fit(s8, PROJECT_ROOT / "artifacts/visualizations/slide8_generalization_clean2.png", 0.35, 1.12, 12.6, 4.38)
    add_card(s8, 0.45, 5.65, 2.95, 1.32, "0.9331", "Triage ROC-AUC", TEAL, "95% CI [0.898, 0.964]", big_pt=24)
    add_card(s8, 3.62, 5.65, 2.95, 1.32, "0.8698", "Triage Macro-F1", BLUE, "Выше Dev OOF (0.806)", big_pt=24)
    add_card(s8, 6.79, 5.65, 2.95, 1.32, "0.6947", "Subtype Macro-F1", NAVY, "Balanced Acc = 0.705", big_pt=24)
    add_card(s8, 9.96, 5.65, 2.95, 1.32, "1.15%", "Malignant FRR (G=0)", CRIMSON, "2/174 (0% без анкеты)", big_pt=24)
    set_notes(s8, "Слайд 8: Главный результат проекта — однократный слепой тест на 367 фото 231 нового пациента. На графике видно, что метрики на тесте не просели, а даже выросли по сравнению с кросс-валидацией: Triage ROC-AUC 0.9331, Triage F1 0.8698, опасные пропуски (FRR) — всего 1.15%.")

    # ------------------------------------------------------------------
    # SLIDE 9: Internal Test — Full-Width Enlarged Confusion Matrices
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Internal Test (367): Матрицы ошибок (6 подтипов и 3 зоны)", "Путаница SCC ↔ BCC внутри злокачественной группы не вредит маршрутизации (92.5% раков в Red)", 9)

    add_picture_fit(s9, PROJECT_ROOT / "artifacts/evaluation/phase4_internal_test/fig2_confusion_matrices.png", 0.35, 1.08, 12.63, 5.95)
    set_notes(s9, "Слайд 9: Крупные матрицы ошибок по 6 классам (слева) и 3 зонам триажа (справа). Основная путаница происходит между SCC и BCC — оба относятся к злокачественным и ведут в Красную зону, поэтому клиническая маршрутизация не страдает.")

    # ------------------------------------------------------------------
    # SLIDE 10: Visual Error Analysis — Large Readable 2x3 Gallery!
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Internal Test (367): Визуальный разбор ошибок", "Сверху — 3 сложные меланомы (не-Red) • Снизу — ложная тревога и уверенные TP", 10)

    add_picture_fit(s10, PROJECT_ROOT / "artifacts/visualizations/slide10_internal_errors_large6.png", 0.25, 1.08, 12.83, 6.0)
    set_notes(s10, "Слайд 10: Крупно показываем 6 реальных примеров. В верхнем ряду — все 3 меланомы, не попавшие в Красную зону: визуально они мимикрируют под кератоз или плоский невус, и именно здесь пациента страхует опросник Глазго. Внизу — ложная тревога на атипичном кератозе и два уверенных верных обнаружения рака (P=0.99).")

    # ------------------------------------------------------------------
    # SLIDE 11: External Stress-Test Stanford DDI (Unified Single Slide!)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Внешний стресс-тест: Stanford DDI (n = 656) и фототипы FST I–VI", "Честная проверка границ применимости на чужой клинике без подгонки порогов", 11)

    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig1_domain_shift_progression.png", 0.25, 1.10, 6.35, 4.35)
    add_picture_fit(s11, PROJECT_ROOT / "artifacts/evaluation/phase4_external_ddi/fig2_fitzpatrick_disparity.png", 6.72, 1.10, 6.35, 4.35)

    add_card(s11, 0.45, 5.62, 3.9, 1.35, "0.653 AUC", "На 6 известных классах", BLUE, "All 656 = 0.567 (48% — редкие OOD)", big_pt=22)
    add_card(s11, 4.72, 5.62, 3.9, 1.35, "0.437 AUC", "Тёмная кожа FST V–VI", CRIMSON, "Как в Science Advances 2022 (дефицит в обучении)", big_pt=22)
    add_card(s11, 8.98, 5.62, 3.9, 1.35, "100% / 99.4%", "Защита от FRR сработала!", TEAL, "21/21 меланом и 170/171 раков вне Green", big_pt=21)
    set_notes(s11, "Слайд 11: Один честный слайд по внешнему стресс-тесту Stanford DDI (656 фото). AUC падает из-за 48% незнакомых редких дерматозов и дефицита тёмной кожи FST V–VI (0.437) — ровно как в оригинальной статье Стэнфорда. Но главное: 3-зонная защита удержала 100% меланом (21/21) и 99.4% всех раков (170/171, FRR=0.58%) от попадания в Зелёную зону!")

    # ------------------------------------------------------------------
    # SLIDE 12: 4-Way VLM / LLM Benchmark (Single Clean Enlarged Slide!)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Сравнение с VLM / LLM (n = 1 023): DermaTriage vs GPT-5 и MedGemma 2", "Честный промпт describe-first на обоих слепых тестах (Internal 367 + DDI 656)", 12)

    add_picture_fit(s12, PROJECT_ROOT / "artifacts/evaluation/vlm_openai_gpt_5/fig1_4way_onnx_vs_gpt5_vs_medgemma_vs_gpt41mini.png", 0.25, 1.06, 12.83, 4.18)

    add_table(
        s12, 0.35, 5.30, 12.63, 1.78,
        ["Модель", "Internal Sub F1", "Internal AUC", "Internal FRR", "DDI FST V–VI AUC", "DDI Mel FRR"],
        [
            ["DermaTriage v1.0 (Наш ансамбль)", "0.6947", "0.9331", "1.15%", "0.4368 (FRR 2.1%)", "0.0% (0/21)"],
            ["OpenAI GPT-5 (флагман, Cloud)", "0.4948", "0.8588", "3.45%", "0.5100 (FRR 60.4%)", "66.7% (14/21)"],
            ["Google MedGemma 2 E4B (Local)", "0.3433", "0.7520", "9.77%", "0.6125 (OOD 0.621)", "76.2% (16/21)"],
            ["OpenAI GPT-4.1-mini (Cloud)", "0.3056", "0.6916", "1.72%", "0.5776 (FRR 31.3%)", "42.9% (9/21)"],
        ],
        col_widths=[3.65, 1.55, 1.45, 1.45, 2.45, 2.08],
        highlight_row=0,
        font_size=10.5,
    )
    set_notes(s12, "Слайд 12: По идее ментора честно прогнали 3 универсальные VLM/LLM на всех 1 023 фото. На Internal Test наш ансамбль обошёл даже флагман GPT-5 (+20 п.п. Sub F1, +7.4 п.п. AUC, в 3 раза ниже FRR). А на DDI все 3 VLM/LLM провалили безопасность: даже GPT-5 упал на тёмной коже до 0.51 и отправил 14 из 21 меланом (66.7%) в Зелёную зону! Локальная MedGemma 2 обошла GPT-5 на OOD и FST V–VI.")

    # ------------------------------------------------------------------
    # SLIDE 13: Summary (Proposal Target -> Achieved) & Detailed Roadmap v2.0
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Итоги проекта (План → Факт) и направления развития v2.0", "Сверка с целевыми ориентирами Project Proposal и следующие шаги", 13)

    add_table(
        s13, 0.45, 1.14, 12.43, 3.25,
        ["Показатель из Project Proposal", "Целевой ориентир", "Факт (Internal Test 367)"],
        [
            ["Чистая база без утечки по patient_id", "≥ 5 000 фото", "7 291 + 656 DDI (0% утечки)"],
            ["Классификатор 1 (6 подтипов, Macro-F1)", "≥ 0.65", "0.6947 (Balanced Acc 0.705)"],
            ["Классификатор 2 (3 зоны, Macro-F1 / AUC)", "≥ 0.70 / ≥ 0.85", "0.8698 / 0.9331"],
            ["Опасные пропуски (Malignant Green FRR)", "≤ 3.0%", "1.15% (DDI: 0.58%, 0/21 меланом)"],
            ["Калибровка вероятностей (ECE)", "≤ 0.05", "0.038 / 0.032 (без подгонки)"],
            ["Сравнение с Baseline и VLM / LLM", "Прирост к Baseline", "+9.93 п.п. • сильнее OpenAI GPT-5"],
        ],
        col_widths=[5.20, 2.75, 4.48],
        highlight_row=2,
        font_size=11,
    )

    lbl = s13.shapes.add_textbox(Inches(0.45), Inches(4.52), Inches(12.4), Inches(0.36))
    lp = lbl.text_frame.paragraphs[0]
    lp.text = "Направления развития (v2.0):"
    lp.font.name = FONT_MAIN
    lp.font.size = Pt(14)
    lp.font.bold = True
    lp.font.color.rgb = NAVY

    roadmap_cards = [
        (
            "1. Данные и справедливость",
            CRIMSON,
            [
                "Добор тёмных фототипов (FST V–VI) и редких дерматозов (устранение Domain Shift).",
                "Переобучение без ISIC MILK (CC BY-NC) на чистом CC-BY пуле для коммерции.",
            ],
        ),
        (
            "2. Локальный гибрид ONNX + VLM",
            BLUE,
            [
                "Калиброванный ONNX остаётся ядром безопасного триажа (FRR ~1%, 110 мс).",
                "Локальная MedGemma 2 добавляется как приватный слой OOD и диалога без облака.",
            ],
        ),
        (
            "3. Динамика (t₁ → t₂) и Skin Map",
            TEAL,
            [
                "Сравнение парных фото очага во времени (рост/изменение — критерий E в ABCDE).",
                "Многоочаговый скрининг «гадкого утёнка» и фильтр k-NN внутри зоны риска.",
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

    set_notes(s13, "Слайд 13: Подводим итог строго по целевым ориентирам из Project Proposal — все ключевые показатели достигнуты или перевыполнены на слепых тестах. Внизу — 3 конкретных и реалистичных направления развития в v2.0. Спасибо за внимание, готов к вопросам!")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved clean 13-slide DS presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_ds13_deck()
