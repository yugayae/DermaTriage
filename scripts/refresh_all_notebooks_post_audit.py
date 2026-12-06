"""Refresh and re-execute notebooks 05b..08b after the overnight 5-fold / 100% Dev Pool update."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.training.experiment_runner import compute_oof_metrics

EXP_ROOT = ROOT / "artifacts" / "experiments"
NB_DIR = ROOT / "notebooks"


def refresh_triage_cost_and_no_milk() -> None:
    """Sync triage_cost_metrics.json and no_milk_ablation_summary.json with latest ensemble_v1_oof_calibrated.csv."""
    audit_dir = EXP_ROOT / "ablation_no_milk_audit"
    df_cal = pd.read_csv(EXP_ROOT / "ensemble_v1_oof_calibrated.csv")

    p_mal = df_cal["prob_malignant"].values
    p_pre = df_cal["prob_precancer"].values
    p_ben = df_cal["prob_benign"].values
    p_mel = df_cal["prob_mel"].values
    tp = np.clip(np.stack([p_mal, p_pre, p_ben], axis=1), 1e-12, 1.0)
    ent = -np.sum(tp * np.log(tp), axis=1)

    z = np.full(len(df_cal), "yellow", dtype=object)
    ir = (p_mal >= 0.35) | (p_mel >= 0.20)
    ig = (~ir) & (p_pre < 0.25) & (p_ben >= 0.75) & (ent <= 0.75)
    z[ir] = "red"
    z[ig] = "green"
    df_cal["zone_calc"] = z

    def _compute_slice(df_s: pd.DataFrame) -> dict:
        n = len(df_s)
        zc = df_s["zone_calc"]
        by_grp = {}
        for g in ["malignant", "precancer", "benign"]:
            sub = df_s[df_s["true_triage"] == g]
            ng = len(sub)
            r_c = int((sub["zone_calc"] == "red").sum())
            y_c = int((sub["zone_calc"] == "yellow").sum())
            g_c = int((sub["zone_calc"] == "green").sum())
            by_grp[g] = {
                "n": ng,
                "red": r_c,
                "yellow": y_c,
                "green": g_c,
                "red_pct": round(100.0 * r_c / max(ng, 1), 2),
                "yellow_pct": round(100.0 * y_c / max(ng, 1), 2),
                "green_pct": round(100.0 * g_c / max(ng, 1), 2),
            }
        sub_mel = df_s[df_s["true_subtype"] == "mel"]
        nm = len(sub_mel)
        rm = int((sub_mel["zone_calc"] == "red").sum())
        ym = int((sub_mel["zone_calc"] == "yellow").sum())
        gm = int((sub_mel["zone_calc"] == "green").sum())
        by_grp["mel_only"] = {
            "n": nm,
            "red": rm,
            "yellow": ym,
            "green": gm,
            "red_pct": round(100.0 * rm / max(nm, 1), 2),
            "yellow_pct": round(100.0 * ym / max(nm, 1), 2),
            "green_pct": round(100.0 * gm / max(nm, 1), 2),
        }
        mal_df = df_s[df_s["true_triage"] == "malignant"]
        ben_df = df_s[df_s["true_triage"] == "benign"]
        red_df = df_s[df_s["zone_calc"] == "red"]
        grn_df = df_s[df_s["zone_calc"] == "green"]
        return {
            "n_samples": n,
            "zone_distribution_pct": {
                "red": round(100.0 * (zc == "red").mean(), 2),
                "yellow": round(100.0 * (zc == "yellow").mean(), 2),
                "green": round(100.0 * (zc == "green").mean(), 2),
            },
            "malignant_red_recall": round(float((mal_df["zone_calc"] == "red").mean()), 4),
            "melanoma_red_recall": round(float((sub_mel["zone_calc"] == "red").mean()), 4),
            "false_reassurance_rate_malignant_in_green": round(float((mal_df["zone_calc"] == "green").mean()), 4),
            "false_reassurance_rate_mel_in_green": round(float((sub_mel["zone_calc"] == "green").mean()), 4),
            "benign_not_red_specificity": round(float((ben_df["zone_calc"] != "red").mean()), 4),
            "red_zone_ppv_malignant": round(float((red_df["true_triage"] == "malignant").mean()), 4),
            "green_zone_npv_non_malignant": round(float((grn_df["true_triage"] != "malignant").mean()), 4),
            "by_true_group": by_grp,
        }

    tc_path = audit_dir / "triage_cost_metrics.json"
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    tc["full_dev_pool_6924"] = _compute_slice(df_cal)
    tc["clean_patient_id_pool_2180"] = _compute_slice(df_cal[df_cal["dataset"] != "isic_milk"])
    tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding="utf-8")

    ab_path = audit_dir / "no_milk_ablation_summary.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    df_clean = df_cal[df_cal["dataset"] != "isic_milk"].copy()
    ab["C_ensemble_clean"] = compute_oof_metrics(df_clean)
    ab_path.write_text(json.dumps(ab, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[OK] Synced triage_cost_metrics.json and no_milk_ablation_summary.json")


def patch_notebooks() -> None:
    """Add post-audit 5-fold / 3-backbone / Soft-Glasgow cells and refresh markdown descriptions."""
    # 1. 05b: Add final 3-backbone ensemble cache_320 vs raw comparison
    p05b = NB_DIR / "05b_cache320_vs_raw_verification.ipynb"
    nb05b = nbformat.read(p05b, as_version=4)
    if len(nb05b.cells) == 7:
        nb05b.cells.append(
            nbformat.v4.new_markdown_cell(
                "## 3. Проверка паритета `cache_320 vs data/raw/` на финальном продакшен-ансамбле из 3 моделей (`MF-5`)\n\n"
                "> **Методологический комментарий (`Phase 3 Re-Audit MF-5`):**\n"
                "> - Помимо одиночного бейзлайна `EfficientNet-B0`, мы проверили эквивалентность `data/cache_320/` и полноразмерных оригиналов `data/raw/` на **финальном продакшен-ансамбле из 3 архитектур (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`, `model.onnx`)** на валидационном срезе `Fold 0` (`n = 1 395`).\n"
                "> - Среднее абсолютное расхождение вероятностей между кэшем и оригиналами составляет всего **`mean_abs_prob_diff = 0.0033`** (`Triage ROC-AUC = 0.9765` vs `0.9761`)."
            )
        )
        nb05b.cells.append(
            nbformat.v4.new_code_cell(
                "# Загружаем результаты верификации финального ансамбля из 3 моделей (cache_320 vs data/raw/)\n"
                "ens_cache_raw = json.loads((ROOT / 'artifacts' / 'experiments' / 'final_ensemble_cache_vs_raw.json').read_text(encoding='utf-8'))\n"
                "df_ens_cr = pd.DataFrame([\n"
                "    {\n"
                "        'Режим чтения (n = 1 395)': 'Кэш data/cache_320/ (320×320, JPEG q=95)',\n"
                "        'sub_Macro_F1': ens_cache_raw['cache_320_sub_macro_f1'],\n"
                "        'mel_Recall': ens_cache_raw['cache_320_mel_recall'],\n"
                "        'Triage_ROC_AUC': ens_cache_raw['cache_320_triage_auc'],\n"
                "        'mean_abs_prob_diff (sub / tri)': f\"{ens_cache_raw['mean_abs_prob_diff_subtype']:.4f} / {ens_cache_raw['mean_abs_prob_diff_triage']:.4f}\",\n"
                "    },\n"
                "    {\n"
                "        'Режим чтения (n = 1 395)': 'Оригиналы data/raw/ (прямой прогон ONNX)',\n"
                "        'sub_Macro_F1': ens_cache_raw['raw_sub_macro_f1'],\n"
                "        'mel_Recall': ens_cache_raw['raw_mel_recall'],\n"
                "        'Triage_ROC_AUC': ens_cache_raw['raw_triage_auc'],\n"
                "        'mean_abs_prob_diff (sub / tri)': '0.0000 / 0.0000 (эталон)',\n"
                "    },\n"
                "])\n"
                "display(df_ens_cr)"
            )
        )
        nbformat.write(nb05b, p05b)

    # 2. 06c: Add 5-Fold End-to-End Linear vs MLP-256 comparison & include it in Forest Plot
    p06c = NB_DIR / "06c_linear_vs_mlp_head_comparison.ipynb"
    nb06c = nbformat.read(p06c, as_version=4)
    nb06c.cells[0].source = (
        "# 06c. Сравнение `Linear` и `MLP` классификаторов: 5-Fold End-to-End, `1920D` стекинг и `Cluster Bootstrap`\n\n"
        "> **Методологический комментарий (главный научный вывод по выбору архитектуры головы, `MF-1 5-Fold Upgrade`):**\n"
        "> - Эта тетрадка сводит воедино результаты сравнительной абляции **`Linear Head` против нелинейных `MLP`-голов со скрытыми слоями** на полных **5 фолдах (`n = 6 924`)** и даёт строгое математическое обоснование выбора линейных голов и `Soft Voting` в `DermaTriage v1.0`:\n"
        ">   1. **Когда скрытый слой `MLP` действительно помогает?** Только при замороженном бэкбоне (`FE`, `+2.34 п.п.`), когда признакам ImageNet не хватает нелинейной адаптации.\n"
        ">   2. **Полный `5-Fold End-to-End` в режиме `Full Fine-Tuning` (`n = 6 924`):** при полной разморозке `ConvNeXt-Tiny` по всем 5 фолдам `Linear Head` (`sub_Macro_F1 = 0.6648 ± 0.0241`) и `MLP-256 Head` (`0.6661 ± 0.0138`) статистически неразличимы (`Δ = +0.13 п.п.`, парный `Cluster Bootstrap 95% ДИ [-0.67; +0.94] п.п.`, **`p = 0.7460`**).\n"
        ">   3. **Почему над склеенным вектором `1920D` канонический `Soft Voting` и `H0 Linear` обыгрывают глубокие `MLP H1..H4` (`5-Fold OOF`)?** Скрытые слои над `1920D` увеличивают число параметров головы с `17.3 тыс.` до `0.49–2.10 млн`, вызывая переобучение, из-за чего `MLP H1..H4` статистически значимо уступают каноническому `Soft Voting` (`0.6580` против **`0.6898`**, разница **`-3.18 п.п.`**, `p < 0.001`)."
    )
    # Update Cell 4 of 06c to display 5-Fold End-to-End table and use 5-Fold bootstrap key
    nb06c.cells[4].source = nb06c.cells[4].source.replace(
        '("Full FT (Fold 0): MLP-256 − Linear\\n(p = 0.918, шум)", boots["e2e_convnext_full_ft_mlp256_minus_linear_fold0"]),',
        '("5-Fold E2E Full FT: MLP-256 − Linear\\n(p = 0.746, шум: +0.13 п.п.)", boots["e2e_convnext_full_ft_mlp256_minus_linear_5fold_all"]),',
    ).replace(
        "# Формируем единую сравнительную таблицу всех подходов на полном 5-Fold OOF (n = 6 924 и чистый срез patient_id n = 2 180)",
        "# Сначала выводим таблицу честного 5-Fold End-to-End сравнения ConvNeXt-Tiny Full FT (Linear vs MLP-256, n = 6 924)\n"
        "e2e5 = abl['end_to_end_convnext_full_ft_5fold']\n"
        "df_e2e5 = pd.DataFrame([\n"
        "    {'5-Fold End-to-End (ConvNeXt-Tiny Full FT)': 'Linear Head (768 -> 6/3)', **e2e5['linear_5fold_all'], 'clean_pid_sub_F1': e2e5['linear_5fold_clean_pid']['subtype_macro_f1']},\n"
        "    {'5-Fold End-to-End (ConvNeXt-Tiny Full FT)': 'MLP-256 Head (768 -> 256 -> 6/3)', **e2e5['mlp_256_5fold_all'], 'clean_pid_sub_F1': e2e5['mlp_256_5fold_clean_pid']['subtype_macro_f1']},\n"
        "])\n"
        "print('Полное 5-Fold End-to-End сравнение в режиме Full Fine-Tuning (n = 6 924, p = 0.7460):')\n"
        "display(df_e2e5[['5-Fold End-to-End (ConvNeXt-Tiny Full FT)', 'subtype_macro_f1', 'clean_pid_sub_F1', 'mel_recall', 'triage_macro_f1', 'triage_binary_roc_auc']])\n\n"
        "# Формируем единую сравнительную таблицу всех подходов на полном 5-Fold OOF (n = 6 924 и чистый срез patient_id n = 2 180)",
    )
    nbformat.write(nb06c, p06c)

    # 3. 06d: Update markdown commentary for 15-trial Bayesian Optuna & 5-Fold CV
    p06d = NB_DIR / "06d_optuna_and_5fold_single_models.ipynb"
    nb06d = nbformat.read(p06d, as_version=4)
    nb06d.cells[3].source = (
        "## 3. Этап 2.4b: Индивидуальный байесовский подбор гиперпараметров `Optuna` (15 полных триалов × 5 моделей, `Full FT`)\n\n"
        "> **Интерпретация результатов полной 15-триальной оптимизации (`TPESampler(n_startup_trials=5, multivariate=True)`, `CB-4`):**\n"
        "> - Для каждой из 5 архитектур выполнено **по 15 полных триалов без ранней остановки цикла на `PRUNED`-триалах** (`75` обучений бэкбонов суммарно: 5 стартовых квазислучайных триалов + 10 шагов многомерного байесовского `TPE`).\n"
        "> - Каждая архитектура нашла собственный оптимум шага обучения (`lr`), регуляризации (`weight_decay`, `dropout`), баланса триажа (`lambda_triage`) и функции потерь (`convnext_tiny: Trial #9 -> 0.7472`, `swin_tiny: Trial #7 -> 0.7338`, `dinov2_small: Trial #0 -> 0.7278`, `biomedclip: Trial #9 -> 0.7130`, `effnet_b0: Trial #10 -> 0.7081`)."
    )
    nb06d.cells[5].source = (
        "## 4. Этап 2.4c: Полная `5-Fold CV` всех 5 моделей с гиперпараметрами `Optuna` (`n = 6 924`)\n\n"
        "> **Итоговый рейтинг одиночных моделей (`5-Fold OOF`, `n = 6 924`):**\n"
        "> 1. **`convnext_tiny` (`Weighted CE`):** 1-е место по `sub_Macro_F1 = 0.6686`, `tri_Macro_F1 = 0.7950`, `Triage ROC-AUC = 0.9102`.\n"
        "> 2. **`swin_tiny` (`Weighted CE`):** 2-е место по `sub_Macro_F1 = 0.6634`, `tri_Macro_F1 = 0.7975`, `Triage ROC-AUC = 0.9114`.\n"
        "> 3. **`dinov2_small` (`Weighted CE`):** 3-е место по `sub_Macro_F1 = 0.6544`, `tri_Macro_F1 = 0.7905`, `Triage ROC-AUC = 0.9102`.\n"
        "> 4. **`effnet_b0` (`Weighted CE`):** `sub_Macro_F1 = 0.6305`, `Triage ROC-AUC = 0.8961`.\n"
        "> 5. **`biomedclip` (`Weighted CE`):** `sub_Macro_F1 = 0.6177`, `Triage ROC-AUC = 0.8938`."
    )
    nbformat.write(nb06d, p06d)

    # 4. 06e: Refresh markdown numbers for 25-combination Fusion winner
    p06e = NB_DIR / "06e_ensemble_fusion_and_cpu_latency.ipynb"
    nb06e = nbformat.read(p06e, as_version=4)
    nb06e.cells[0].source = (
        "# 06e. Матрица ансамблирования (`Fusion`: 25 комбинаций) и баланс «Качество vs Скорость CPU»\n\n"
        "> **Методологический комментарий (назначение тетрадки):**\n"
        "> - Здесь представлен **Этап 2.5 — полный перебор всех 25 комбинаций `Soft Voting`** на `5-Fold OOF` (`n = 6 924`): `5` одиночных моделей, все `10` пар и все `10` троек.\n"
        "> - Выбор финального ансамбля **`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`** (`sub_Macro_F1 = 0.6898` на всём пуле / **`0.7353`** на чистом `patient_id` пуле, `+9.93 п.п.` к `Baseline`, `Triage ROC-AUC = 0.9216` / **`0.9305`**) обоснован по диаграмме Парето: максимальное качество при соблюдении продакшен-бюджета задержки на CPU (`106.05 мс ≤ 250 мс`)."
    )
    nbformat.write(nb06e, p06e)

    # 5. 07a: Update calibration markdown and add Vladimir's Soft Glasgow Logit Shift table & curve
    p07a = NB_DIR / "07a_temperature_scaling_and_thresholds.ipynb"
    nb07a = nbformat.read(p07a, as_version=4)
    nb07a.cells[0].source = (
        "# 07a. Калибровка вероятностей (`Temperature Scaling`), подбор порогов триажа и `Soft Glasgow Logit Shift`\n\n"
        "> **Методологический комментарий (назначение тетрадки):**\n"
        "> - Тетрадка посвящена **калибровке выходных вероятностей ансамбля-победителя** (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`) и **математическому выбору порогов клинического триажа (`Red / Yellow / Green`)** строго на `Dev Pool OOF` (`n = 6 924`):\n"
        ">   1. Диаграммы надёжности (`Reliability Diagrams`) до и после out-of-fold `Temperature Scaling` (`T_sub = 0.8262 ± 0.0329`, `T_tri = 0.8583 ± 0.0445`), снижение ошибки калибровки `ECE` в 5–7 раз (`0.0725 → 0.0096` и `0.0504 → 0.0103`).\n"
        ">   2. Таблица и кривые чувствительности/специфичности при переборе порога $\\tau_{\\text{mal}}$ (`0.15..0.60`) и анализ устойчивости к сдвигу превалентности (`Prior Shift 1%..20%`).\n"
        ">   3. Проверка **гипотезы ментора Владимира (`Soft Glasgow Logit Shift`)**: непрерывное добавление баллов опросника Глазго к логиту злокачественного триажа до `Softmax` ($\\tilde{z}_{\\text{red}} = z_{\\text{red}} + \\alpha \\cdot G$)."
    )
    if len(nb07a.cells) == 8:
        nb07a.cells.append(
            nbformat.v4.new_markdown_cell(
                "## 6. Проверка идеи ментора Владимира: непрерывный сдвиг логитов Классификатора 2 опросником Глазго (`Soft Glasgow Logit Shift`)\n\n"
                "> **Как именно опросник Глазго влияет на вес второго классификатора (`Классификатор 2: Триаж`):**\n"
                "> 1. После свёрточных и трансформерных бэкбонов (`ConvNeXt + Swin + DINOv2`) второй линейный классификатор (`triage_head`) вычисляет 3 сырых логита триажа: $z_{\\text{tri}} = (z_{\\text{green}}, z_{\\text{yellow}}, z_{\\text{red}})$.\n"
                "> 2. **До финального `Softmax`** балл опросника Глазго $G \\in \\{0, \\dots, 9\\}$ добавляется с весом $\\alpha = 0.45$ напрямую к логиту злокачественного риска:\n"
                ">    $$\\tilde{z}_{\\text{red}} = z_{\\text{red}} + \\alpha \\cdot G, \\qquad \\tilde{z}_{\\text{yellow}} = z_{\\text{yellow}} + 0.35\\,\\alpha \\cdot \\mathbb{I}[G \\ge 1]$$\n"
                ">    *(Математически это эквивалентно подаче балла Глазго $G$ как дополнительного признака во второй линейный классификатор перед `Softmax`).*\n"
                "> 3. **Затем применяется `Softmax`**, преобразующий сдвинутые логиты $\\tilde{z}_{\\text{tri}}$ в апостериорные вероятности триажа $\\tilde{P}(\\text{triage} \\mid \\text{фото}, G)$."
            )
        )
        nb07a.cells.append(
            nbformat.v4.new_code_cell(
                "# Загружаем результаты проверки гипотезы ментора Владимира (Soft Glasgow Logit Shift) из stage2_6_calibration_and_thresholds.json\n"
                "df_vlad = pd.DataFrame(s26['vladimir_soft_glasgow_logit_shift'])\n"
                "display(df_vlad)\n\n"
                "# Строим график роста чувствительности к меланоме и снижения False-Reassurance по мере роста балла Глазго G = 0..5\n"
                "fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.3))\n"
                "axes[0].plot(df_vlad['glasgow_score'], df_vlad['melanoma_red_recall_full_pool']*100, '-o', color='#dc2626', lw=2.2, label='Melanoma Red Recall (весь пул, %)')\n"
                "axes[0].plot(df_vlad['glasgow_score'], df_vlad['melanoma_red_recall_clean_pid']*100, '-s', color='#16a34a', lw=2.2, label='Melanoma Red Recall (patient_id пул, %)')\n"
                "axes[0].set_title('Рост чувствительности к меланоме при Soft Glasgow Shift (α=0.45)')\n"
                "axes[0].set_xlabel('Балл опросника Глазго (G)')\n"
                "axes[0].set_ylabel('Чувствительность Red Zone (%)')\n"
                "axes[0].legend()\n"
                "axes[0].grid(alpha=0.3)\n\n"
                "axes[1].plot(df_vlad['glasgow_score'], df_vlad['melanoma_green_frr_full_pool']*100, '-o', color='#f59e0b', lw=2.2, label='False-Reassurance mel→Green (весь пул, %)')\n"
                "axes[1].plot(df_vlad['glasgow_score'], df_vlad['melanoma_green_frr_clean_pid']*100, '-s', color='#2563eb', lw=2.2, label='False-Reassurance mel→Green (patient_id пул, %)')\n"
                "axes[1].set_title('Снижение пропуска меланом в Зелёную зону (Soft Glasgow Shift)')\n"
                "axes[1].set_xlabel('Балл опросника Глазго (G)')\n"
                "axes[1].set_ylabel('Доля mel в Зелёной зоне (%)')\n"
                "axes[1].legend()\n"
                "axes[1].grid(alpha=0.3)\n"
                "plt.tight_layout()\n"
                "plt.show()"
            )
        )
    nbformat.write(nb07a, p07a)

    # 6. 07c: Add 5-Fold Single-Basis Summary Table across all n = 6,924 images
    p07c = NB_DIR / "07c_embedding_space_and_clustering_audit.ipynb"
    nb07c = nbformat.read(p07c, as_version=4)
    if "five_fold_summary" not in nb07c.cells[1].source:
        nb07c.cells[1].source += (
            "\n\n# Выводим сводную таблицу 5-фолдового аудита по всем n = 6 924 снимкам (внутри каждого фолда в едином базисе)\n"
            "if 'five_fold_summary' in summary:\n"
            "    print('\\n=== Сводка 5-Fold Single-Basis Audit (все 5 фолдов, n = 6 924) ===')\n"
            "    display(pd.DataFrame([summary['five_fold_summary']]))\n"
        )
        nbformat.write(nb07c, p07c)

    # 7. 08a: Display 100% Dev Pool training provenance in manifest table
    p08a = NB_DIR / "08a_onnx_export_knn_and_triage_demo.ipynb"
    nb08a = nbformat.read(p08a, as_version=4)
    nb08a.cells[3].source = nb08a.cells[3].source.replace(
        "manifest['selected_folds']",
        "manifest.get('training_epochs_per_backbone', 'full_dev_pool_100pct')",
    )
    nbformat.write(nb08a, p08a)
    print("[OK] Patched markdown and new 5-fold / Soft-Glasgow cells in notebooks")


def execute_notebooks() -> None:
    """Re-execute notebooks 08a..08b in-place so all outputs match the new JSON/CSV/ONNX artifacts."""
    targets = [
        "08a_onnx_export_knn_and_triage_demo.ipynb",
        "08b_visual_gallery_and_error_cases.ipynb",
    ]
    for name in targets:
        nb_path = NB_DIR / name
        print(f"[EXEC] Running {name} ...")
        nb = nbformat.read(nb_path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(NB_DIR)}},
        )
        client.execute()
        nbformat.write(nb, nb_path)
        print(f"[DONE] {name} executed and saved.")


if __name__ == "__main__":
    refresh_triage_cost_and_no_milk()
    patch_notebooks()
    execute_notebooks()
