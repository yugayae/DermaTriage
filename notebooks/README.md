# DermaTriage (v1.0) — Jupyter Notebooks (Доказательная база и отчётность)

Эта папка содержит воспроизводимые Jupyter-тетрадки проекта **DermaTriage (v1.0)** для анализа данных, проверки гипотез и фиксации результатов экспериментов (`Phase 1–3`).

## Соглашение по именованию и правилам
1. **Тематическое разделение (`одна тетрадка = один эксперимент`):** каждая тетрадка посвящена строго одной теме и названа так, чтобы при открытии сразу было понятно её содержимое.
2. **Отсутствие «кода-спагетти» и относительные пути:** вся тяжёлая логика моделей, обучения и метрик вынесена в документированные модули пакета [`../ml/`](../ml/), а в тетрадках используются только относительные пути (`Path("..").resolve()`).
3. **Изоляция тестовых выборок (`Phase 4`):** `Internal Test (367)` и внешний тест `Stanford DDI (656)` не используются для подбора моделей, температур или порогов до финального слепого прогона.

---

## Реестр тетрадок

### Блок 1 (`Phase 1`): EDA, аудит источников, очистка и сплиты без утечки пациентов
- [`01_eda_datasets.ipynb`](./01_eda_datasets.ipynb) — Первичный EDA 4 стартовых датасетов (`PAD-UFES-20`, `ISIC Clinical`, `MED-NODE`, `Stanford DDI` — `4 423` снимка).
- [`02_eda_candidate_datasets.ipynb`](./02_eda_candidate_datasets.ipynb) — Аудит открытых датасетов-кандидатов по метаданным (`ISIC clinical: close-up`, `Fitzpatrick17k`, `Google SCIN`).
- [`03_eda_full_v2_pool.ipynb`](./03_eda_full_v2_pool.ipynb) — Промежуточный EDA расширенной физической базы (`9 762` снимка) и визуальное выявление водяного знака `SFS` в `Fitzpatrick17k`.
- [`04_data_cleaning_and_splits.ipynb`](./04_data_cleaning_and_splits.ipynb) — Полный EDA очищенной базы (`7 291` рабочий снимок + `656` `Stanford DDI`), анализ дисбаланса классов, гистограммы признаков и стратифицированное разбиение `StratifiedGroupKFold` по `patient_id` (`0%` утечки пациентов).

### Блок 2 (`Phase 2.2–2.3`): Официальный `Baseline`, проверка кэша и абляция функций потерь
- [`05a_baseline_effnet_b0.ipynb`](./05a_baseline_effnet_b0.ipynb) — Официальный `Baseline` (`exp01`, `EfficientNet-B0`, `Cross-Entropy + basic`, `5-Fold OOF`: кривые обучения, метрики и матрицы ошибок).
- [`05b_cache320_vs_raw_verification.ipynb`](./05b_cache320_vs_raw_verification.ipynb) — Независимая проверка честности кэша `data/cache_320/` (`320×320`) против полноразмерных оригиналов `data/raw/`.
- [`05c_loss_and_augmentation_ablation.ipynb`](./05c_loss_and_augmentation_ablation.ipynb) — Абляция функций потерь (`CE` vs `Weighted CE` vs `Focal Loss`) и аугментаций (`basic` vs `strong`, эксперименты `exp01`–`exp04`).

### Блок 3 (`Phase 2.4–2.5`): Турнир бэкбонов, `Linear vs MLP` классификаторы, `Optuna` и `Fusion`
- [`06a_backbone_regimes_linear_head.ipynb`](./06a_backbone_regimes_linear_head.ipynb) — Турнир 5 архитектур (`EfficientNet-B0`, `ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2-Small`, `BiomedCLIP`) и 3 режимов разморозки (`FE`, `Partial FT`, `Full FT`) с линейной головой (`15` прогонов).
- [`06b_mlp_head_experiments.ipynb`](./06b_mlp_head_experiments.ipynb) — Эксперименты с нелинейными `MLP`-классификаторами со скрытыми слоями (`LayerNorm + GELU + Dropout`): в режимах `FE / Partial FT / Full FT` на `ConvNeXt-Tiny` и архитектуры `H1..H4` над объединённым вектором `1920D`.
- [`06c_linear_vs_mlp_head_comparison.ipynb`](./06c_linear_vs_mlp_head_comparison.ipynb) — Сравнение `Linear` и `MLP` классификаторов: анализ эффекта в `FE / Partial FT / Full FT`, кривые переобучения (`Overfitting Gap = Val Loss − Train Loss`) и парный `Cluster Bootstrap` по `patient_id`.
- [`06d_optuna_and_5fold_single_models.ipynb`](./06d_optuna_and_5fold_single_models.ipynb) — Индивидуальный подбор гиперпараметров `Optuna` и полный `5-Fold CV` всех 5 одиночных моделей (`n = 6 924`).
- [`06e_ensemble_fusion_and_cpu_latency.ipynb`](./06e_ensemble_fusion_and_cpu_latency.ipynb) — Матрица ансамблирования (`Fusion`: `25` комбинаций — 5 одиночных + 10 пар + 10 троек) и Парето-фронт «Качество vs Скорость CPU (`≤ 250 мс`)».

### Блок 4 (`Phase 2.6`): Калибровка вероятностей, пороги триажа, статистический и геометрический аудит
- [`07a_temperature_scaling_and_thresholds.ipynb`](./07a_temperature_scaling_and_thresholds.ipynb) — Калибровка вероятностей (`Temperature Scaling`, диаграммы надёжности `Reliability Diagrams`, `ECE`), подбор порогов триажа и рабочая кривая (`Operating Curve`).
- [`07b_statistical_and_domain_audit.ipynb`](./07b_statistical_and_domain_audit.ipynb) — Доменный и статистический аудит: `Domain Classifier Probe`, абляция `NO-MILK`, парный `Cluster Bootstrap` по `1 378` пациентам и анализ «цены триажа» (`False-Reassurance Rate`).
- [`07c_embedding_space_and_clustering_audit.ipynb`](./07c_embedding_space_and_clustering_audit.ipynb) — Read-only аудит геометрии пространства эмбеддингов `1920D` (`Dev Pool Fold 0`, `n = 1 395`): `PCA` (накопленная дисперсия и эффективная размерность), честный out-of-sample `LDA`, нелинейные проекции `t-SNE` и `UMAP` (по 6 подтипам и 4 источникам), неконтролируемая кластеризация `K-Means` с метриками `ARI`, `NMI`, `Silhouette Score` и анализ центроидов пропущенных меланом.

### Блок 5 (`Phase 3` & Оригинальный вклад): Продакшен-экспорт `ONNX`, `k-NN`, двухступенчатый Патч-Локализатор (`Auto-Crop`) и детектор аномалий
- [`08a_onnx_export_knn_and_triage_demo.ipynb`](./08a_onnx_export_knn_and_triage_demo.ipynb) — Обучение финальной тройки на `100% Dev Pool` (`CB-1`), проверка паритета `PyTorch ↔ ONNX` (`max_abs_diff = 1e-6`), CPU-бенчмарк, аудит `0` утечек в `knn_index.npz` (`2 033` фото), поиск `Top-3 k-NN` и 5 сценариев детерминированного триажа со шкалой Глазго (`NICE NG12`).
- [`08b_visual_gallery_and_error_cases.ipynb`](./08b_visual_gallery_and_error_cases.ipynb) — Визуальная витрина (`Dev Pool` OOF): примеры всех 6 классов, 3 зон триажа, пропущенных меланом (`False-Reassurance`), ложных тревог (`False Positives`), путаницы подтипов (`scc → bcc`, `mel → nev`), 4 пар почти-дубликатов `ISIC MILK` и тепловых карт внимания (`Grad-CAM + DINOv2 16×16 Patch Attention`).
- [`08c_patch_localization_and_anomaly_autocrop.ipynb`](./08c_patch_localization_and_anomaly_autocrop.ipynb) — **Оригинальный научный вклад:** двухступенчатый Патч-Локализатор (`k-Center Greedy Coreset 1%..25% × Разрешение 224/320/448` + `DINOv2` + `CIE L*a*b*` и угол тона кожи `ITA°`) с автоматическим вырезанием макро-кропа с отступом (`Threshold + Padding Auto-Crop`) напрямую из полноразмерных оригиналов `data/raw/` (начиная с `ISIC_5009385.jpg` `3264×2448`), стресс-тест удаления камеры (`1.0× → 2.0× → 3.0× → 4.0×`), тест `Leave-One-Type-Out`, детекция незнакомых кожных болезней на `1 220` реальных снимках `ISIC Clinical (unmapped)`, `95%` конформные множества (`Conformal Prediction Sets`) и мягкий сдвиг логитов по шкале Глазго.
