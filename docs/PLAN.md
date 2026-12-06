# DermaTriage (v1.0): План разработки и протокол доказательности

**Дата утверждения:** 2026-11-21  
**Версия проекта:** `v1.0` (первая версия системы)

---

## 1. Правила ведения экспериментов и продакшена
1. Каждый эксперимент обязан сохранять на диск: конфиг, сид(ы), веса (`.pt`/`.onnx`) и пообъектные предсказания (`predictions.csv` на `Val` и `Test`).
2. Никаких ручных таблиц и пересчётов без первичных CSV-артефактов.
3. В продакшен-API попадает **ровно та модель**, которая прошла `Internal Test` и `External Test`.

---

## 2. Данные и протокол разбиения (Zero Leakage)

### 2.1. Отобранные датасеты в `data/raw/`
1. **`PAD-UFES-20`** (`2 298` снимков, `CC BY 4.0`) — 1 373 пациента; смартфоны; `ack`: 730, `bcc`: 845, `nev`: 244, `sek`: 235, `scc`: 192, `mel`: 52.
2. **`ISIC Clinical Close-up`** (`79` целевых снимков, `CC-0`/`CC-BY`) — `bcc`: 29, `mel`: 20, `nev`: 15, `scc`: 15 с `patient_id`.
3. **`MED-NODE`** (`170` снимков, `research_ok`) — 170 пациентов; `mel`: 70, `nev`: 100.
4. **`ISIC MILK`** (`4 744` снимка, `CC-BY-NC`) — только 6 классов (`bcc`: 2 522, `nev`: 755, `scc`: 491, `mel`: 450, `sek`: 403, `ack`: 123); без `patient_id`, используется строго в `Dev Pool`.
5. **`Stanford DDI`** (`656` снимков, `CC BY-NC 4.0`) — 171 злокачественное (в т.ч. **21 меланома**), 481 доброкачественное, 4 предрака; фототипы кожи FST I–VI.

### 2.2. Схема сплитов
1. **`Internal Test` (`367` снимков, ~15% пациентов из `PAD-UFES-20 + ISIC Clinical + MED-NODE`):** выделен через `StratifiedGroupKFold` строго по `patient_id` (0% утечки).
2. **`Dev Pool` (`6 924` снимка):** оставшиеся 85% пациентов + `ISIC MILK`, размечены на 5 фолдов `StratifiedGroupKFold` для подбора модели, лосса, аугментаций и порогов.
3. **`External Test` (`656` снимков `Stanford DDI`):** полностью заблокирован до финальной оценки (1 прогон в конце с расчётом 95% ДИ и разбивкой по фототипам `FST I–II`, `III–IV`, `V–VI`).

---

## 3. Архитектура системы (Гибридный подход)
1. **Визуальная Multi-Task нейросеть (`ONNX Runtime` на CPU):**
   - **Классификатор 1 (6 подтипов):** `bcc`, `scc`, `ack`, `sek`, `mel`, `nev`.
   - **Классификатор 2 (3 зоны триажа):** `Malignant` (`mel`, `bcc`, `scc`), `Precancer` (`ack`), `Benign` (`nev`, `sek`).
   - **Выход `embedding`:** L2-нормализованный вектор для поиска **3 похожих случаев** (`k-NN`).
2. **Модуль клинических правил (Шкала Глазго, NICE NG12):**
   - Независимая оценка динамики и симптомов (рост, изменение формы/цвета, кровоточивость, зуд; порог $\ge 3$ балла).
   - Объединение с `Классификатором 2` через детерминированную матрицу решений (`Красная / Жёлтая / Зелёная` зона) без подмешивания синтетических анкет в веса нейросети.
3. **PDF-памятка (`Zero Anchoring`)** для очного визита к врачу.

---

## 4. Детальная разбивка Phase 2 (Обучение моделей и подбор гиперпараметров)

| Этап | Название | Содержание и артефакты |
|---|---|---|
| **2.1** | **Инфраструктура обучения (`ml/`)** | Единый Multi-Task пайплайн (`Классификатор 1: 6 подтипов` + `Классификатор 2: 3 зоны` + `L2-embedding`), AMP на RTX 3060, автосохранение `config.json`, весов `.pt`, `oof_predictions.csv`, `oof_embeddings.npz` и `metrics.json` (включая разбивку по источникам). Smoke-тест (1 эпоха). |
| **2.2** | **Официальный `Baseline`** | `EfficientNet-B0` (`Fine-Tuning`, `Cross-Entropy`, базовые аугментации) на `5-Fold CV`. Тетрадки `notebooks/05a_baseline_effnet_b0.ipynb` и `notebooks/05b_cache320_vs_raw_verification.ipynb`. |
| **2.3** | **Абляция лоссов и аугментаций** | Сравнение `Cross-Entropy` vs `Weighted CE` vs `Focal Loss` + базовые vs усиленные аугментации на `Baseline`. Тетрадка `notebooks/05c_loss_and_augmentation_ablation.ipynb`. |
| **2.4a** | **Скрининг `5 бэкбонов × 3 режима` и абляция `Linear vs MLP`** | Сравнение `FE` vs `Partial FT` vs `Full FT` для 5 моделей (15 прогонов, `notebooks/06a_backbone_regimes_linear_head.ipynb`) + контролируемая абляция `Linear Head` против нелинейных `MLP`-голов со скрытыми слоями (`notebooks/06b_mlp_head_experiments.ipynb`, `notebooks/06c_linear_vs_mlp_head_comparison.ipynb`). |
| **2.4b** | **`Optuna` для всех 5 бэкбонов** | Индивидуальный подбор гиперпараметров (`lr`, `backbone_lr_mult`, `weight_decay`, `dropout`, `loss_type`, `lambda_triage`) для всех 5 моделей (`Full FT`, до 15 триалов, `enqueue_trial`, `MedianPruner`). |
| **2.4c** | **`5-Fold CV` с лучшими гиперпараметрами** | Полный прогон всех 5 моделей на `5-Fold CV` с найденными `Optuna` параметрами + сохранение `oof_embeddings.npz` (`notebooks/06d_optuna_and_5fold_single_models.ipynb`). |
| **2.5** | **Теория Fusion (10 пар + 10 троек)** | Проверка всех $C_5^2 = 10$ пар и $C_5^3 = 10$ троек по `5-Fold OOF` + замер CPU-скорости → выбор финального победителя `v1.0` (`notebooks/06e_ensemble_fusion_and_cpu_latency.ipynb`). |
| **2.6** | **Калибровка, пороги и статистический/геометрический аудит** | `Temperature Scaling` (`ECE`), выбор и заморозка порогов триажа (`notebooks/07a_temperature_scaling_and_thresholds.ipynb`), `Domain Classifier Probe`, абляция `NO-MILK` и парный `Cluster Bootstrap` (`notebooks/07b_statistical_and_domain_audit.ipynb`), а также read-only аудит `1920D`-эмбеддингов (`PCA`, `LDA`, `t-SNE`, `UMAP`, `K-Means` `ARI/NMI/Silhouette` в `notebooks/07c_embedding_space_and_clustering_audit.ipynb`). |

### 4.1. Инженерная оптимизация ввода-вывода (`data/cache_320/`)
На первом smoke-тесте Этапа 2.1 (`efficientnet_b0`, `Fold 0`, `num_workers=0`) 1 эпоха заняла `198.6 сек` из-за повторного декодирования тяжёлых оригиналов (`2000–3000 px`) со съёмного диска `F:\`. Для устранения узкого места CPU/I/O:
- Исходные снимки в `data/raw/` остаются **100% неизменными**.
- Скриптом `scripts/build_image_cache.py` однократно создаётся кэш уменьшенных копий **`320×320`** (`LANCZOS`, `JPEG quality=95`) для `Dev Pool` в `data/cache_320/` (исключён из git) + включается многопоточная загрузка (`num_workers=4`, `persistent_workers=True`).
- Запас `320×320` над входом моделей `224×224` (~43% по каждой стороне) сохраняет качество при `RandomResizedCrop` и поворотах.
- Финальная оценка на `Internal Test` и `External Test (Stanford DDI)` (Phase 4), а также продакшен-инференс всегда работают **напрямую с оригиналами**.
