"""Evidence-based clinical anamnesis engine based on the Weighted Glasgow 7-Point Checklist (NICE NG12).

Provides:
1. Validated scoring for dermatological triage.
2. Bayesian prior adjustment for multi-modal fusion with computer vision predictions.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

RiskLevel = Literal["low", "moderate", "high"]
TriageTier = Literal["urgent_referral", "routine_consultation", "self_monitoring", "inconclusive_quality"]


class TriageDecision(BaseModel):
    """Clinical triage recommendation separating vision model probabilities from anamnesis."""

    tier: TriageTier
    triage_zone: Literal["red", "yellow", "green"] = "yellow"
    title_ru: str
    title_en: str
    title_ko: Optional[str] = None
    recommendation_ru: str
    recommendation_en: str
    recommendation_ko: Optional[str] = None
    rationale: list[str] = Field(default_factory=list)
    rationales_ru: list[str] = Field(default_factory=list)
    rationales_en: list[str] = Field(default_factory=list)
    rationales_ko: list[str] = Field(default_factory=list)
    referral_recommended: bool
    is_benign_observation: bool = False
    urgency_days: Optional[int] = None



class GlasgowChecklistInput(BaseModel):
    """Clinical questionnaire inputs based on NICE NG12 Glasgow 7-Point Checklist."""

    # Major Features (Weighted 2 points each)
    change_in_size: Optional[bool] = Field(
        default=None,
        description="Has the lesion recently grown or changed in size? (Major: 2 pts)"
    )
    irregular_shape: Optional[bool] = Field(
        default=None,
        description="Is the border or outline irregular / asymmetrical? (Major: 2 pts)"
    )
    irregular_color: Optional[bool] = Field(
        default=None,
        description="Is the color uneven, with patches of black, brown, white, or red? (Major: 2 pts)"
    )

    # Minor Features (Weighted 1 point each)
    diameter_ge_7mm: Optional[bool] = Field(
        default=None,
        description="Is the largest diameter 7 mm or larger (larger than a pencil eraser)? (Minor: 1 pt)"
    )
    inflammation: Optional[bool] = Field(
        default=None,
        description="Is there visible redness, swelling, or an inflammatory halo around the lesion? (Minor: 1 pt)"
    )
    oozing_or_bleeding: Optional[bool] = Field(
        default=None,
        description="Has the lesion bled, crusted, or had liquid discharge? (Minor: 1 pt)"
    )
    change_in_sensation: Optional[bool] = Field(
        default=None,
        description="Has there been itchiness, tingling, tenderness, or pain? (Minor: 1 pt)"
    )

    # Demographic context (De-confounded 7D clinical features)
    patient_age: Optional[int] = Field(
        default=None,
        ge=0,
        le=120,
        description="Approximate patient age in years"
    )
    patient_sex: Optional[str] = Field(
        default=None,
        description="Patient biological sex ('male', 'female', or None)"
    )
    anatom_site: Optional[str] = Field(
        default=None,
        description="Anatomical location ('head_neck', 'trunk', 'upper_extremity', 'lower_extremity', or None)"
    )


class GlasgowChecklistResult(BaseModel):
    """Evidence-based scoring result from Glasgow 7-Point Checklist assessment."""

    score: int = Field(..., ge=0, le=10, description="Total weighted Glasgow score (0 to 10)")
    major_score: int = Field(..., ge=0, le=6, description="Points from major features (2 pts each)")
    minor_score: int = Field(..., ge=0, le=4, description="Points from minor features (1 pt each)")
    is_high_risk: bool = Field(
        ...,
        description="True if score >= 3 (NICE referral threshold for suspected skin malignancy)"
    )
    risk_level: RiskLevel = Field(..., description="Categorized risk: 'low' (<2), 'moderate' (2), 'high' (>=3)")
    positive_features: list[str] = Field(default_factory=list, description="List of confirmed clinical features")
    clinical_note_ru: str
    clinical_note_en: str
    clinical_note_ko: Optional[str] = None


class AnamnesisEngine:
    """Computes Glasgow checklist scores and applies Bayesian fusion to vision model probabilities."""

    @staticmethod
    def evaluate_glasgow(anamnesis: GlasgowChecklistInput) -> GlasgowChecklistResult:
        """Compute the weighted Glasgow 7-point checklist score according to NICE NG12 guidelines."""
        major_score = 0
        minor_score = 0
        positive_features = []

        if anamnesis.change_in_size is True:
            major_score += 2
            positive_features.append("Изменение размера / динамика роста (+2)")
        if anamnesis.irregular_shape is True:
            major_score += 2
            positive_features.append("Неровный контур / асимметрия (+2)")
        if anamnesis.irregular_color is True:
            major_score += 2
            positive_features.append("Неоднородный цвет / пестрота окраски (+2)")

        if anamnesis.diameter_ge_7mm is True:
            minor_score += 1
            positive_features.append("Диаметр >= 7 мм (+1)")
        if anamnesis.inflammation is True:
            minor_score += 1
            positive_features.append("Воспаление / краснота вокруг (+1)")
        if anamnesis.oozing_or_bleeding is True:
            minor_score += 1
            positive_features.append("Кровоточивость / мокнутие / корочки (+1)")
        if anamnesis.change_in_sensation is True:
            minor_score += 1
            positive_features.append("Зуд / покалывание / болезненность (+1)")

        total_score = major_score + minor_score

        if total_score >= 3:
            risk_level: RiskLevel = "high"
            is_high = True
            note_ru = (
                f"Суммарный балл Глазго: {total_score} (порог риска >= 3). "
                "Выявлены клинические признаки, требующие очного осмотра врачом-дерматологом или онкологом."
            )
            note_en = (
                f"Total Glasgow score: {total_score} (NICE referral threshold >= 3). "
                "Clinical signs present warranting urgent face-to-face specialist dermatological assessment."
            )
            note_ko = (
                f"글래스고 점수: {total_score}점 (NICE NG12 의뢰 기준 >= 3점). "
                "전문의의 긴급 대면 진료가 필요한 임상적 징후가 확인되었습니다."
            )
        elif total_score == 2:
            risk_level = "moderate"
            is_high = False
            note_ru = (
                f"Суммарный балл Глазго: {total_score}. Умеренный уровень настороженности. "
                "Рекомендуется наблюдение за динамикой образования и плановая консультация врача."
            )
            note_en = (
                f"Total Glasgow score: {total_score}. Moderate clinical suspicion. "
                "Monitor for further evolution and schedule routine clinical review."
            )
            note_ko = (
                f"글래스고 점수: {total_score}점. 중간 수준의 주의가 필요합니다. "
                "병변 변화를 관찰하며 정기 진료를 권장합니다."
            )
        else:
            risk_level = "low"
            is_high = False
            note_ru = (
                f"Суммарный балл Глазго: {total_score} (ниже порога риска). "
                "Явных признаков злокачественной динамики по опроснику не отмечено. Сохраняйте плановое наблюдение."
            )
            note_en = (
                f"Total Glasgow score: {total_score} (below referral threshold). "
                "No immediate red flag evolution noted in questionnaire. Maintain routine skin observation."
            )
            note_ko = (
                f"글래스고 점수: {total_score}점 (기준치 미만). "
                "악성 의심 증상이 확인되지 않았습니다. 지속적으로 정기 관찰을 유지하세요."
            )

        return GlasgowChecklistResult(
            score=total_score,
            major_score=major_score,
            minor_score=minor_score,
            is_high_risk=is_high,
            risk_level=risk_level,
            positive_features=positive_features,
            clinical_note_ru=note_ru,
            clinical_note_en=note_en,
            clinical_note_ko=note_ko,
        )

    @classmethod
    def determine_triage(
        cls,
        image_probabilities: Dict[str, float],
        anamnesis: Optional[GlasgowChecklistInput] = None,
        is_blurry: bool = False,
        entropy: Optional[float] = None,
        thresholds: Optional[Dict[str, float]] = None,
        triage_probabilities: Optional[Dict[str, float]] = None,
    ) -> TriageDecision:
        """Evaluate clinical triage tier without multiplying probabilities.

        DermaTriage v1.0 decoupled matrix (when triage_probabilities from Classifier 2 are provided):
        - RED (urgent_referral): Glasgow >= 3 OR P_malignant >= 0.35 OR P_mel >= 0.20
        - YELLOW (routine_consultation): P_precancer >= 0.25 OR Glasgow 1-2 OR skipped questionnaire
          OR triage_entropy > 0.75 OR P_benign < 0.75
        - GREEN (self_monitoring): Strict conjunction (Glasgow == 0 AND questionnaire answered
          AND P_benign >= 0.75 AND triage_entropy <= 0.75)
        - INCONCLUSIVE_QUALITY: Blurry/OOD/unsuitable image

        Falls back to subtype-only thresholds when triage_probabilities is None for backward compatibility.
        """
        th = {
            "tau_malignant": 0.35,
            "tau_precancer": 0.25,
            "tau_benign": 0.75,
            "triage_entropy_limit": 0.75,
            "mel_threshold": 0.20,
            "scc_threshold": 0.30,
            "bcc_threshold": 0.35,
            "ack_threshold": 0.20,
            "entropy_limit": 1.35,
            "benign_confidence": 0.80,
        }
        if thresholds:
            th.update(thresholds)
            if "tau_referral_melanoma" in thresholds and "mel_threshold" not in thresholds:
                th["mel_threshold"] = thresholds["tau_referral_melanoma"]

        # 1. Anamnesis evaluation (NICE NG12 Glasgow 7-Point Checklist)
        # Evaluated BEFORE the quality gate so high clinical risk (Glasgow >= 3)
        # ALWAYS triggers unilateral escalation to Red Zone even on a blurry/OOD photo.
        glasgow_res = None
        is_skipped = True
        is_partial = False
        if anamnesis is not None:
            answer_fields = [
                anamnesis.change_in_size,
                anamnesis.irregular_shape,
                anamnesis.irregular_color,
                anamnesis.diameter_ge_7mm,
                anamnesis.inflammation,
                anamnesis.oozing_or_bleeding,
                anamnesis.change_in_sensation,
            ]
            has_any_answers = any(v is not None for v in answer_fields)
            all_seven_answered = all(v is not None for v in answer_fields)
            if has_any_answers:
                is_skipped = False
                is_partial = not all_seven_answered
                glasgow_res = cls.evaluate_glasgow(anamnesis)

        # 2. Quality / Blurry / OOD Gate (unless Glasgow >= 3 forces Red Zone escalation)
        if is_blurry:
            if glasgow_res and glasgow_res.is_high_risk:
                rat_ru = [
                    f"Шкала Глазго: {glasgow_res.score} баллов (критический порог NICE NG12 >= 3)",
                    "Низкое качество снимка — автоматическая оценка по фото не выполнена, эскалация по клиническим симптомам",
                ]
                rat_en = [
                    f"Glasgow checklist score: {glasgow_res.score} points (NICE NG12 threshold >= 3)",
                    "Low image quality — automated photo scoring skipped, escalated strictly on clinical symptoms",
                ]
                rat_ko = [
                    f"글래스고 체크리스트: {glasgow_res.score}점 (NICE NG12 고위험 기준 >= 3점)",
                    "이미지 품질 저하 — 사진 자동 평가는 생략되었으나 임상 증상에 따라 우선 진료를 권고합니다",
                ]
                return TriageDecision(
                    tier="urgent_referral",
                    triage_zone="red",
                    title_ru="🚨 Красная зона: рекомендована приоритетная очная консультация (по симптомам)",
                    title_en="🚨 Red zone: priority face-to-face consultation recommended (by symptoms)",
                    title_ko="🚨 적색 구역: 증상 기반 우선 대면 진료 권고",
                    recommendation_ru=(
                        "Несмотря на низкое качество фотографии, отмеченные в опроснике симптомы (шкала Глазго >= 3) "
                        "требуют приоритетного очного осмотра врачом-дерматологом или онкологом.\n\n"
                        "⚠️ Данный результат является алгоритмической маршрутизацией, а не медицинским диагнозом."
                    ),
                    recommendation_en=(
                        "Although the photo quality is insufficient for automated visual scoring, the reported symptoms "
                        "(Glasgow score >= 3) warrant a priority face-to-face consultation with a dermatologist or oncologist.\n\n"
                        "⚠️ This output is an automated triage routing, not a medical diagnosis."
                    ),
                    recommendation_ko=(
                        "사진 품질은 자동 분석에 부적합하지만 보고된 임상 증상(글래스고 점수 >= 3점)에 따라 "
                        "피부과 또는 종양내과 전문의의 우선 대면 진료를 권고합니다.\n\n"
                        "⚠️ 본 결과는 자동 분류 안내이며 의학적 진단이 아닙니다."
                    ),
                    rationale=rat_ru,
                    rationales_ru=rat_ru,
                    rationales_en=rat_en,
                    rationales_ko=rat_ko,
                    referral_recommended=True,
                    urgency_days=14,
                )

            rat_ru = ["Низкое качество снимка или изображение вне домена кожи (требуется пересъемка)"]
            rat_en = ["Low image quality or non-skin out-of-distribution input (retake required)"]
            rat_ko = ["이미지 품질 저하 또는 피부 병변 외 입력 (재촬영 필요)"]
            return TriageDecision(
                tier="inconclusive_quality",
                triage_zone="yellow",
                title_ru="Снимок не пригоден для точного анализа",
                title_en="Image unsuitable for definitive analysis",
                title_ko="정확한 분석에 부적합한 이미지 품질",
                recommendation_ru=(
                    "Качество снимка недостаточно для автоматической оценки. Пожалуйста, сделайте повторный "
                    "четкий макроснимок при хорошем освещении или обратитесь на очный приём к врачу."
                ),
                recommendation_en=(
                    "Image quality is insufficient for automated assessment. Please retake a clear, well-focused "
                    "macro photo in good lighting, or consult a doctor directly if concerned."
                ),
                recommendation_ko=(
                    "자동 평가를 수행하기에 이미지 품질이 부족합니다. 밝은 자연광 아래에서 초점을 맞추고 "
                    "다시 촬영하시거나 의사와 직접 상담하세요."
                ),
                rationale=rat_ru,
                rationales_ru=rat_ru,
                rationales_en=rat_en,
                rationales_ko=rat_ko,
                referral_recommended=False,
            )

        mel_p = image_probabilities.get("mel", 0.0)
        scc_p = image_probabilities.get("scc", 0.0)
        bcc_p = image_probabilities.get("bcc", 0.0)
        ack_p = image_probabilities.get("ack", 0.0)
        use_c2 = triage_probabilities is not None and len(triage_probabilities) > 0
        if use_c2:
            mal_p = float(triage_probabilities.get("malignant", 0.0))
            pre_p = float(triage_probabilities.get("precancer", 0.0))
            benign_p = float(triage_probabilities.get("benign", 0.0))
            ent_limit = th["triage_entropy_limit"]
            benign_thresh = th["tau_benign"]
        else:
            mal_p = 0.0
            pre_p = 0.0
            benign_p = image_probabilities.get("nev", 0.0) + image_probabilities.get("sek", 0.0)
            ent_limit = th["entropy_limit"]
            benign_thresh = th["benign_confidence"]

        # 3. URGENT REFERRAL check (RED ZONE)
        rat_ru = []
        rat_en = []
        rat_ko = []
        if glasgow_res and glasgow_res.is_high_risk:
            rat_ru.append(f"Шкала Глазго: {glasgow_res.score} баллов (критический порог NICE NG12 >= 3)")
            rat_en.append(f"Glasgow checklist score: {glasgow_res.score} points (NICE NG12 threshold >= 3)")
            rat_ko.append(f"글래스고 체크리스트: {glasgow_res.score}점 (NICE NG12 고위험 기준 >= 3점)")
        if use_c2 and mal_p >= th["tau_malignant"]:
            rat_ru.append(f"Модельная оценка риска злокачественной группы ({mal_p * 100:.1f}% >= {th['tau_malignant'] * 100:.0f}%)")
            rat_en.append(f"Model score for malignant triage group ({mal_p * 100:.1f}% >= {th['tau_malignant'] * 100:.0f}%)")
            rat_ko.append(f"악성 의심군 모델 평가 ({mal_p * 100:.1f}% >= {th['tau_malignant'] * 100:.0f}%)")
        if mel_p >= th["mel_threshold"]:
            rat_ru.append(f"Модельная оценка риска меланомы ({mel_p * 100:.1f}% >= {th['mel_threshold'] * 100:.0f}%)")
            rat_en.append(f"Model score for melanoma risk ({mel_p * 100:.1f}% >= {th['mel_threshold'] * 100:.0f}%)")
            rat_ko.append(f"악성 흑색종 위험 모델 평가 ({mel_p * 100:.1f}% >= {th['mel_threshold'] * 100:.0f}%)")
        if not use_c2 and scc_p >= th["scc_threshold"]:
            rat_ru.append(f"Модельная оценка риска плоскоклеточной карциномы ({scc_p * 100:.1f}%)")
            rat_en.append(f"Model score for squamous cell carcinoma ({scc_p * 100:.1f}%)")
            rat_ko.append(f"편평세포암종 의심 모델 평가 ({scc_p * 100:.1f}%)")

        if rat_ru:
            return TriageDecision(
                tier="urgent_referral",
                triage_zone="red",
                title_ru="🚨 Красная зона: рекомендована приоритетная очная консультация",
                title_en="🚨 Red zone: priority face-to-face consultation recommended",
                title_ko="🚨 적색 구역: 우선 대면 진료 권고",
                recommendation_ru=(
                    "Выявлены клинические или визуальные признаки повышенного риска. "
                    "Рекомендуем очно проконсультироваться с врачом-дерматологом или онкологом "
                    "с проведением дерматоскопии в приоритетном порядке.\n\n"
                    "⚠️ Данный результат является модельной оценкой, а не медицинским диагнозом."
                ),
                recommendation_en=(
                    "Clinical or visual high-risk indicators detected. We recommend a priority face-to-face "
                    "consultation with a certified dermatologist or oncologist for clinical dermoscopy.\n\n"
                    "⚠️ This output is an automated model score, not a medical diagnosis."
                ),
                recommendation_ko=(
                    "고위험 임상적 또는 영상적 징후가 감지되었습니다. 피부과 또는 종양내과 전문의의 "
                    "우선 대면 진찰 및 더모스코피 검사를 권고합니다.\n\n"
                    "⚠️ 본 결과는 모델 평가이며 의학적 진단이 아닙니다."
                ),
                rationale=rat_ru,
                rationales_ru=rat_ru,
                rationales_en=rat_en,
                rationales_ko=rat_ko,
                referral_recommended=True,
                urgency_days=14,
            )

        # 4. ROUTINE CONSULTATION check (YELLOW / GREY ZONE — includes precancer & uncertainty routing)
        routine_ru = []
        routine_en = []
        routine_ko = []
        if use_c2:
            if pre_p >= th["tau_precancer"]:
                routine_ru.append(f"Модельная оценка предраковой группы / ACK ({pre_p * 100:.1f}% >= {th['tau_precancer'] * 100:.0f}%)")
                routine_en.append(f"Model score for precancer group / ACK ({pre_p * 100:.1f}% >= {th['tau_precancer'] * 100:.0f}%)")
                routine_ko.append(f"전암병변군(ACK) 모델 평가 ({pre_p * 100:.1f}% >= {th['tau_precancer'] * 100:.0f}%)")
        else:
            if bcc_p >= th["bcc_threshold"]:
                routine_ru.append(f"Модельная оценка риска базальноклеточной карциномы ({bcc_p * 100:.1f}%)")
                routine_en.append(f"Model score for basal cell carcinoma ({bcc_p * 100:.1f}%)")
                routine_ko.append(f"기저세포암 의심 소견 ({bcc_p * 100:.1f}%)")
            if ack_p >= th["ack_threshold"]:
                routine_ru.append(f"Модельная оценка предракового актинического кератоза ({ack_p * 100:.1f}%)")
                routine_en.append(f"Model score for actinic keratosis ({ack_p * 100:.1f}%)")
                routine_ko.append(f"광선각화증(전암병변) 의심 소견 ({ack_p * 100:.1f}%)")

        if glasgow_res and glasgow_res.score in (1, 2):
            routine_ru.append(f"Шкала Глазго: {glasgow_res.score} балл(а) (единичные симптомы)")
            routine_en.append(f"Glasgow checklist: {glasgow_res.score} point(s) (isolated features)")
            routine_ko.append(f"글래스고 체크리스트: {glasgow_res.score}점 (단일 소견 관찰)")
        if is_skipped:
            routine_ru.append("Опросник анамнеза не заполнен")
            routine_en.append("Clinical anamnesis questionnaire was skipped")
            routine_ko.append("임상 문진 설문 건너뜀")
        elif is_partial:
            routine_ru.append("Опросник анамнеза заполнен частично (для Зеленой зоны требуются ответы на все 7 вопросов)")
            routine_en.append("Clinical anamnesis questionnaire partially completed (all 7 answers required for Green zone)")
            routine_ko.append("임상 문진 설문 일부만 응답됨 (녹색 구역 판정을 위해 7개 문항 전체 응답 필요)")
        if entropy is not None and entropy > ent_limit:
            routine_ru.append(f"Повышенная неопределенность модели (энтропия {entropy:.2f} > {ent_limit:.2f})")
            routine_en.append(f"Elevated model uncertainty (entropy {entropy:.2f} > {ent_limit:.2f})")
            routine_ko.append(f"예측 확률 분포의 불확실성 증가 (엔트로피 {entropy:.2f} > {ent_limit:.2f})")

        if routine_ru or benign_p < benign_thresh:
            if not routine_ru:
                routine_ru.append(f"Недостаточная уверенность модели в доброкачественной группе ({benign_p * 100:.1f}% < {benign_thresh * 100:.0f}%)")
                routine_en.append(f"Insufficient model confidence for benign group ({benign_p * 100:.1f}% < {benign_thresh * 100:.0f}%)")
                routine_ko.append(f"양성 병변군 판정을 위한 모델 신뢰도 부족 ({benign_p * 100:.1f}% < {benign_thresh * 100:.0f}%)")
            return TriageDecision(
                tier="routine_consultation",
                triage_zone="yellow",
                title_ru="🩺 Желтая зона: рекомендована плановая консультация дерматолога",
                title_en="🩺 Yellow zone: routine dermatologist consultation recommended",
                title_ko="🩺 황색 구역: 피부과 정기 대면 진료 권고",
                recommendation_ru=(
                    "Рекомендуется плановая очная консультация врача-дерматолога "
                    "для очной оценки новообразования.\n\n"
                    "⚠️ Данный результат является модельной оценкой, а не медицинским диагнозом."
                ),
                recommendation_en=(
                    "A routine clinical review by a certified dermatologist is recommended "
                    "for in-person evaluation of the lesion.\n\n"
                    "⚠️ This output is an automated model score, not a medical diagnosis."
                ),
                recommendation_ko=(
                    "병변의 정확한 평가를 위해 피부과 전문의와의 정기 대면 상담을 권장합니다.\n\n"
                    "⚠️ 본 결과는 모델 평가이며 의학적 진단이 아닙니다."
                ),
                rationale=routine_ru,
                rationales_ru=routine_ru,
                rationales_en=routine_en,
                rationales_ko=routine_ko,
                referral_recommended=False,
                urgency_days=30,
            )

        # 5. NO HIGH RISK DETECTED (GREEN ZONE — Strict conjunction only)
        green_ru = [
            "Опросник Глазго: 0 баллов (симптомы эволюции отсутствуют)",
            f"Высокая модельная оценка доброкачественной группы ({benign_p * 100:.1f}%)",
        ]
        green_en = [
            "Glasgow score: 0 points (no alarming evolutionary signs)",
            f"High model score for benign group ({benign_p * 100:.1f}%)",
        ]
        green_ko = [
            "글래스고 점수: 0점 (의심스러운 변화 징후 없음)",
            f"양성 병변군에 대한 높은 모델 평가 ({benign_p * 100:.1f}%)",
        ]
        return TriageDecision(
            tier="self_monitoring",
            triage_zone="green",
            title_ru="🔍 Зеленая зона: признаков высокого риска по фото не выявлено",
            title_en="🔍 Green zone: no immediate high-risk signs detected on photo",
            title_ko="🔍 녹색 구역: 사진상 고위험 징후 미발견",
            recommendation_ru=(
                "На данном снимке автоматическая модельная оценка не выявила признаков, требующих срочного визита.\n\n"
                "⚠️ ВНИМАНИЕ: Автоматический анализ фотографии со смартфона не является диагнозом, не исключает патологию "
                "и не заменяет очный осмотр врача-дерматолога. Обратитесь к врачу при появлении малейших изменений размера, формы или цвета."
            ),
            recommendation_en=(
                "Automated model analysis of this photo did not identify immediate red flags requiring urgent care.\n\n"
                "⚠️ CAUTION: Automated smartphone photo screening is not a diagnosis, does not rule out skin cancer, "
                "and never replaces clinical dermoscopy. Please see a dermatologist if the lesion changes in any way."
            ),
            recommendation_ko=(
                "자동 모델 분석 결과 긴급한 조치가 필요한 위험 징후는 발견되지 않았습니다.\n\n"
                "⚠️ 주의: 스마트폰 사진 자동 분석은 의학적 진단이 아니며 질환을 배제하지 못합니다. "
                "크기나 형태 변화 시 반드시 피부과를 방문하세요."
            ),
            rationale=green_ru,
            rationales_ru=green_ru,
            rationales_en=green_en,
            rationales_ko=green_ko,
            referral_recommended=False,
            is_benign_observation=True,
        )

    @staticmethod
    def apply_soft_glasgow_logit_shift(
        triage_probabilities: Dict[str, float],
        glasgow_score: int,
        alpha: float = 0.45,
    ) -> Dict[str, float]:
        """Apply continuous Softmax logit boost to P(malignant) proportional to Glasgow score.

        Implements the soft logit weighting formulation suggested during mentor review:
        given calibrated 3-zone probabilities (malignant, precancer, benign), converts them
        to log-odds (logits), shifts logit_malignant by +alpha * glasgow_score (and precancer
        by +0.25 * alpha * min(glasgow_score, 2)), and re-applies Softmax. Unilateral:
        when glasgow_score == 0, probabilities remain 100% unchanged.
        """
        import math

        p_mal = max(1e-7, float(triage_probabilities.get("malignant", 0.0)))
        p_pre = max(1e-7, float(triage_probabilities.get("precancer", 0.0)))
        p_ben = max(1e-7, float(triage_probabilities.get("benign", 0.0)))
        g = max(0, int(glasgow_score))
        if g == 0:
            total = p_mal + p_pre + p_ben
            return {
                "malignant": round(p_mal / total, 4),
                "precancer": round(p_pre / total, 4),
                "benign": round(p_ben / total, 4),
            }

        l_mal = math.log(p_mal) + float(alpha) * g
        l_pre = math.log(p_pre) + 0.25 * float(alpha) * min(g, 2)
        l_ben = math.log(p_ben)
        m_max = max(l_mal, l_pre, l_ben)
        e_mal = math.exp(l_mal - m_max)
        e_pre = math.exp(l_pre - m_max)
        e_ben = math.exp(l_ben - m_max)
        z = e_mal + e_pre + e_ben
        return {
            "malignant": round(e_mal / z, 4),
            "precancer": round(e_pre / z, 4),
            "benign": round(e_ben / z, 4),
        }

    @classmethod
    def apply_bayesian_fusion(
        cls,
        image_probabilities: Dict[str, float],
        anamnesis: Optional[GlasgowChecklistInput] = None,
    ) -> Dict[str, Any]:
        """Decoupled evaluation maintaining backward compatibility without multiplying probabilities."""
        triage = cls.determine_triage(image_probabilities, anamnesis)
        top_class = max(image_probabilities, key=image_probabilities.get)
        mel_risk = image_probabilities.get("mel", 0.0)
        checklist_res = cls.evaluate_glasgow(anamnesis) if anamnesis else None

        return {
            "fused_probabilities": image_probabilities,  # Pure calibrated probabilities without multiplier tampering!
            "top_class": top_class,
            "confidence": image_probabilities[top_class],
            "melanoma_risk_score": mel_risk,
            "referral_recommended": triage.referral_recommended,
            "checklist_evaluation": checklist_res.model_dump() if checklist_res else None,
            "triage": triage.model_dump(),
        }
