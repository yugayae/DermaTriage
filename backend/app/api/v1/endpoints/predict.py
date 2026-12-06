"""Inference prediction endpoint supporting dual-profile image classification and Glasgow anamnesis."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.database import get_db
from backend.app.db.models import PredictionAuditLog
from backend.app.schemas.predictions import (
    GlasgowAnamnesisRequest,
    PredictionResponse,
)
from backend.app.services.image_validator import validate_image_upload
from backend.app.services.model_registry import ModelRegistry
from ml.anamnesis.questionnaire import AnamnesisEngine
from ml.anomaly.patch_localizer import TwoStagePatchLocalizer, compute_personal_outlier_scores
from ml.inference.capture_advisor import AdaptiveCaptureAdvisor

logger = logging.getLogger("dermatriage.predict")
router = APIRouter()

_LOCALIZER: Optional[TwoStagePatchLocalizer] = None


def _get_localizer() -> TwoStagePatchLocalizer:
    """Lazy singleton for the Two-Stage Patch-Anomaly Localizer (Auto-ROI)."""
    global _LOCALIZER
    if _LOCALIZER is None:
        _LOCALIZER = TwoStagePatchLocalizer(
            scan_resolution=320,
            patch_size=14,
            padding_ratio=0.25,
        )
    return _LOCALIZER


def _compute_client_hash(client_ip: str, user_header: Optional[str] = None) -> str:
    """Compute anonymous HMAC-SHA256 salted hash of the requesting client."""
    raw_identifier = str(user_header or client_ip)
    return hmac.new(
        settings.TELEMETRY_SALT.encode("utf-8"),
        raw_identifier.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:32]


def _parse_anamnesis(
    anamnesis_json: Optional[str],
    change_in_size: Optional[bool],
    irregular_shape: Optional[bool],
    irregular_color: Optional[bool],
    diameter_ge_7mm: Optional[bool],
    inflammation: Optional[bool],
    oozing_or_bleeding: Optional[bool],
    change_in_sensation: Optional[bool],
    patient_age: Optional[int],
    patient_sex: Optional[str] = None,
    anatom_site: Optional[str] = None,
) -> Optional[GlasgowAnamnesisRequest]:
    """Parse Glasgow checklist from JSON string or explicit form arguments."""
    if anamnesis_json:
        try:
            data = json.loads(anamnesis_json)
            return GlasgowAnamnesisRequest(**data)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid JSON in 'anamnesis': {str(exc)}",
            ) from exc

    # Check if any explicit form boolean/age/demographic is set
    has_any = any(
        x is not None
        for x in [
            change_in_size,
            irregular_shape,
            irregular_color,
            diameter_ge_7mm,
            inflammation,
            oozing_or_bleeding,
            change_in_sensation,
            patient_age,
            patient_sex,
            anatom_site,
        ]
    )
    if has_any:
        return GlasgowAnamnesisRequest(
            change_in_size=change_in_size,
            irregular_shape=irregular_shape,
            irregular_color=irregular_color,
            diameter_ge_7mm=diameter_ge_7mm,
            inflammation=inflammation,
            oozing_or_bleeding=oozing_or_bleeding,
            change_in_sensation=change_in_sensation,
            patient_age=patient_age,
            patient_sex=patient_sex,
            anatom_site=anatom_site,
        )

    return None


@router.post("/predictions", response_model=PredictionResponse, tags=["Inference"])
async def predict_image(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, PNG, or WebP, up to 15MB)"),
    profile: str = Form("smartphone_clinical", description="Classification profile identifier"),
    anamnesis: Optional[str] = Form(None, description="Optional JSON string of Glasgow 7-Point Checklist"),
    change_in_size: Optional[bool] = Form(None, description="Major: recent growth or change in size"),
    irregular_shape: Optional[bool] = Form(None, description="Major: irregular border / asymmetrical outline"),
    irregular_color: Optional[bool] = Form(None, description="Major: uneven colour / multiple shades"),
    diameter_ge_7mm: Optional[bool] = Form(None, description="Minor: largest diameter >= 7 mm"),
    inflammation: Optional[bool] = Form(None, description="Minor: visible redness or inflammatory halo"),
    oozing_or_bleeding: Optional[bool] = Form(None, description="Minor: oozing, bleeding, or crusting"),
    change_in_sensation: Optional[bool] = Form(None, description="Minor: itch, pain, or altered sensation"),
    patient_age: Optional[int] = Form(None, ge=0, le=120, description="Approximate patient age"),
    patient_sex: Optional[str] = Form(None, description="Patient biological sex (male/female)"),
    anatom_site: Optional[str] = Form(None, description="Anatomical lesion site"),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Analyze skin lesion image with calibrated neural network and evidence-based anamnesis."""
    t0 = time.time()
    request_id = str(uuid.uuid4())
    client_ip = request.client.host if request.client else "127.0.0.1"
    client_hash = _compute_client_hash(client_ip, request.headers.get("X-User-ID"))

    # 1. Retrieve Predictor for Profile
    registry: Optional[ModelRegistry] = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model registry not initialized.",
        )

    predictor = registry.get_predictor(profile)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Requested profile '{profile}' is not active or supported. Available: {registry.list_loaded_profiles()}",
        )

    # 2. Read Image Bytes
    try:
        raw_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(exc)}",
        ) from exc

    # 3. Parse Anamnesis FIRST so Glasgow >= 3 ALWAYS escalates even if photo quality fails (CB-2)
    anamnesis_req = _parse_anamnesis(
        anamnesis_json=anamnesis,
        change_in_size=change_in_size,
        irregular_shape=irregular_shape,
        irregular_color=irregular_color,
        diameter_ge_7mm=diameter_ge_7mm,
        inflammation=inflammation,
        oozing_or_bleeding=oozing_or_bleeding,
        change_in_sensation=change_in_sensation,
        patient_age=patient_age,
        patient_sex=patient_sex,
        anatom_site=anatom_site,
    )
    domain_anamnesis = anamnesis_req.to_domain_input() if anamnesis_req else None

    # 4. Security & Format Validation
    is_valid, validation_error, pil_img = validate_image_upload(raw_bytes)
    if not is_valid:
        latency = (time.time() - t0) * 1000.0
        anamnesis_eval = None
        triage_dump = None
        referral = False
        referral_reason = None
        glasgow_score = None
        if domain_anamnesis is not None:
            has_answers = any(
                v is not None
                for v in [
                    domain_anamnesis.change_in_size,
                    domain_anamnesis.irregular_shape,
                    domain_anamnesis.irregular_color,
                    domain_anamnesis.diameter_ge_7mm,
                    domain_anamnesis.inflammation,
                    domain_anamnesis.oozing_or_bleeding,
                    domain_anamnesis.change_in_sensation,
                ]
            )
            if has_answers:
                g_res = AnamnesisEngine.evaluate_glasgow(domain_anamnesis)
                anamnesis_eval = g_res.model_dump()
                glasgow_score = g_res.score
                t_dec = AnamnesisEngine.determine_triage(
                    image_probabilities={},
                    anamnesis=domain_anamnesis,
                    is_blurry=True,
                )
                triage_dump = t_dec.model_dump()
                referral = t_dec.referral_recommended
                if referral:
                    referral_reason = (
                        f"Glasgow score ({g_res.score}/10) indicates elevated clinical risk "
                        "(urgent referral required by symptoms despite unsuitable photo)"
                    )

        log_record = PredictionAuditLog(
            request_id=request_id,
            client_hash=client_hash,
            profile=profile,
            status="rejected_quality",
            referral_recommended=referral,
            rejection_reason=validation_error,
            has_anamnesis=domain_anamnesis is not None,
            glasgow_score=glasgow_score,
            latency_ms=round(latency, 2),
        )
        db.add(log_record)
        db.commit()

        return PredictionResponse(
            request_id=request_id,
            profile=profile,
            status="rejected_quality",
            referral_recommended=referral,
            referral_reason=referral_reason,
            rejection_reason=validation_error,
            latency_ms=round(latency, 2),
            anamnesis_evaluation=anamnesis_eval,
            triage=triage_dump,
            disclaimer_ru=settings.STATIC_DISCLAIMER_RU,
            disclaimer_en=settings.STATIC_DISCLAIMER_EN,
            disclaimer_ko=settings.STATIC_DISCLAIMER_KO,
        )

    # 5. Two-Stage Patch-Anomaly Localizer (Auto-ROI Macro Crop for high-res distant smartphone shots)
    inference_bytes = raw_bytes
    localization_dict: Optional[Dict[str, Any]] = None
    used_autocrop = False
    if pil_img is not None and profile == "smartphone_clinical":
        try:
            orig_w, orig_h = pil_img.size
            if min(orig_w, orig_h) >= 512:
                adaptive_min = min(224, max(128, int(round(min(orig_w, orig_h) * 0.24))))
                cropped_pil, _, loc_meta = _get_localizer().localize_and_autocrop(
                    pil_img, min_crop_side_orig=adaptive_min
                )
                localization_dict = loc_meta.to_dict()
                if loc_meta.regime == "distant_auto_cropped":
                    buf = io.BytesIO()
                    cropped_pil.convert("RGB").save(buf, format="JPEG", quality=94)
                    inference_bytes = buf.getvalue()
                    used_autocrop = True
            else:
                localization_dict = {
                    "regime": "macro_already_centered",
                    "original_width": orig_w,
                    "original_height": orig_h,
                    "resolution_gain_factor": 1.0,
                }
        except Exception as loc_exc:
            logger.warning(f"Auto-ROI localizer skipped due to error: {loc_exc}")

    # 6. Execute Canonical ML Inference (with safe fallback to full frame if tight crop loses skin context)
    result = predictor.predict_bytes(inference_bytes, anamnesis=domain_anamnesis)
    if used_autocrop and result.status != "success":
        fallback_result = predictor.predict_bytes(raw_bytes, anamnesis=domain_anamnesis)
        if fallback_result.status == "success":
            result = fallback_result
            if localization_dict is not None:
                localization_dict["regime"] = "macro_already_centered"
                localization_dict["fallback_to_full_frame"] = True

    # 6b. Adaptive Capture Advisor (localized post-capture quality diagnostics & tips)
    capture_guidance_dict: Optional[Dict[str, Any]] = None
    if pil_img is not None:
        try:
            capture_guidance_dict = AdaptiveCaptureAdvisor.evaluate(pil_img, localization=localization_dict)
        except Exception as cg_exc:
            logger.warning(f"AdaptiveCaptureAdvisor skipped due to error: {cg_exc}")

    # 6c. Personal Skin Map (Option A): Multi-Lesion Top-K + Ugly Duckling Outlier Scoring on wide-field photos
    multi_lesion_dict: Optional[Dict[str, Any]] = None
    if (
        pil_img is not None
        and profile == "smartphone_clinical"
        and min(pil_img.size) >= 512
        and result.status == "success"
    ):
        try:
            adaptive_min_crop = min(224, max(128, int(round(min(pil_img.size) * 0.24))))
            ml_crops, _, ml_cands, _ = _get_localizer().localize_multi_lesion_rois(
                pil_img,
                max_rois=4,
                min_peak_ratio=0.45,
                min_center_dist_ratio=0.18,
                min_crop_side_orig=adaptive_min_crop,
            )
            if len(ml_cands) >= 2:
                import numpy as np

                lesion_entries = []
                embs_list = []
                pop_mal_list = []
                for crop_im, cand in zip(ml_crops, ml_cands):
                    cbuf = io.BytesIO()
                    crop_im.convert("RGB").save(cbuf, format="JPEG", quality=92)
                    r_sub = predictor.predict_bytes(cbuf.getvalue(), anamnesis=None)
                    if r_sub.status != "success":
                        continue
                    mal_p = float((r_sub.triage_probabilities or {}).get("malignant", 0.0))
                    triage_zone = (r_sub.triage or {}).get("triage_zone") or (r_sub.triage or {}).get("zone") or "yellow"
                    lesion_entries.append({
                        "roi_id": cand["roi_id"],
                        "bbox_xyxy_orig": cand["bbox_xyxy_orig"],
                        "padded_crop_xyxy_orig": cand["padded_crop_xyxy_orig"],
                        "resolution_gain_factor": cand["resolution_gain_factor"],
                        "predicted_class_id": r_sub.predicted_class_id,
                        "predicted_class_name_ru": r_sub.predicted_class_name_ru,
                        "predicted_class_name_en": r_sub.predicted_class_name_en,
                        "predicted_class_name_ko": r_sub.predicted_class_name_ko,
                        "confidence": r_sub.confidence,
                        "malignant_prob": round(mal_p, 4),
                        "melanoma_risk_score": r_sub.melanoma_risk_score,
                        "triage_zone": triage_zone,
                    })
                    pop_mal_list.append(mal_p)
                    if r_sub.embedding_1920d is not None:
                        embs_list.append(r_sub.embedding_1920d)

                if len(lesion_entries) >= 2:
                    if len(embs_list) == len(lesion_entries):
                        ud_scores = compute_personal_outlier_scores(
                            np.asarray(embs_list, dtype=np.float32),
                            population_malignant_probs=np.asarray(pop_mal_list, dtype=np.float32),
                        )
                        for entry, ud in zip(lesion_entries, ud_scores):
                            entry.update(ud)
                    multi_lesion_dict = {
                        "num_lesions_detected": len(lesion_entries),
                        "ugly_duckling_roi_id": next(
                            (e["roi_id"] for e in lesion_entries if e.get("is_ugly_duckling")), None
                        ),
                        "lesions": lesion_entries,
                    }
        except Exception as ml_exc:
            logger.warning(f"Multi-lesion Personal Skin Map skipped due to error: {ml_exc}")

    # 6. Referral Rationale Construction
    referral_reason = None
    if result.referral_recommended:
        reasons = []
        if result.anamnesis_evaluation:
            score = result.anamnesis_evaluation.get("score", result.anamnesis_evaluation.get("glasgow_score", 0))
            if score >= 3:
                reasons.append(f"Glasgow score ({score}/10) indicates elevated clinical risk")
        mal_prob = result.triage_probabilities.get("malignant", 0.0) if result.triage_probabilities else 0.0
        tau_mal = float(getattr(predictor, "manifest_thresholds", {}).get("tau_malignant", 0.35))
        if mal_prob >= tau_mal:
            reasons.append(f"Model malignant triage score ({mal_prob:.2f}) exceeds threshold ({tau_mal:.2f})")
        if result.melanoma_risk_score >= predictor.tau_referral_mel:
            reasons.append(f"Model melanoma risk score ({result.melanoma_risk_score:.2f}) exceeds threshold ({predictor.tau_referral_mel:.2f})")
        referral_reason = "; ".join(reasons) if reasons else "Lesion characteristics warrant clinical dermatologist examination"

    # 7. Persist Telemetry Log to Database (Zero Raw Photo Retention)
    total_latency = (time.time() - t0) * 1000.0
    glasgow_score = None
    if result.anamnesis_evaluation:
        glasgow_score = result.anamnesis_evaluation.get("score", result.anamnesis_evaluation.get("glasgow_score"))

    log_record = PredictionAuditLog(
        request_id=request_id,
        client_hash=client_hash,
        profile=profile,
        status=result.status,
        predicted_class=result.predicted_class_id,
        confidence=result.confidence,
        melanoma_risk_score=result.melanoma_risk_score,
        referral_recommended=result.referral_recommended,
        rejection_reason=result.rejection_reason,
        has_anamnesis=domain_anamnesis is not None,
        glasgow_score=glasgow_score,
        latency_ms=round(total_latency, 2),
    )
    db.add(log_record)
    db.commit()

    return PredictionResponse(
        request_id=request_id,
        profile=profile,
        status=result.status,
        predicted_class_id=result.predicted_class_id,
        predicted_class_name_en=result.predicted_class_name_en,
        predicted_class_name_ru=result.predicted_class_name_ru,
        predicted_class_name_ko=result.predicted_class_name_ko,
        confidence=result.confidence,
        class_probabilities=result.class_probabilities,
        triage_probabilities=result.triage_probabilities,
        melanoma_risk_score=result.melanoma_risk_score,
        referral_recommended=result.referral_recommended,
        referral_reason=referral_reason,
        rejection_reason=result.rejection_reason,
        latency_ms=round(total_latency, 2),
        quality_metrics=result.quality_metrics,
        localization=localization_dict,
        capture_guidance=capture_guidance_dict,
        multi_lesion_analysis=multi_lesion_dict,
        abcde_metrics=result.abcde_metrics,
        ood_metrics=result.ood_metrics,
        similar_biopsy_cases=result.similar_biopsy_cases,
        anamnesis_evaluation=result.anamnesis_evaluation,
        triage=result.triage,
        disclaimer_ru=settings.STATIC_DISCLAIMER_RU,
        disclaimer_en=settings.STATIC_DISCLAIMER_EN,
        disclaimer_ko=settings.STATIC_DISCLAIMER_KO,
    )
