"""Unit tests for DermaTriage (v1.0) Multi-Task pipeline (Stage 2.1)."""

import numpy as np
import pandas as pd
import torch

from ml.models.dermatriage_multitask import (
    SUBTYPE_CLASSES,
    TRIAGE_CLASSES,
    DermaTriageMultiTaskNet,
)
from ml.training.experiment_runner import compute_oof_metrics


def test_multitask_net_forward_and_modes():
    model = DermaTriageMultiTaskNet(backbone_name="efficientnet_b0", pretrained=False, dropout=0.1)
    x = torch.randn(2, 3, 224, 224)
    l_sub, l_tri, emb = model(x)

    assert l_sub.shape == (2, len(SUBTYPE_CLASSES))
    assert l_tri.shape == (2, len(TRIAGE_CLASSES))
    assert emb.shape == (2, model.embed_dim)
    # Check L2 normalization
    norms = torch.norm(emb, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    model.set_training_mode("feature_extraction")
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.classifier_subtype.parameters())

    model.set_training_mode("partial_ft")
    bb_flags = [p.requires_grad for p in model.backbone.parameters()]
    assert any(bb_flags) and not all(bb_flags)

    model.set_training_mode("fine_tuning")
    assert all(p.requires_grad for p in model.backbone.parameters())


def test_compute_oof_metrics_structure():
    df = pd.DataFrame({
        "image_id": ["a", "b", "c", "d"],
        "dataset": ["pad_ufes_20", "pad_ufes_20", "mednode", "mednode"],
        "fold": [0, 0, 0, 0],
        "true_subtype": ["bcc", "nev", "mel", "nev"],
        "pred_subtype": ["bcc", "nev", "mel", "nev"],
        "true_triage": ["malignant", "benign", "malignant", "benign"],
        "pred_triage": ["malignant", "benign", "malignant", "benign"],
        "prob_malignant": [0.9, 0.1, 0.85, 0.2],
        "prob_precancer": [0.05, 0.1, 0.05, 0.1],
        "prob_benign": [0.05, 0.8, 0.1, 0.7],
    })
    res = compute_oof_metrics(df)
    assert res["overall"]["mel_recall"] == 1.0
    assert res["overall"]["triage_binary_roc_auc"] == 1.0
    assert "pad_ufes_20" in res["by_dataset"]
    assert "mednode" in res["by_dataset"]


def test_phase3_triage_matrix_classifier2_and_glasgow():
    from ml.anamnesis.questionnaire import AnamnesisEngine, GlasgowChecklistInput

    # 1. Red Zone via Classifier 2 malignant probability >= 0.35
    d_red_c2 = AnamnesisEngine.determine_triage(
        image_probabilities={"bcc": 0.40, "scc": 0.05, "ack": 0.10, "sek": 0.10, "mel": 0.05, "nev": 0.30},
        triage_probabilities={"malignant": 0.42, "precancer": 0.10, "benign": 0.48},
        anamnesis=None,
        entropy=0.95,
    )
    assert d_red_c2.triage_zone == "red"
    assert d_red_c2.tier == "urgent_referral"
    assert d_red_c2.referral_recommended is True

    # 2. Unilateral NICE NG12 escalation (Glasgow >= 3 overrides benign photo)
    high_glasgow = GlasgowChecklistInput(change_in_size=True, irregular_color=True, oozing_or_bleeding=True)
    d_red_g = AnamnesisEngine.determine_triage(
        image_probabilities={"bcc": 0.01, "scc": 0.01, "ack": 0.01, "sek": 0.02, "mel": 0.01, "nev": 0.94},
        triage_probabilities={"malignant": 0.02, "precancer": 0.01, "benign": 0.97},
        anamnesis=high_glasgow,
        entropy=0.15,
    )
    assert d_red_g.triage_zone == "red"
    assert d_red_g.referral_recommended is True

    # 3. Yellow Zone via precancer >= 0.25
    zero_glasgow = GlasgowChecklistInput(
        change_in_size=False, irregular_shape=False, irregular_color=False,
        diameter_ge_7mm=False, inflammation=False, oozing_or_bleeding=False, change_in_sensation=False,
    )
    d_yel = AnamnesisEngine.determine_triage(
        image_probabilities={"bcc": 0.05, "scc": 0.05, "ack": 0.35, "sek": 0.10, "mel": 0.02, "nev": 0.43},
        triage_probabilities={"malignant": 0.12, "precancer": 0.35, "benign": 0.53},
        anamnesis=zero_glasgow,
        entropy=0.95,
    )
    assert d_yel.triage_zone == "yellow"
    assert d_yel.tier == "routine_consultation"

    # 4. Green Zone strict conjunction (Glasgow=0 + answered + P_benign >= 0.75 + low entropy)
    d_grn = AnamnesisEngine.determine_triage(
        image_probabilities={"bcc": 0.02, "scc": 0.01, "ack": 0.02, "sek": 0.05, "mel": 0.01, "nev": 0.89},
        triage_probabilities={"malignant": 0.04, "precancer": 0.02, "benign": 0.94},
        anamnesis=zero_glasgow,
        entropy=0.25,
    )
    assert d_grn.triage_zone == "green"
    assert d_grn.tier == "self_monitoring"
    assert d_grn.is_benign_observation is True

    # 5. Blurry photo + Glasgow >= 3 MUST still escalate to Red Zone (unilateral NICE NG12)
    d_blur_red = AnamnesisEngine.determine_triage(
        image_probabilities={},
        anamnesis=high_glasgow,
        is_blurry=True,
    )
    assert d_blur_red.triage_zone == "red"
    assert d_blur_red.tier == "urgent_referral"
    assert d_blur_red.referral_recommended is True


def test_phase3_knn_index_zero_test_leakage():
    from pathlib import Path

    knn_path = Path("artifacts/models/smartphone_clinical/knn_index.npz")
    if not knn_path.exists():
        return

    with np.load(knn_path, allow_pickle=False) as z:
        knn_ids = set(z["image_ids"].astype(str))
        assert z["embeddings"].shape[1] == 1920

    itest = pd.read_csv("data/splits/v2/internal_test.csv")
    ddi = pd.read_csv("data/splits/v2/external_test_ddi.csv")
    assert len(knn_ids & set(itest["image_id"].astype(str))) == 0
    assert len(knn_ids & set(ddi["image_id"].astype(str))) == 0


def test_phase3_validator_exposure_rejection():
    import io

    from PIL import Image

    from ml.datasets.validator import ImageValidator

    validator = ImageValidator(min_dimension=128, min_blur_score=1.0)
    # Textured near-black image (passes blur slightly, fails extreme_darkness)
    dark_arr = np.random.randint(0, 10, (224, 224, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(dark_arr).save(buf, format="PNG")
    m_dark, _ = validator.validate_bytes(buf.getvalue())
    assert m_dark.is_valid is False
    assert "extreme_darkness" in (m_dark.rejection_reason or "")

    # Textured near-white image (fails extreme_overexposure)
    bright_arr = np.random.randint(248, 256, (224, 224, 3), dtype=np.uint8)
    buf2 = io.BytesIO()
    Image.fromarray(bright_arr).save(buf2, format="PNG")
    m_bright, _ = validator.validate_bytes(buf2.getvalue())
    assert m_bright.is_valid is False
    assert "extreme_overexposure" in (m_bright.rejection_reason or "")
