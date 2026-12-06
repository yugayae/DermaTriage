"""DermaTriage (v1.0) Unified Multi-Task Vision Model.

Outputs:
- logits_subtype (Classifier 1): 6 classes [bcc, scc, ack, sek, mel, nev]
- logits_triage  (Classifier 2): 3 zones   [malignant, precancer, benign]
- embedding: L2-normalized feature vector for k-NN retrieval and domain auditing
"""

from __future__ import annotations

from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

SUBTYPE_CLASSES = ["bcc", "scc", "ack", "sek", "mel", "nev"]
TRIAGE_CLASSES = ["malignant", "precancer", "benign"]

SUBTYPE_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(SUBTYPE_CLASSES)}
TRIAGE_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(TRIAGE_CLASSES)}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

BIOMEDCLIP_HF_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def get_backbone_norm_stats(backbone_name: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Return canonical normalization (mean, std) for the given backbone."""
    if backbone_name.lower() == "biomedclip":
        return CLIP_MEAN, CLIP_STD
    return IMAGENET_MEAN, IMAGENET_STD


class _OpenClipVisionWrapper(nn.Module):
    """Wraps an open_clip visual encoder to expose a standard (B, D) forward."""

    def __init__(self, visual: nn.Module, embed_dim: int):
        super().__init__()
        self.visual = visual
        self.num_features = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward image batch through the wrapped open_clip visual encoder."""
        return self.visual(x)


class MLPClassificationHead(nn.Module):
    """Non-linear MLP classification head with LayerNorm, GELU, and Dropout.

    Architecture:
        Linear(in_features -> hidden_dim) -> LayerNorm -> GELU -> Dropout -> Linear(hidden_dim -> num_classes)
    """

    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.3):
        """Initialize the two-layer MLP classification head.

        Args:
            in_features: Dimension of the backbone feature vector.
            num_classes: Number of target output classes.
            hidden_dim: Number of hidden units in the intermediate layer.
            dropout: Dropout probability after the GELU activation.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits from backbone features."""
        return self.net(x)


class DermaTriageMultiTaskNet(nn.Module):
    """Unified Multi-Task network: Backbone -> Embedding + Classifier 1 (6) + Classifier 2 (3)."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.2,
        num_subtypes: int = len(SUBTYPE_CLASSES),
        num_triage: int = len(TRIAGE_CLASSES),
        img_size: int = 224,
        head_type: str = "linear",
        hidden_dim: int = 256,
    ):
        """Initialize the multi-task skin lesion network.

        Args:
            backbone_name: Name of the timm backbone or 'biomedclip'.
            pretrained: Whether to load pretrained backbone weights.
            dropout: Dropout rate before linear heads (or inside MLP heads).
            num_subtypes: Number of fine-grained subtype classes (6).
            num_triage: Number of clinical triage zones (3).
            img_size: Input image spatial resolution.
            head_type: Classification head architecture ('linear' or 'mlp_256').
            hidden_dim: Hidden layer dimension when head_type is 'mlp_256'.
        """
        super().__init__()
        self.backbone_name = backbone_name
        self.img_size = img_size
        self.head_type = head_type
        self.hidden_dim = hidden_dim

        if backbone_name.lower() == "biomedclip":
            import open_clip

            clip_model, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP_HF_ID)
            visual = clip_model.visual
            with torch.no_grad():
                dummy = torch.zeros(1, 3, img_size, img_size)
                embed_dim = int(visual(dummy).shape[-1])
            self.backbone = _OpenClipVisionWrapper(visual, embed_dim)
            self.embed_dim = embed_dim
        else:
            kwargs = {"pretrained": pretrained, "num_classes": 0}
            if "dinov2" in backbone_name.lower() or "vit" in backbone_name.lower():
                kwargs["dynamic_img_size"] = True
            self.backbone = timm.create_model(backbone_name, **kwargs)
            self.embed_dim = int(self.backbone.num_features)

        self.drop = nn.Dropout(p=dropout)
        if head_type == "linear":
            self.classifier_subtype: nn.Module = nn.Linear(self.embed_dim, num_subtypes)
            self.classifier_triage: nn.Module = nn.Linear(self.embed_dim, num_triage)
        elif head_type == "mlp_256":
            self.classifier_subtype = MLPClassificationHead(
                self.embed_dim, num_subtypes, hidden_dim=hidden_dim, dropout=max(dropout, 0.3)
            )
            self.classifier_triage = MLPClassificationHead(
                self.embed_dim, num_triage, hidden_dim=hidden_dim, dropout=max(dropout, 0.3)
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}. Expected 'linear' or 'mlp_256'.")

    def set_training_mode(self, mode: str) -> None:
        """Configure 'feature_extraction', 'partial_ft' (top ~35% layers), or 'fine_tuning'."""
        if mode == "feature_extraction":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif mode == "fine_tuning":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif mode == "partial_ft":
            for p in self.backbone.parameters():
                p.requires_grad = False
            # Unfreeze the top ~35% of backbone parameters (last blocks/stages + final norms)
            named_params = list(self.backbone.named_parameters())
            cutoff = int(len(named_params) * 0.65)
            for _, p in named_params[cutoff:]:
                p.requires_grad = True
        else:
            raise ValueError(
                f"Unknown training mode: {mode}. Expected 'feature_extraction', 'partial_ft', or 'fine_tuning'."
            )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits_subtype, logits_triage, l2_embedding)."""
        raw_feat = self.backbone(x)
        if raw_feat.ndim > 2:
            raw_feat = raw_feat.flatten(1)
        embedding = F.normalize(raw_feat, p=2, dim=1)
        feat_drop = self.drop(raw_feat)
        logits_subtype = self.classifier_subtype(feat_drop)
        logits_triage = self.classifier_triage(feat_drop)
        return logits_subtype, logits_triage, embedding
