"""DermaTriage (v1.0) Classifier Head Architecture Ablation (Linear vs MLP Heads).

Executes two controlled ablation experiments on the Dev Pool (0% test set usage):
1. End-to-End Backbone + MLP-256 Head Ablation across all 3 unfreezing regimes
   ('feature_extraction', 'partial_ft', 'fine_tuning') on the top single backbone
   ConvNeXt-Tiny (Fold 0, n = 1,395, seed = 42), paired against the identical
   Linear Head runs from Stage 2.4a.
2. 5-Fold Out-Of-Fold (OOF) 1920D Feature Fusion Head Ablation (H0..H4 vs Soft Voting)
   on the concatenated 1920D embeddings (ConvNeXt-Tiny 768D + Swin-Tiny 768D +
   DINOv2-Small 384D) across all 5 Group CV folds (n = 6,924 total; n = 2,180 clean
   patient_id subset), with train/val loss tracking and Paired Cluster Bootstrap
   (1,000 iterations grouped by patient_id).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from ml.models.dermatriage_multitask import (
    SUBTYPE_CLASSES,
    SUBTYPE_TO_IDX,
    TRIAGE_CLASSES,
    TRIAGE_TO_IDX,
)
from ml.training.experiment_runner import (
    DEFAULT_EXP_DIR,
    DEFAULT_SPLITS_CSV,
    ExperimentConfig,
    build_criteria,
    compute_oof_metrics,
    run_experiment,
    seed_everything,
)

ABLATION_DIR = DEFAULT_EXP_DIR / "mlp_head_ablation"


class LateFusionHeadNet(nn.Module):
    """Configurable classification head operating on 1920D concatenated embeddings.

    Supports 5 architectures for rigorous head ablation:
    - 'H0_linear': Linear(1920 -> 6) and Linear(1920 -> 3)
    - 'H1_mlp_256': Two independent 1-hidden-layer MLPs (1920 -> 256 -> 6/3)
    - 'H2_mlp_512': Two independent 1-hidden-layer MLPs (1920 -> 512 -> 6/3)
    - 'H3_mlp_512_128': Two independent 2-hidden-layer MLPs (1920 -> 512 -> 128 -> 6/3)
    - 'H4_shared_mlp_256': Shared Multi-Task hidden layer (1920 -> 256) feeding two linear heads (256 -> 6, 256 -> 3)
    """

    def __init__(
        self,
        arch: str = "H0_linear",
        input_dim: int = 1920,
        num_subtypes: int = len(SUBTYPE_CLASSES),
        num_triage: int = len(TRIAGE_CLASSES),
        dropout: float = 0.3,
    ):
        """Initialize the late-fusion classification head.

        Args:
            arch: Identifier of the head architecture ('H0_linear' .. 'H4_shared_mlp_256').
            input_dim: Input embedding dimensionality (default 1920).
            num_subtypes: Number of fine-grained subtype classes (6).
            num_triage: Number of clinical triage classes (3).
            dropout: Dropout probability applied in hidden layers.
        """
        super().__init__()
        self.arch = arch
        self.shared_trunk: nn.Module | None = None

        if arch == "H0_linear":
            self.head_sub: nn.Module = nn.Sequential(nn.Dropout(0.2), nn.Linear(input_dim, num_subtypes))
            self.head_tri: nn.Module = nn.Sequential(nn.Dropout(0.2), nn.Linear(input_dim, num_triage))
        elif arch == "H1_mlp_256":
            self.head_sub = self._make_mlp([input_dim, 256], num_subtypes, dropout)
            self.head_tri = self._make_mlp([input_dim, 256], num_triage, dropout)
        elif arch == "H2_mlp_512":
            self.head_sub = self._make_mlp([input_dim, 512], num_subtypes, dropout)
            self.head_tri = self._make_mlp([input_dim, 512], num_triage, dropout)
        elif arch == "H3_mlp_512_128":
            self.head_sub = self._make_mlp([input_dim, 512, 128], num_subtypes, dropout)
            self.head_tri = self._make_mlp([input_dim, 512, 128], num_triage, dropout)
        elif arch == "H4_shared_mlp_256":
            self.shared_trunk = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.head_sub = nn.Linear(256, num_subtypes)
            self.head_tri = nn.Linear(256, num_triage)
        else:
            raise ValueError(f"Unknown LateFusionHeadNet architecture: {arch}")

    @staticmethod
    def _make_mlp(dims: List[int], num_classes: int, dropout: float) -> nn.Sequential:
        """Build a sequential MLP with LayerNorm, GELU, and Dropout at each hidden layer."""
        layers: List[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers.extend([
                nn.Linear(d_in, d_out),
                nn.LayerNorm(d_out),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        layers.append(nn.Linear(dims[-1], num_classes))
        return nn.Sequential(*layers)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters in this classification head."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (logits_subtype, logits_triage) from 1920D embedding tensor."""
        if self.shared_trunk is not None:
            h = self.shared_trunk(x)
            return self.head_sub(h), self.head_tri(h)
        return self.head_sub(x), self.head_tri(x)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins.

    Args:
        probs: Predicted class probability matrix of shape (N, C).
        y_true: Integer ground-truth labels of shape (N,).
        n_bins: Number of confidence intervals in [0, 1].

    Returns:
        Expected Calibration Error as a float.
    """
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return round(float(ece), 4)


def paired_cluster_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    patient_map: Dict[str, str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Perform paired cluster bootstrap by patient_id comparing model B minus model A.

    Args:
        df_a: Reference OOF predictions DataFrame (Model A, e.g. Linear Head).
        df_b: Candidate OOF predictions DataFrame (Model B, e.g. MLP Head).
        patient_map: Mapping from image_id string to patient_id string.
        n_boot: Number of bootstrap resamples at the patient cluster level.
        seed: Random seed for reproducible resampling.

    Returns:
        Dictionary with mean difference, 95% CI, and two-sided empirical p-value
        for Subtype Macro F1 and Binary Triage ROC-AUC.
    """
    rng = np.random.default_rng(seed)
    a = df_a.copy().assign(image_id=lambda d: d["image_id"].astype(str)).sort_values("image_id").reset_index(drop=True)
    b = df_b.copy().assign(image_id=lambda d: d["image_id"].astype(str)).sort_values("image_id").reset_index(drop=True)
    assert (a["image_id"].values == b["image_id"].values).all(), "Mismatched image_ids in paired bootstrap!"

    pids = np.array([patient_map[iid] for iid in a["image_id"]])
    unique_pids = np.unique(pids)
    pid_to_indices: Dict[str, np.ndarray] = {p: np.where(pids == p)[0] for p in unique_pids}

    y_sub = a["true_subtype"].map(SUBTYPE_TO_IDX).values
    pa_sub = a["pred_subtype"].map(SUBTYPE_TO_IDX).values
    pb_sub = b["pred_subtype"].map(SUBTYPE_TO_IDX).values

    y_mal = (a["true_triage"].map(TRIAGE_TO_IDX).values == TRIAGE_TO_IDX["malignant"]).astype(int)
    pa_mal = a["prob_malignant"].values
    pb_mal = b["prob_malignant"].values

    d_f1, d_auc = [], []
    n_clusters = len(unique_pids)
    for _ in range(n_boot):
        sampled_pids = rng.choice(unique_pids, size=n_clusters, replace=True)
        idx = np.concatenate([pid_to_indices[p] for p in sampled_pids])
        f1_a = f1_score(y_sub[idx], pa_sub[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_sub[idx], pb_sub[idx], average="macro", zero_division=0)
        auc_a = roc_auc_score(y_mal[idx], pa_mal[idx])
        auc_b = roc_auc_score(y_mal[idx], pb_mal[idx])
        d_f1.append(float(f1_b - f1_a))
        d_auc.append(float(auc_b - auc_a))

    arr_f1 = np.array(d_f1)
    arr_auc = np.array(d_auc)
    p_f1 = float(2.0 * min((arr_f1 <= 0).mean(), (arr_f1 >= 0).mean()))
    p_auc = float(2.0 * min((arr_auc <= 0).mean(), (arr_auc >= 0).mean()))

    return {
        "n_clusters": int(n_clusters),
        "n_samples": int(len(a)),
        "n_iterations": int(n_boot),
        "delta_sub_f1_mean": round(float(arr_f1.mean()), 4),
        "delta_sub_f1_ci95": [round(float(np.percentile(arr_f1, 2.5)), 4), round(float(np.percentile(arr_f1, 97.5)), 4)],
        "delta_sub_f1_pvalue": round(min(1.0, p_f1), 4),
        "delta_auc_mean": round(float(arr_auc.mean()), 4),
        "delta_auc_ci95": [round(float(np.percentile(arr_auc, 2.5)), 4), round(float(np.percentile(arr_auc, 97.5)), 4)],
        "delta_auc_pvalue": round(min(1.0, p_auc), 4),
    }


def run_end_to_end_regime_mlp_ablation() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run ConvNeXt-Tiny with MLP-256 head across FE, Partial FT (Fold 0) and Full FT across all 5 Folds (n=6,924)."""
    regimes = [
        ("fe", "feature_extraction", 0.001, 1.0, [0]),
        ("partial_ft", "partial_ft", 0.0005, 0.1, [0]),
        ("full_ft", "fine_tuning", 0.0003, 0.1, [0, 1, 2, 3, 4]),
    ]
    results = []
    full_ft_5fold_comparison: Dict[str, Any] = {}

    # Also ensure 5-fold Linear Head baseline under identical settings (s24a_convnext_tiny_full_ft) has all 5 folds
    lin_full_dir = DEFAULT_EXP_DIR / "s24a_convnext_tiny_full_ft"
    df_lin_existing = pd.read_csv(lin_full_dir / "oof_predictions.csv") if (lin_full_dir / "oof_predictions.csv").exists() else pd.DataFrame()
    if len(df_lin_existing) < 6924:
        print("  -> Completing 5-Fold CV for End-to-End ConvNeXt-Tiny Linear Head (s24a_convnext_tiny_full_ft)...", flush=True)
        if (lin_full_dir / "oof_predictions.csv").exists():
            (lin_full_dir / "oof_predictions.csv").unlink()
        cfg_lin5 = ExperimentConfig(
            exp_name="s24a_convnext_tiny_full_ft",
            backbone="convnext_tiny",
            mode="fine_tuning",
            loss_type="weighted_ce",
            augment_mode="strong",
            img_size=224,
            epochs=12,
            batch_size=32,
            lr=0.0003,
            backbone_lr_mult=0.1,
            weight_decay=0.01,
            dropout=0.2,
            lambda_triage=0.5,
            folds=[0, 1, 2, 3, 4],
            seed=42,
            patience=4,
            head_type="linear",
        )
        run_experiment(cfg_lin5)

    for short_reg, mode_str, lr_val, bb_mult, target_folds in regimes:
        exp_name = f"s24a_convnext_tiny_{short_reg}_mlp256"
        exp_dir = DEFAULT_EXP_DIR / exp_name
        oof_path = exp_dir / "oof_predictions.csv"
        need_run = not oof_path.exists()
        if oof_path.exists() and len(target_folds) == 5:
            df_existing = pd.read_csv(oof_path)
            if len(df_existing) < 6924:
                oof_path.unlink()
                need_run = True

        if need_run:
            cfg = ExperimentConfig(
                exp_name=exp_name,
                backbone="convnext_tiny",
                mode=mode_str,
                loss_type="weighted_ce",
                augment_mode="strong",
                img_size=224,
                epochs=12,
                batch_size=32,
                lr=lr_val,
                backbone_lr_mult=bb_mult,
                weight_decay=0.01,
                dropout=0.2,
                lambda_triage=0.5,
                folds=target_folds,
                seed=42,
                patience=4,
                head_type="mlp_256",
                hidden_dim=256,
            )
            run_experiment(cfg)

        # Compare Linear vs MLP-256 on Fold 0 for regime table consistency
        lin_dir = DEFAULT_EXP_DIR / f"s24a_convnext_tiny_{short_reg}"
        df_lin_all = pd.read_csv(lin_dir / "oof_predictions.csv")
        df_mlp_all = pd.read_csv(exp_dir / "oof_predictions.csv")
        df_lin_f0 = df_lin_all[df_lin_all["fold"] == 0].reset_index(drop=True)
        df_mlp_f0 = df_mlp_all[df_mlp_all["fold"] == 0].reset_index(drop=True)
        m_lin = compute_oof_metrics(df_lin_f0)["overall"]
        m_mlp = compute_oof_metrics(df_mlp_f0)["overall"]

        results.append({
            "regime": short_reg,
            "scope": "fold_0" if len(target_folds) == 1 else "fold_0_slice_and_5fold_oof",
            "linear": m_lin,
            "mlp_256": m_mlp,
            "delta_sub_f1": round(m_mlp["subtype_macro_f1"] - m_lin["subtype_macro_f1"], 4),
            "delta_tri_f1": round(m_mlp["triage_macro_f1"] - m_lin["triage_macro_f1"], 4),
            "delta_mel_recall": round(m_mlp["mel_recall"] - m_lin["mel_recall"], 4),
            "delta_roc_auc": round(m_mlp["triage_binary_roc_auc"] - m_lin["triage_binary_roc_auc"], 4),
        })

        if short_reg == "full_ft" and len(df_lin_all) == 6924 and len(df_mlp_all) == 6924:
            m_lin_5f = compute_oof_metrics(df_lin_all)["overall"]
            m_mlp_5f = compute_oof_metrics(df_mlp_all)["overall"]
            clean_mask_5f = df_lin_all["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"]).values
            m_lin_clean = compute_oof_metrics(df_lin_all[clean_mask_5f].reset_index(drop=True))["overall"]
            m_mlp_clean = compute_oof_metrics(df_mlp_all[clean_mask_5f].reset_index(drop=True))["overall"]
            full_ft_5fold_comparison = {
                "n_samples_all": 6924,
                "n_samples_clean_patient_id": int(clean_mask_5f.sum()),
                "linear_5fold_all": m_lin_5f,
                "mlp_256_5fold_all": m_mlp_5f,
                "linear_5fold_clean_pid": m_lin_clean,
                "mlp_256_5fold_clean_pid": m_mlp_clean,
                "delta_sub_f1_all": round(m_mlp_5f["subtype_macro_f1"] - m_lin_5f["subtype_macro_f1"], 4),
                "delta_tri_f1_all": round(m_mlp_5f["triage_macro_f1"] - m_lin_5f["triage_macro_f1"], 4),
                "delta_mel_recall_all": round(m_mlp_5f["mel_recall"] - m_lin_5f["mel_recall"], 4),
                "delta_roc_auc_all": round(m_mlp_5f["triage_binary_roc_auc"] - m_lin_5f["triage_binary_roc_auc"], 4),
                "delta_sub_f1_clean_pid": round(m_mlp_clean["subtype_macro_f1"] - m_lin_clean["subtype_macro_f1"], 4),
            }
    return results, full_ft_5fold_comparison


def load_concatenated_1920d_oof() -> Tuple[pd.DataFrame, np.ndarray]:
    """Load and align 5-Fold OOF embeddings (768 + 768 + 384 = 1920D) for all 6,924 Dev Pool images."""
    df_splits = pd.read_csv(DEFAULT_SPLITS_CSV)
    target_ids = df_splits["image_id"].astype(str).tolist()

    members = ["convnext_tiny", "swin_tiny", "dinov2_small"]
    emb_parts = []
    for m in members:
        z = np.load(DEFAULT_EXP_DIR / f"s24c_{m}_5fold" / "oof_embeddings.npz", allow_pickle=False)
        z_ids = z["image_ids"].astype(str)
        z_embs = z["embeddings"].astype(np.float32)
        id_to_row = {iid: idx for idx, iid in enumerate(z_ids)}
        ordered = np.stack([z_embs[id_to_row[iid]] for iid in target_ids], axis=0)
        emb_parts.append(ordered)

    x_1920 = np.concatenate(emb_parts, axis=1)
    return df_splits, x_1920


def run_late_fusion_1920d_ablation(
    df_splits: pd.DataFrame,
    x_1920: np.ndarray,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Train and evaluate H0..H4 classifier heads on 1920D OOF embeddings across all 5 Group CV folds."""
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    archs = [
        "H0_linear",
        "H1_mlp_256",
        "H2_mlp_512",
        "H3_mlp_512_128",
        "H4_shared_mlp_256",
    ]

    y_sub_all = df_splits["subtype"].map(SUBTYPE_TO_IDX).values.astype(np.int64)
    y_tri_all = df_splits["triage_3class"].map(TRIAGE_TO_IDX).values.astype(np.int64)
    folds_all = df_splits["fold"].values

    summary_by_arch: Dict[str, Dict[str, Any]] = {}
    history_records: List[Dict[str, Any]] = []
    oof_dfs_by_arch: Dict[str, pd.DataFrame] = {}

    for arch in archs:
        seed_everything(seed)
        dummy_net = LateFusionHeadNet(arch=arch)
        n_params = dummy_net.count_parameters()

        sub_probs_oof = np.zeros((len(df_splits), len(SUBTYPE_CLASSES)), dtype=np.float32)
        tri_probs_oof = np.zeros((len(df_splits), len(TRIAGE_CLASSES)), dtype=np.float32)
        t0 = time.time()

        for fold in range(5):
            seed_everything(seed + fold)
            tr_mask = folds_all != fold
            va_mask = folds_all == fold

            x_tr = torch.from_numpy(x_1920[tr_mask])
            ys_tr = torch.from_numpy(y_sub_all[tr_mask])
            yt_tr = torch.from_numpy(y_tri_all[tr_mask])

            x_va = torch.from_numpy(x_1920[va_mask]).to(device)
            ys_va = torch.from_numpy(y_sub_all[va_mask]).to(device)
            yt_va = torch.from_numpy(y_tri_all[va_mask]).to(device)

            tr_loader = DataLoader(TensorDataset(x_tr, ys_tr, yt_tr), batch_size=batch_size, shuffle=True)

            net = LateFusionHeadNet(arch=arch, dropout=0.3).to(device)
            crit_sub, crit_tri = build_criteria(
                "weighted_ce",
                df_splits[tr_mask],
                label_smoothing=0.05,
                power=0.5,
                device=device,
            )
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_combo = -1.0
            best_sub_p = None
            best_tri_p = None

            for ep in range(1, epochs + 1):
                net.train()
                tr_loss_sum = 0.0
                for bx, bys, byt in tr_loader:
                    bx, bys, byt = bx.to(device), bys.to(device), byt.to(device)
                    opt.zero_grad(set_to_none=True)
                    ls, lt = net(bx)
                    loss = crit_sub(ls, bys) + 0.5 * crit_tri(lt, byt)
                    loss.backward()
                    opt.step()
                    tr_loss_sum += float(loss.item()) * bx.size(0)
                sched.step()
                tr_loss = tr_loss_sum / int(tr_mask.sum())

                net.eval()
                with torch.no_grad():
                    v_ls, v_lt = net(x_va)
                    va_loss = float((crit_sub(v_ls, ys_va) + 0.5 * crit_tri(v_lt, yt_va)).item())
                    sp = torch.softmax(v_ls, dim=1).cpu().numpy()
                    tp = torch.softmax(v_lt, dim=1).cpu().numpy()

                v_sub_f1 = float(f1_score(y_sub_all[va_mask], sp.argmax(axis=1), average="macro", zero_division=0))
                v_tri_f1 = float(f1_score(y_tri_all[va_mask], tp.argmax(axis=1), average="macro", zero_division=0))
                combo = 0.5 * v_sub_f1 + 0.5 * v_tri_f1

                history_records.append({
                    "arch": arch,
                    "fold": fold,
                    "epoch": ep,
                    "train_loss": round(tr_loss, 4),
                    "val_loss": round(va_loss, 4),
                    "overfit_gap": round(va_loss - tr_loss, 4),
                    "val_sub_f1": round(v_sub_f1, 4),
                    "val_tri_f1": round(v_tri_f1, 4),
                })

                if combo > best_combo:
                    best_combo = combo
                    best_sub_p = sp
                    best_tri_p = tp

            assert best_sub_p is not None and best_tri_p is not None
            sub_probs_oof[va_mask] = best_sub_p
            tri_probs_oof[va_mask] = best_tri_p

        elapsed = round(time.time() - t0, 2)
        oof_df = pd.DataFrame({
            "image_id": df_splits["image_id"].astype(str),
            "dataset": df_splits["dataset"],
            "fold": df_splits["fold"],
            "true_subtype": df_splits["subtype"],
            "pred_subtype": [SUBTYPE_CLASSES[i] for i in sub_probs_oof.argmax(axis=1)],
            "true_triage": df_splits["triage_3class"],
            "pred_triage": [TRIAGE_CLASSES[i] for i in tri_probs_oof.argmax(axis=1)],
        })
        for idx, c in enumerate(SUBTYPE_CLASSES):
            oof_df[f"prob_{c}"] = np.round(sub_probs_oof[:, idx], 6)
        for idx, c in enumerate(TRIAGE_CLASSES):
            oof_df[f"prob_{c}"] = np.round(tri_probs_oof[:, idx], 6)

        oof_df.to_csv(ABLATION_DIR / f"oof_predictions_{arch}.csv", index=False)
        oof_dfs_by_arch[arch] = oof_df

        m_all = compute_oof_metrics(oof_df)["overall"]
        clean_mask = df_splits["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"]).values
        m_clean = compute_oof_metrics(oof_df[clean_mask].reset_index(drop=True))["overall"]

        ece_sub = compute_ece(sub_probs_oof, y_sub_all)
        ece_tri = compute_ece(tri_probs_oof, y_tri_all)

        # Compute fold-level std of sub_Macro_F1
        fold_f1s = [
            float(f1_score(
                y_sub_all[folds_all == f],
                sub_probs_oof[folds_all == f].argmax(axis=1),
                average="macro",
                zero_division=0,
            ))
            for f in range(5)
        ]

        summary_by_arch[arch] = {
            "arch": arch,
            "n_params": int(n_params),
            "elapsed_sec": elapsed,
            "full_dev_pool": m_all,
            "clean_patient_id_pool": m_clean,
            "ece_subtype_raw": ece_sub,
            "ece_triage_raw": ece_tri,
            "fold_sub_f1_std": round(float(np.std(fold_f1s)), 4),
        }
        print(
            f"[LateFusion 1920D | {arch:18s}] params={n_params:7d} | "
            f"sub_F1={m_all['subtype_macro_f1']:.4f} (clean={m_clean['subtype_macro_f1']:.4f}) | "
            f"tri_F1={m_all['triage_macro_f1']:.4f} | AUC={m_all['triage_binary_roc_auc']:.4f} | "
            f"ECE_sub={ece_sub:.4f}",
            flush=True,
        )

    df_hist = pd.DataFrame(history_records)
    df_hist.to_csv(ABLATION_DIR / "late_fusion_histories.csv", index=False)
    return summary_by_arch, df_hist, oof_dfs_by_arch


def main() -> None:
    """Run the full Linear vs MLP Head Ablation suite and save JSON/CSV artifacts."""
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: End-to-End ConvNeXt-Tiny (FE / Partial FT / Full FT 5-Fold) with MLP-256 Head ===")
    e2e_results, e2e_5fold_full_ft = run_end_to_end_regime_mlp_ablation()

    print("\n=== STEP 2: 5-Fold OOF 1920D Feature Fusion Head Ablation (H0..H4) ===")
    df_splits, x_1920 = load_concatenated_1920d_oof()
    late_summary, _, oof_dfs = run_late_fusion_1920d_ablation(df_splits, x_1920)

    # Also load canonical Soft Voting OOF (ensemble_v1_oof_calibrated.csv)
    df_soft = pd.read_csv(DEFAULT_EXP_DIR / "ensemble_v1_oof_calibrated.csv")
    clean_mask = df_splits["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"]).values
    m_soft_all = compute_oof_metrics(df_soft)["overall"]
    m_soft_clean = compute_oof_metrics(df_soft[clean_mask].reset_index(drop=True))["overall"]

    patient_map = dict(zip(df_splits["image_id"].astype(str), df_splits["patient_id"].astype(str)))

    # Paired cluster bootstrap comparisons
    print("\n=== STEP 3: Paired Cluster Bootstrap (1,000 iterations by patient_id) ===")
    # 1. End-to-End Full FT: MLP-256 vs Linear (both Fold 0 and full 5-Fold OOF n=6,924)
    df_5f_lin = pd.read_csv(DEFAULT_EXP_DIR / "s24a_convnext_tiny_full_ft" / "oof_predictions.csv")
    df_5f_mlp = pd.read_csv(DEFAULT_EXP_DIR / "s24a_convnext_tiny_full_ft_mlp256" / "oof_predictions.csv")
    df_f0_lin = df_5f_lin[df_5f_lin["fold"] == 0].reset_index(drop=True)
    df_f0_mlp = df_5f_mlp[df_5f_mlp["fold"] == 0].reset_index(drop=True)
    boot_e2e_full_ft_f0 = paired_cluster_bootstrap(df_f0_lin, df_f0_mlp, patient_map, n_boot=1000, seed=42)
    boot_e2e_full_ft_5fold = paired_cluster_bootstrap(df_5f_lin, df_5f_mlp, patient_map, n_boot=1000, seed=42)
    boot_e2e_full_ft_5fold_clean = paired_cluster_bootstrap(
        df_5f_lin[df_5f_lin["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"])].reset_index(drop=True),
        df_5f_mlp[df_5f_mlp["dataset"].isin(["pad_ufes_20", "isic_clinical", "mednode"])].reset_index(drop=True),
        patient_map,
        n_boot=1000,
        seed=42,
    )

    # 2. 5-Fold 1920D: H1_mlp_256 vs H0_linear (full Dev Pool and clean patient_id subset)
    boot_h1_vs_h0_all = paired_cluster_bootstrap(oof_dfs["H0_linear"], oof_dfs["H1_mlp_256"], patient_map, n_boot=1000, seed=42)
    boot_h1_vs_soft_all = paired_cluster_bootstrap(df_soft, oof_dfs["H1_mlp_256"], patient_map, n_boot=1000, seed=42)
    boot_h1_vs_soft_clean = paired_cluster_bootstrap(
        df_soft[clean_mask].reset_index(drop=True),
        oof_dfs["H1_mlp_256"][clean_mask].reset_index(drop=True),
        patient_map,
        n_boot=1000,
        seed=42,
    )
    boot_h3_vs_h0_all = paired_cluster_bootstrap(oof_dfs["H0_linear"], oof_dfs["H3_mlp_512_128"], patient_map, n_boot=1000, seed=42)
    boot_h4_vs_h0_all = paired_cluster_bootstrap(oof_dfs["H0_linear"], oof_dfs["H4_shared_mlp_256"], patient_map, n_boot=1000, seed=42)

    full_report = {
        "end_to_end_convnext_fold0_regimes": e2e_results,
        "end_to_end_convnext_full_ft_5fold": e2e_5fold_full_ft,
        "soft_voting_canonical": {
            "arch": "Soft_Voting_Linear_Heads",
            "n_params_total_heads": int((768 * 6 + 6 + 768 * 3 + 3) * 2 + (384 * 6 + 6 + 384 * 3 + 3)),
            "full_dev_pool": m_soft_all,
            "clean_patient_id_pool": m_soft_clean,
        },
        "late_fusion_1920d_5fold": late_summary,
        "paired_cluster_bootstrap": {
            "e2e_convnext_full_ft_mlp256_minus_linear_fold0": boot_e2e_full_ft_f0,
            "e2e_convnext_full_ft_mlp256_minus_linear_5fold_all": boot_e2e_full_ft_5fold,
            "e2e_convnext_full_ft_mlp256_minus_linear_5fold_clean_pid": boot_e2e_full_ft_5fold_clean,
            "late_1920d_H1_mlp256_minus_H0_linear_all": boot_h1_vs_h0_all,
            "late_1920d_H3_mlp512_128_minus_H0_linear_all": boot_h3_vs_h0_all,
            "late_1920d_H4_shared_mlp256_minus_H0_linear_all": boot_h4_vs_h0_all,
            "late_1920d_H1_mlp256_minus_soft_voting_all": boot_h1_vs_soft_all,
            "late_1920d_H1_mlp256_minus_soft_voting_clean_pid": boot_h1_vs_soft_clean,
        },
    }

    out_json = ABLATION_DIR / "mlp_ablation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete MLP Head Ablation summary to {out_json}")


if __name__ == "__main__":
    main()
