"""Read-only post-hoc audit of the 1920D ensemble embedding space.

This module analyzes the unified 1920-dimensional L2-normalized embedding space
produced by the DermaTriage v1.0 production ensemble
(ConvNeXt-Tiny 768D + Swin-Tiny 768D + DINOv2-Small 384D) on the out-of-sample
Dev Pool Fold 0 validation slice (n = 1,395 images across all 4 sources).

It performs strictly read-only geometric and clustering diagnostics without
modifying any trained weights, calibration temperatures, triage thresholds,
ONNX artifacts, or locked Phase 4 test splits:
    - PCA (cumulative explained variance, intrinsic dimensionality, 2D projection)
    - Honest out-of-sample Regularized LDA (patient-grouped split, 0% leakage)
    - t-SNE (2D cosine manifold projection)
    - UMAP (2D cosine global+local manifold projection)
    - Unsupervised K-Means clustering (K = 3, 4, 6) with ARI, NMI, and Silhouette
    - Centroid proximity analysis for False-Reassurance melanoma cases
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ENSEMBLE_BACKBONES: tuple[tuple[str, str, int], ...] = (
    ("convnext_tiny", "s24c_convnext_tiny_5fold", 768),
    ("swin_tiny", "s24c_swin_tiny_5fold", 768),
    ("dinov2_small", "s24c_dinov2_small_5fold", 384),
)

SUBTYPE_ORDER: tuple[str, ...] = ("mel", "bcc", "scc", "ack", "nev", "sek")
TRIAGE_ORDER: tuple[str, ...] = ("malignant", "precancer", "benign")
DATASET_ORDER: tuple[str, ...] = ("pad_ufes_20", "isic_milk", "mednode", "isic_clinical")


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Apply row-wise L2 normalization to a 2D feature matrix.

    Args:
        x: Input array of shape (N, D).
        eps: Numerical stability floor for division.

    Returns:
        L2-normalized float32 array of shape (N, D).
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def load_fold0_ensemble_embeddings(
    project_root: Path,
    fold: int = 0,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load unified single-fold out-of-sample 1920D ensemble embeddings.

    Using a single fold (default: Fold 0) guarantees that all 1,395 validation
    points share one unified coordinate basis (zero cross-fold orthogonal
    rotation mismatch) while remaining 100% out-of-sample and strictly inside
    the Dev Pool (Phase 4 test sets are untouched).

    Args:
        project_root: Root directory of the DermaTriage repository.
        fold: Validation fold index to extract (default: 0).

    Returns:
        Tuple of:
            - metadata DataFrame aligned 1-to-1 with embedding rows.
            - L2-normalized float32 embedding matrix of shape (N, 1920).
    """
    splits_path = project_root / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
    oof_path = project_root / "artifacts" / "experiments" / "ensemble_v1_oof_calibrated.csv"

    df_splits = pd.read_csv(splits_path)
    df_oof = pd.read_csv(oof_path)

    df_meta = df_oof.merge(
        df_splits[["image_id", "patient_id", "has_patient_id", "lesion_id", "file_path"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )
    df_fold = df_meta[df_meta["fold"] == fold].reset_index(drop=True)

    # Guarantee non-null patient group key for StratifiedGroupKFold
    df_fold["group_id"] = df_fold["patient_id"].fillna(df_fold["image_id"]).astype(str)
    df_fold["false_reassurance_mel"] = (
        (df_fold["true_subtype"] == "mel") & (df_fold["triage_zone"] == "green")
    )

    target_ids = df_fold["image_id"].astype(str).tolist()
    blocks: list[np.ndarray] = []

    for _, exp_dir, expected_dim in ENSEMBLE_BACKBONES:
        npz_path = project_root / "artifacts" / "experiments" / exp_dir / "oof_embeddings.npz"
        data = np.load(npz_path, allow_pickle=False)
        ids = [str(v) for v in data["image_ids"]]
        embs = data["embeddings"].astype(np.float32)
        if embs.shape[1] != expected_dim:
            raise ValueError(
                f"Expected {expected_dim}D embeddings in {npz_path}, got {embs.shape[1]}D."
            )
        id_to_idx = {img_id: idx for idx, img_id in enumerate(ids)}
        indices = [id_to_idx[img_id] for img_id in target_ids]
        blocks.append(_l2_normalize(embs[indices]))

    concat_1920 = _l2_normalize(np.concatenate(blocks, axis=1))
    return df_fold, concat_1920


def compute_pca_diagnostics(embeddings: np.ndarray, random_state: int = 42) -> dict[str, Any]:
    """Compute PCA explained variance spectrum, intrinsic dimensionality, and 2D projection.

    Args:
        embeddings: L2-normalized embedding matrix of shape (N, 1920).
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with PCA 2D coordinates, cumulative variance curve,
        component counts for 50%/80%/90%/95% variance, and participation ratio.
    """
    pca_full = PCA(n_components=None, random_state=random_state)
    coords_full = pca_full.fit_transform(embeddings)
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    eigenvalues = pca_full.explained_variance_
    participation_ratio = float((eigenvalues.sum() ** 2) / np.sum(eigenvalues**2))

    thresholds = {}
    for pct in (0.50, 0.80, 0.90, 0.95):
        n_comp = int(np.searchsorted(cum_evr, pct) + 1)
        thresholds[f"n_components_{int(pct * 100)}pct"] = n_comp

    return {
        "pca_2d": coords_full[:, :2].astype(np.float32),
        "pca_50": coords_full[:, :50].astype(np.float32),
        "explained_variance_ratio": evr.astype(np.float32),
        "cumulative_variance": cum_evr.astype(np.float32),
        "pc1_var": float(evr[0]),
        "pc2_var": float(evr[1]),
        "pc1_pc2_var": float(evr[0] + evr[1]),
        "participation_ratio": round(participation_ratio, 2),
        **thresholds,
    }


def compute_honest_lda_diagnostics(
    embeddings: np.ndarray,
    df_fold: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate out-of-sample regularized LDA with strict patient-level grouping.

    Fits LDA with Ledoit-Wolf shrinkage (`solver="lsqr"`, `shrinkage="auto"`) inside
    5-fold StratifiedGroupKFold (grouped by `group_id`) so every predicted label
    and projected test point is 100% out-of-sample.

    Args:
        embeddings: L2-normalized embedding matrix of shape (N, 1920).
        df_fold: Metadata DataFrame containing `true_triage`, `true_subtype`, `group_id`.
        random_state: Random seed for deterministic splitting.

    Returns:
        Dictionary containing 5-fold out-of-sample classification metrics and
        clean held-out 2D LDA projections for both triage (3 classes) and
        subtype (6 classes).
    """
    groups = df_fold["group_id"].to_numpy()
    y_triage = df_fold["true_triage"].to_numpy()
    y_subtype = df_fold["true_subtype"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. 5-Fold honest out-of-sample LDA accuracy & F1 for 3 triage zones
    oof_pred_tri = np.empty_like(y_triage)
    holdout_tri_mask = np.zeros(len(df_fold), dtype=bool)
    holdout_tri_coords = None

    for split_idx, (tr_idx, va_idx) in enumerate(sgkf.split(embeddings, y_triage, groups)):
        lda_tri = LinearDiscriminantAnalysis(
            n_components=2, solver="eigen", shrinkage="auto"
        )
        lda_tri.fit(embeddings[tr_idx], y_triage[tr_idx])
        oof_pred_tri[va_idx] = lda_tri.predict(embeddings[va_idx])
        if split_idx == 0:
            holdout_tri_mask[va_idx] = True
            holdout_tri_coords = lda_tri.transform(embeddings[va_idx]).astype(np.float32)

    # 2. 5-Fold honest out-of-sample LDA accuracy & F1 for 6 subtypes
    oof_pred_sub = np.empty_like(y_subtype)
    holdout_sub_mask = np.zeros(len(df_fold), dtype=bool)
    holdout_sub_coords = None

    for split_idx, (tr_idx, va_idx) in enumerate(sgkf.split(embeddings, y_subtype, groups)):
        lda_sub = LinearDiscriminantAnalysis(
            n_components=2, solver="eigen", shrinkage="auto"
        )
        lda_sub.fit(embeddings[tr_idx], y_subtype[tr_idx])
        oof_pred_sub[va_idx] = lda_sub.predict(embeddings[va_idx])
        if split_idx == 0:
            holdout_sub_mask[va_idx] = True
            holdout_sub_coords = lda_sub.transform(embeddings[va_idx]).astype(np.float32)

    return {
        "triage_oof_macro_f1": round(
            float(f1_score(y_triage, oof_pred_tri, average="macro")), 4
        ),
        "triage_oof_bal_acc": round(
            float(balanced_accuracy_score(y_triage, oof_pred_tri)), 4
        ),
        "subtype_oof_macro_f1": round(
            float(f1_score(y_subtype, oof_pred_sub, average="macro")), 4
        ),
        "subtype_oof_bal_acc": round(
            float(balanced_accuracy_score(y_subtype, oof_pred_sub)), 4
        ),
        "holdout_triage_indices": np.where(holdout_tri_mask)[0],
        "holdout_triage_2d": holdout_tri_coords,
        "holdout_subtype_indices": np.where(holdout_sub_mask)[0],
        "holdout_subtype_2d": holdout_sub_coords,
    }


def compute_nonlinear_projections(
    embeddings: np.ndarray,
    pca_50: np.ndarray,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Compute 2D t-SNE and UMAP manifold projections using cosine geometry.

    Args:
        embeddings: L2-normalized 1920D embedding matrix.
        pca_50: Top-50 PCA coordinates used to denoise t-SNE input.
        random_state: Random seed for reproducibility.

    Returns:
        Dictionary with `tsne_2d` and `umap_2d` float32 arrays of shape (N, 2).
    """
    tsne = TSNE(
        n_components=2,
        perplexity=30.0,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    tsne_2d = tsne.fit_transform(pca_50).astype(np.float32)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=random_state,
    )
    umap_2d = reducer.fit_transform(embeddings).astype(np.float32)

    return {"tsne_2d": tsne_2d, "umap_2d": umap_2d}


def compute_clustering_and_centroid_audit(
    embeddings: np.ndarray,
    df_fold: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run unsupervised K-Means (K=3, 4, 6) and compute ARI, NMI, Silhouette, and centroid proximity.

    Compares unsupervised cluster assignments against true clinical labels
    (3 triage zones, 6 subtypes) and against the 4 dataset sources to verify
    whether the embedding geometry is organized primarily by lesion morphology
    rather than camera/dataset origin.

    Args:
        embeddings: L2-normalized 1920D embedding matrix.
        df_fold: Metadata DataFrame with `true_triage`, `true_subtype`, `dataset`.
        random_state: Random seed for K-Means initialization.

    Returns:
        Dictionary containing clustering metrics table, cluster labels, true-label
        silhouette scores, and False-Reassurance melanoma centroid proximity stats.
    """
    y_triage = df_fold["true_triage"].to_numpy()
    y_subtype = df_fold["true_subtype"].to_numpy()
    y_dataset = df_fold["dataset"].to_numpy()

    targets = {
        "triage_3class": y_triage,
        "subtype_6class": y_subtype,
        "dataset_4source": y_dataset,
    }

    cluster_assignments: dict[str, np.ndarray] = {}
    clustering_rows: list[dict[str, Any]] = []

    for k in (3, 4, 6):
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels_k = km.fit_predict(embeddings)
        cluster_assignments[f"kmeans_k{k}"] = labels_k.astype(np.int32)
        sil_k = float(silhouette_score(embeddings, labels_k, metric="cosine"))

        for target_name, y_true in targets.items():
            clustering_rows.append(
                {
                    "k": k,
                    "target": target_name,
                    "ari": round(float(adjusted_rand_score(y_true, labels_k)), 4),
                    "nmi": round(float(normalized_mutual_info_score(y_true, labels_k)), 4),
                    "kmeans_silhouette_cosine": round(sil_k, 4),
                }
            )

    true_label_silhouette = {
        name: round(float(silhouette_score(embeddings, y_true, metric="cosine")), 4)
        for name, y_true in targets.items()
    }

    # Centroid proximity analysis for melanoma cases (Detected vs False-Reassurance)
    centroids: dict[str, np.ndarray] = {}
    for cls in SUBTYPE_ORDER:
        mask = y_subtype == cls
        c = embeddings[mask].mean(axis=0, keepdims=True)
        centroids[cls] = _l2_normalize(c)[0]

    mel_mask = y_subtype == "mel"
    mel_embs = embeddings[mel_mask]
    mel_df = df_fold[mel_mask].copy()
    sim_to_mel = mel_embs @ centroids["mel"]
    sim_to_nev = mel_embs @ centroids["nev"]
    mel_df["cos_sim_mel_centroid"] = sim_to_mel
    mel_df["cos_sim_nev_centroid"] = sim_to_nev
    mel_df["closer_to_nev_than_mel"] = sim_to_nev > sim_to_mel

    fr_df = mel_df[mel_df["false_reassurance_mel"]]
    caught_df = mel_df[~mel_df["false_reassurance_mel"]]

    mel_centroid_summary = {
        "n_mel_total": int(len(mel_df)),
        "n_mel_caught_red_yellow": int(len(caught_df)),
        "n_mel_false_reassurance_green": int(len(fr_df)),
        "caught_mean_cos_mel": round(float(caught_df["cos_sim_mel_centroid"].mean()), 4),
        "caught_mean_cos_nev": round(float(caught_df["cos_sim_nev_centroid"].mean()), 4),
        "fr_mean_cos_mel": round(float(fr_df["cos_sim_mel_centroid"].mean()), 4)
        if len(fr_df) > 0
        else None,
        "fr_mean_cos_nev": round(float(fr_df["cos_sim_nev_centroid"].mean()), 4)
        if len(fr_df) > 0
        else None,
        "fr_closer_to_nev_count": int(fr_df["closer_to_nev_than_mel"].sum()),
        "fr_closer_to_nev_rate": round(float(fr_df["closer_to_nev_than_mel"].mean()), 4)
        if len(fr_df) > 0
        else None,
    }

    return {
        "clustering_table": clustering_rows,
        "cluster_assignments": cluster_assignments,
        "true_label_silhouette_cosine": true_label_silhouette,
        "melanoma_centroid_analysis": mel_centroid_summary,
    }


def run_embedding_space_audit(
    project_root: Path,
    output_dir: Path | None = None,
    fold: int = 0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full read-only embedding space audit and persist artifacts.

    Args:
        project_root: Repository root directory.
        output_dir: Directory where JSON/CSV/NPZ artifacts are written.
            Defaults to `artifacts/experiments/embedding_space_audit`.
        fold: Validation fold index to audit (default: 0).
        random_state: Deterministic random seed.

    Returns:
        Summary dictionary with all quantitative metrics and artifact paths.
    """
    out = output_dir or (project_root / "artifacts" / "experiments" / "embedding_space_audit")
    out.mkdir(parents=True, exist_ok=True)

    df_fold, embeddings = load_fold0_ensemble_embeddings(project_root, fold=fold)
    pca_res = compute_pca_diagnostics(embeddings, random_state=random_state)
    lda_res = compute_honest_lda_diagnostics(embeddings, df_fold, random_state=random_state)
    nl_res = compute_nonlinear_projections(
        embeddings, pca_res["pca_50"], random_state=random_state
    )
    clust_res = compute_clustering_and_centroid_audit(
        embeddings, df_fold, random_state=random_state
    )

    # Save enriched per-image projections & cluster assignments table
    df_export = df_fold[
        [
            "image_id",
            "dataset",
            "fold",
            "patient_id",
            "true_subtype",
            "pred_subtype",
            "true_triage",
            "pred_triage",
            "triage_zone",
            "triage_entropy",
            "prob_mel",
            "prob_malignant",
            "prob_benign",
            "false_reassurance_mel",
        ]
    ].copy()
    df_export["pca_1"] = pca_res["pca_2d"][:, 0]
    df_export["pca_2"] = pca_res["pca_2d"][:, 1]
    df_export["tsne_1"] = nl_res["tsne_2d"][:, 0]
    df_export["tsne_2"] = nl_res["tsne_2d"][:, 1]
    df_export["umap_1"] = nl_res["umap_2d"][:, 0]
    df_export["umap_2"] = nl_res["umap_2d"][:, 1]
    for k_name, labels in clust_res["cluster_assignments"].items():
        df_export[k_name] = labels

    df_export.to_csv(out / "fold0_projections_and_clusters.csv", index=False)

    # Save PCA variance curve & honest out-of-sample LDA holdout coordinates
    np.savez_compressed(
        out / "pca_and_lda_arrays.npz",
        explained_variance_ratio=pca_res["explained_variance_ratio"],
        cumulative_variance=pca_res["cumulative_variance"],
        holdout_triage_indices=lda_res["holdout_triage_indices"],
        holdout_triage_2d=lda_res["holdout_triage_2d"],
        holdout_subtype_indices=lda_res["holdout_subtype_indices"],
        holdout_subtype_2d=lda_res["holdout_subtype_2d"],
    )

    # Also evaluate all 5 folds individually (within-fold basis, covering all n=6,924 Dev Pool images)
    five_fold_records = []
    all_mel_total = 0
    all_mel_caught = 0
    all_mel_fr = 0
    all_mel_fr_closer_nev = 0
    for f_idx in range(5):
        df_f, emb_f = load_fold0_ensemble_embeddings(project_root, fold=f_idx)
        pca_f = compute_pca_diagnostics(emb_f, random_state=random_state)
        lda_f = compute_honest_lda_diagnostics(emb_f, df_f, random_state=random_state)
        cl_f = compute_clustering_and_centroid_audit(emb_f, df_f, random_state=random_state)
        mc_f = cl_f["melanoma_centroid_analysis"]
        all_mel_total += mc_f["n_mel_total"]
        all_mel_caught += mc_f["n_mel_caught_red_yellow"]
        all_mel_fr += mc_f["n_mel_false_reassurance_green"]
        all_mel_fr_closer_nev += mc_f["fr_closer_to_nev_count"]

        k6_sub = next(r for r in cl_f["clustering_table"] if r["k"] == 6 and r["target"] == "subtype_6class")
        k6_ds = next(r for r in cl_f["clustering_table"] if r["k"] == 6 and r["target"] == "dataset_4source")
        five_fold_records.append({
            "fold": f_idx,
            "n_samples": int(len(df_f)),
            "pca_participation_ratio": pca_f["participation_ratio"],
            "pca_pc1_pc2_var": round(pca_f["pc1_pc2_var"], 4),
            "lda_triage_macro_f1": lda_f["triage_oof_macro_f1"],
            "lda_subtype_macro_f1": lda_f["subtype_oof_macro_f1"],
            "kmeans_k6_subtype_ari": k6_sub["ari"],
            "kmeans_k6_subtype_nmi": k6_sub["nmi"],
            "kmeans_k6_dataset_ari": k6_ds["ari"],
            "kmeans_k6_dataset_nmi": k6_ds["nmi"],
            "silhouette_triage_3class": cl_f["true_label_silhouette_cosine"]["triage_3class"],
            "silhouette_dataset_4source": cl_f["true_label_silhouette_cosine"]["dataset_4source"],
            "mel_fr_total": mc_f["n_mel_false_reassurance_green"],
            "mel_fr_closer_to_nev": mc_f["fr_closer_to_nev_count"],
        })

    five_fold_summary = {
        "n_total_dev_pool": int(sum(r["n_samples"] for r in five_fold_records)),
        "pca_participation_ratio_mean": round(float(np.mean([r["pca_participation_ratio"] for r in five_fold_records])), 2),
        "pca_participation_ratio_std": round(float(np.std([r["pca_participation_ratio"] for r in five_fold_records])), 2),
        "lda_triage_macro_f1_mean": round(float(np.mean([r["lda_triage_macro_f1"] for r in five_fold_records])), 4),
        "lda_triage_macro_f1_std": round(float(np.std([r["lda_triage_macro_f1"] for r in five_fold_records])), 4),
        "lda_subtype_macro_f1_mean": round(float(np.mean([r["lda_subtype_macro_f1"] for r in five_fold_records])), 4),
        "lda_subtype_macro_f1_std": round(float(np.std([r["lda_subtype_macro_f1"] for r in five_fold_records])), 4),
        "kmeans_k6_subtype_ari_mean": round(float(np.mean([r["kmeans_k6_subtype_ari"] for r in five_fold_records])), 4),
        "kmeans_k6_dataset_ari_mean": round(float(np.mean([r["kmeans_k6_dataset_ari"] for r in five_fold_records])), 4),
        "silhouette_triage_mean": round(float(np.mean([r["silhouette_triage_3class"] for r in five_fold_records])), 4),
        "silhouette_dataset_mean": round(float(np.mean([r["silhouette_dataset_4source"] for r in five_fold_records])), 4),
        "all_5fold_melanoma_total": all_mel_total,
        "all_5fold_melanoma_caught": all_mel_caught,
        "all_5fold_melanoma_false_reassurance": all_mel_fr,
        "all_5fold_melanoma_fr_closer_to_nev_count": all_mel_fr_closer_nev,
        "all_5fold_melanoma_fr_closer_to_nev_rate": round(float(all_mel_fr_closer_nev / max(all_mel_fr, 1)), 4),
        "per_fold_metrics": five_fold_records,
    }

    summary = {
        "scope": "Dev Pool All 5 Folds (n = 6,924 within-fold single-basis aggregation + Fold 0 detailed projection)",
        "read_only_audit": True,
        "n_samples": int(len(df_fold)),
        "n_unique_groups": int(df_fold["group_id"].nunique()),
        "embedding_dim": int(embeddings.shape[1]),
        "dataset_counts": df_fold["dataset"].value_counts().to_dict(),
        "pca": {
            "pc1_var": round(pca_res["pc1_var"], 4),
            "pc2_var": round(pca_res["pc2_var"], 4),
            "pc1_pc2_var": round(pca_res["pc1_pc2_var"], 4),
            "participation_ratio": pca_res["participation_ratio"],
            "n_components_50pct": pca_res["n_components_50pct"],
            "n_components_80pct": pca_res["n_components_80pct"],
            "n_components_90pct": pca_res["n_components_90pct"],
            "n_components_95pct": pca_res["n_components_95pct"],
        },
        "honest_lda_5fold_oof": {
            "triage_oof_macro_f1": lda_res["triage_oof_macro_f1"],
            "triage_oof_bal_acc": lda_res["triage_oof_bal_acc"],
            "subtype_oof_macro_f1": lda_res["subtype_oof_macro_f1"],
            "subtype_oof_bal_acc": lda_res["subtype_oof_bal_acc"],
            "holdout_triage_n": int(len(lda_res["holdout_triage_indices"])),
            "holdout_subtype_n": int(len(lda_res["holdout_subtype_indices"])),
        },
        "clustering_table": clust_res["clustering_table"],
        "true_label_silhouette_cosine": clust_res["true_label_silhouette_cosine"],
        "melanoma_centroid_analysis": clust_res["melanoma_centroid_analysis"],
        "five_fold_summary": five_fold_summary,
    }

    with (out / "embedding_audit_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    result = run_embedding_space_audit(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
