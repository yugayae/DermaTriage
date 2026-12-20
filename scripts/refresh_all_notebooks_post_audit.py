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
                "## 3. Parity Verification `cache_320 vs data/raw/` on the Final 3-Backbone Production Ensemble (`MF-5`)\n\n"
                "> **Methodological Note (`Phase 3 Re-Audit MF-5`):**\n"
                "> - In addition to the single `EfficientNet-B0` baseline, we verified equivalence between `data/cache_320/` and full-resolution `data/raw/` originals on the **final 3-architecture production ensemble (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`, `model.onnx`)** on the `Fold 0` validation split (`n = 1,395`).\n"
                "> - The mean absolute probability difference between cached and original images is only **`mean_abs_prob_diff = 0.0033`** (`Triage ROC-AUC = 0.9765` vs `0.9761`)."
            )
        )
        nb05b.cells.append(
            nbformat.v4.new_code_cell(
                "# Load verification results for the final 3-backbone ensemble (cache_320 vs data/raw/)\n"
                "ens_cache_raw = json.loads((ROOT / 'artifacts' / 'experiments' / 'final_ensemble_cache_vs_raw.json').read_text(encoding='utf-8'))\n"
                "df_ens_cr = pd.DataFrame([\n"
                "    {\n"
                "        'Input Mode (n = 1,395)': 'Cache data/cache_320/ (320x320, JPEG q=95)',\n"
                "        'sub_Macro_F1': ens_cache_raw['cache_320_sub_macro_f1'],\n"
                "        'mel_Recall': ens_cache_raw['cache_320_mel_recall'],\n"
                "        'Triage_ROC_AUC': ens_cache_raw['cache_320_triage_auc'],\n"
                "        'mean_abs_prob_diff (sub / tri)': f\"{ens_cache_raw['mean_abs_prob_diff_subtype']:.4f} / {ens_cache_raw['mean_abs_prob_diff_triage']:.4f}\",\n"
                "    },\n"
                "    {\n"
                "        'Input Mode (n = 1,395)': 'Originals data/raw/ (direct ONNX inference)',\n"
                "        'sub_Macro_F1': ens_cache_raw['raw_sub_macro_f1'],\n"
                "        'mel_Recall': ens_cache_raw['raw_mel_recall'],\n"
                "        'Triage_ROC_AUC': ens_cache_raw['raw_triage_auc'],\n"
                "        'mean_abs_prob_diff (sub / tri)': '0.0000 / 0.0000 (reference)',\n"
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
        "# 06c. Comparing `Linear` vs `MLP` Classifiers: 5-Fold End-to-End, `1920D` Stacking, and `Cluster Bootstrap`\n\n"
        "> **Methodological Note (key scientific takeaway for classifier head design, `MF-1 5-Fold Upgrade`):**\n"
        "> - This notebook consolidates the ablation comparing **`Linear Head` against nonlinear `MLP` heads with hidden layers** across all **5 folds (`n = 6,924`)** and rigorously justifies choosing linear heads and `Soft Voting` in `DermaTriage v1.0`:\n"
        ">   1. **When does an `MLP` hidden layer actually help?** Only when the backbone is frozen (`FE`, `+2.34 pp`), where ImageNet features lack nonlinear adaptation.\n"
        ">   2. **Full `5-Fold End-to-End` in `Full Fine-Tuning` mode (`n = 6,924`):** when `ConvNeXt-Tiny` is fully unfrozen across all 5 folds, `Linear Head` (`sub_Macro_F1 = 0.6648 +/- 0.0241`) and `MLP-256 Head` (`0.6661 +/- 0.0138`) are statistically indistinguishable (`Delta = +0.13 pp`, paired `Cluster Bootstrap 95% CI [-0.67; +0.94] pp`, **`p = 0.7460`**).\n"
        ">   3. **Why do canonical `Soft Voting` and `H0 Linear` outperform deep `MLP H1..H4` over the concatenated `1920D` vector (`5-Fold OOF`)?** Hidden layers over `1920D` inflate head parameters from `17.3k` to `0.49-2.10M`, inducing overfitting so `MLP H1..H4` significantly lag canonical `Soft Voting` (`0.6580` vs **`0.6898`**, gap **`-3.18 pp`**, `p < 0.001`)."
    )
    # Update Cell 4 of 06c to display 5-Fold End-to-End table and use 5-Fold bootstrap key
    nb06c.cells[4].source = nb06c.cells[4].source.replace(
        '("Full FT (Fold 0): MLP-256 - Linear\\n(p = 0.918, noise)", boots["e2e_convnext_full_ft_mlp256_minus_linear_fold0"]),',
        '("5-Fold E2E Full FT: MLP-256 - Linear\\n(p = 0.746, noise: +0.13 pp)", boots["e2e_convnext_full_ft_mlp256_minus_linear_5fold_all"]),',
    ).replace(
        "# Build unified comparison table across all approaches on full 5-Fold OOF (n = 6,924 and clean patient_id slice n = 2,180)",
        "# First display the fair 5-Fold End-to-End comparison for ConvNeXt-Tiny Full FT (Linear vs MLP-256, n = 6,924)\n"
        "e2e5 = abl['end_to_end_convnext_full_ft_5fold']\n"
        "df_e2e5 = pd.DataFrame([\n"
        "    {'5-Fold End-to-End (ConvNeXt-Tiny Full FT)': 'Linear Head (768 -> 6/3)', **e2e5['linear_5fold_all'], 'clean_pid_sub_F1': e2e5['linear_5fold_clean_pid']['subtype_macro_f1']},\n"
        "    {'5-Fold End-to-End (ConvNeXt-Tiny Full FT)': 'MLP-256 Head (768 -> 256 -> 6/3)', **e2e5['mlp_256_5fold_all'], 'clean_pid_sub_F1': e2e5['mlp_256_5fold_clean_pid']['subtype_macro_f1']},\n"
        "])\n"
        "print('Full 5-Fold End-to-End Comparison under Full Fine-Tuning (n = 6,924, p = 0.7460):')\n"
        "display(df_e2e5[['5-Fold End-to-End (ConvNeXt-Tiny Full FT)', 'subtype_macro_f1', 'clean_pid_sub_F1', 'mel_recall', 'triage_macro_f1', 'triage_binary_roc_auc']])\n\n"
        "# Build unified comparison table across all approaches on full 5-Fold OOF (n = 6,924 and clean patient_id slice n = 2,180)",
    )
    nbformat.write(nb06c, p06c)

    # 3. 06d: Update markdown commentary for 15-trial Bayesian Optuna & 5-Fold CV
    p06d = NB_DIR / "06d_optuna_and_5fold_single_models.ipynb"
    nb06d = nbformat.read(p06d, as_version=4)
    nb06d.cells[3].source = (
        "## 3. Stage 2.4b: Per-Backbone Bayesian `Optuna` Tuning (15 Complete Trials x 5 Models, `Full FT`)\n\n"
        "> **Interpretation of Full 15-Trial Optimization (`TPESampler(n_startup_trials=5, multivariate=True)`, `CB-4`):**\n"
        "> - Each of the 5 architectures completed **15 full trials without early loop termination on `PRUNED` trials** (`75` backbone runs total: 5 quasi-random startup trials + 10 multivariate Bayesian `TPE` steps).\n"
        "> - Every architecture discovered its own optimal learning rate (`lr`), regularization (`weight_decay`, `dropout`), triage loss weight (`lambda_triage`), and loss family (`convnext_tiny: Trial #9 -> 0.7472`, `swin_tiny: Trial #7 -> 0.7338`, `dinov2_small: Trial #0 -> 0.7278`, `biomedclip: Trial #9 -> 0.7130`, `effnet_b0: Trial #10 -> 0.7081`)."
    )
    nb06d.cells[5].source = (
        "## 4. Stage 2.4c: Full `5-Fold CV` of All 5 Models with Optuna Hyperparameters (`n = 6,924`)\n\n"
        "> **Final Single-Model Ranking (`5-Fold OOF`, `n = 6,924`):**\n"
        "> 1. **`convnext_tiny` (`Weighted CE`):** 1st place on `sub_Macro_F1 = 0.6686`, `tri_Macro_F1 = 0.7950`, `Triage ROC-AUC = 0.9102`.\n"
        "> 2. **`swin_tiny` (`Weighted CE`):** 2nd place on `sub_Macro_F1 = 0.6634`, `tri_Macro_F1 = 0.7975`, `Triage ROC-AUC = 0.9114`.\n"
        "> 3. **`dinov2_small` (`Weighted CE`):** 3rd place on `sub_Macro_F1 = 0.6544`, `tri_Macro_F1 = 0.7905`, `Triage ROC-AUC = 0.9102`.\n"
        "> 4. **`effnet_b0` (`Weighted CE`):** `sub_Macro_F1 = 0.6305`, `Triage ROC-AUC = 0.8961`.\n"
        "> 5. **`biomedclip` (`Weighted CE`):** `sub_Macro_F1 = 0.6177`, `Triage ROC-AUC = 0.8938`."
    )
    nbformat.write(nb06d, p06d)

    # 4. 06e: Refresh markdown numbers for 25-combination Fusion winner
    p06e = NB_DIR / "06e_ensemble_fusion_and_cpu_latency.ipynb"
    nb06e = nbformat.read(p06e, as_version=4)
    nb06e.cells[0].source = (
        "# 06e. Ensemble Fusion Matrix (`25 Combinations`) and the Quality vs CPU Latency Trade-off\n\n"
        "> **Methodological Note (notebook purpose):**\n"
        "> - Presents **Stage 2.5 — exhaustive evaluation of all 25 `Soft Voting` combinations** on `5-Fold OOF` (`n = 6,924`): `5` single models, all `10` pairs, and all `10` triplets.\n"
        "> - The final ensemble **`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`** (`sub_Macro_F1 = 0.6898` on full pool / **`0.7353`** on clean `patient_id` pool, `+9.93 pp` over `Baseline`, `Triage ROC-AUC = 0.9216` / **`0.9305`**) is selected on the Pareto frontier: highest accuracy within the production CPU latency budget (`106.05 ms <= 250 ms`)."
    )
    nbformat.write(nb06e, p06e)

    # 5. 07a: Update calibration markdown and add Soft Glasgow Logit Shift table & curve
    p07a = NB_DIR / "07a_temperature_scaling_and_thresholds.ipynb"
    nb07a = nbformat.read(p07a, as_version=4)
    nb07a.cells[0].source = (
        "# 07a. Probability Calibration (`Temperature Scaling`), Triage Thresholds, and `Soft Glasgow Logit Shift`\n\n"
        "> **Methodological Note (notebook purpose):**\n"
        "> - Covers **probability calibration of the winning ensemble** (`ConvNeXt-Tiny + Swin-Tiny + DINOv2-Small`) and **mathematical selection of clinical triage thresholds (`Red / Yellow / Green`)** strictly on `Dev Pool OOF` (`n = 6,924`):\n"
        ">   1. Reliability diagrams before and after out-of-fold `Temperature Scaling` (`T_sub = 0.8262 +/- 0.0329`, `T_tri = 0.8583 +/- 0.0445`), reducing `ECE` by 5-7x (`0.0725 -> 0.0096` and `0.0504 -> 0.0103`).\n"
        ">   2. Sensitivity/specificity curves across threshold $\\tau_{\\text{mal}}$ (`0.15..0.60`) and robustness analysis under prevalence shift (`Prior Shift 1%..20%`).\n"
        ">   3. Validation of the **`Soft Glasgow Logit Shift` hypothesis**: continuously adding Glasgow checklist points to the malignant triage logit prior to `Softmax` ($\\tilde{z}_{\\text{red}} = z_{\\text{red}} + \\alpha \\cdot G$)."
    )
    if len(nb07a.cells) == 8:
        nb07a.cells.append(
            nbformat.v4.new_markdown_cell(
                "## 6. Continuous Shift of Classifier 2 Logits via Glasgow Checklist (`Soft Glasgow Logit Shift`)\n\n"
                "> **How the Glasgow checklist modulates the second classifier (`Classifier 2: Triage`):**\n"
                "> 1. After the convolutional and transformer backbones (`ConvNeXt + Swin + DINOv2`), the second linear classifier (`triage_head`) outputs 3 raw triage logits: $z_{\\text{tri}} = (z_{\\text{green}}, z_{\\text{yellow}}, z_{\\text{red}})$.\n"
                "> 2. **Before the final `Softmax`**, the Glasgow checklist score $G \\in \\{0, \\dots, 9\\}$ is added with weight $\\alpha = 0.45$ directly to the malignant risk logit:\n"
                ">    $$\\tilde{z}_{\\text{red}} = z_{\\text{red}} + \\alpha \\cdot G, \\qquad \\tilde{z}_{\\text{yellow}} = z_{\\text{yellow}} + 0.35\\,\\alpha \\cdot \\mathbb{I}[G \\ge 1]$$\n"
                ">    *(Mathematically equivalent to feeding Glasgow score $G$ as an auxiliary feature into the second linear classifier prior to `Softmax`).*\n"
                "> 3. **Next, `Softmax` is applied**, converting the shifted logits $\\tilde{z}_{\\text{tri}}$ into posterior triage probabilities $\\tilde{P}(\\text{triage} \\mid \\text{image}, G)$."
            )
        )
        nb07a.cells.append(
            nbformat.v4.new_code_cell(
                "# Load Soft Glasgow Logit Shift evaluation results from stage2_6_calibration_and_thresholds.json\n"
                "df_vlad = pd.DataFrame(s26['vladimir_soft_glasgow_logit_shift'])\n"
                "display(df_vlad)\n\n"
                "# Plot melanoma sensitivity gain and False-Reassurance drop as Glasgow score G increases (0..5)\n"
                "fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.3))\n"
                "axes[0].plot(df_vlad['glasgow_score'], df_vlad['melanoma_red_recall_full_pool']*100, '-o', color='#dc2626', lw=2.2, label='Melanoma Red Recall (full pool, %)')\n"
                "axes[0].plot(df_vlad['glasgow_score'], df_vlad['melanoma_red_recall_clean_pid']*100, '-s', color='#16a34a', lw=2.2, label='Melanoma Red Recall (patient_id pool, %)')\n"
                "axes[0].set_title('Melanoma Sensitivity Gain under Soft Glasgow Shift (alpha=0.45)')\n"
                "axes[0].set_xlabel('Glasgow Checklist Score (G)')\n"
                "axes[0].set_ylabel('Red Zone Sensitivity (%)')\n"
                "axes[0].legend()\n"
                "axes[0].grid(alpha=0.3)\n\n"
                "axes[1].plot(df_vlad['glasgow_score'], df_vlad['melanoma_green_frr_full_pool']*100, '-o', color='#f59e0b', lw=2.2, label='False-Reassurance mel->Green (full pool, %)')\n"
                "axes[1].plot(df_vlad['glasgow_score'], df_vlad['melanoma_green_frr_clean_pid']*100, '-s', color='#2563eb', lw=2.2, label='False-Reassurance mel->Green (patient_id pool, %)')\n"
                "axes[1].set_title('Reduction in Missed Melanomas in Green Zone (Soft Glasgow Shift)')\n"
                "axes[1].set_xlabel('Glasgow Checklist Score (G)')\n"
                "axes[1].set_ylabel('Share of mel in Green Zone (%)')\n"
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
            "\n\n# Display 5-fold single-basis audit summary across all n = 6,924 images (per-fold unified basis)\n"
            "if 'five_fold_summary' in summary:\n"
            "    print('\\n=== 5-Fold Single-Basis Audit Summary (all 5 folds, n = 6,924) ===')\n"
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
