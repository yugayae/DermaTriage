"""Fair Zero-Shot Local VLM Benchmark (v2): MedGemma 2 E4B (Ollama Q4, describe-first)
vs DermaTriage v1.0 ONNX on BOTH Internal Test (n=367) and Stanford DDI (n=656).

Key fairness fixes over v1:
1. NO constrained `format: JSON_SCHEMA` forcing the class token first (which broke reasoning and
   caused mode collapse into `sek`).
2. Describe-first clinical prompt: VLM describes visual features (1-2 sentences) and differential
   diagnosis BEFORE emitting a final JSON block at the end.
3. Full unambiguous class names (`melanoma`, `melanocytic_nevus`, `basal_cell_carcinoma`,
   `squamous_cell_carcinoma`, `actinic_keratosis`, `seborrheic_keratosis`) so `mel` is never
   confused with `melanocytic nevus`.
4. Supports both `--dataset internal` (367) and `--dataset ddi` (656), with incremental resume.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERNAL_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "internal_test.csv"
DDI_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "external_test_ddi.csv"
ONNX_INT_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test" / "internal_test_predictions.csv"
ONNX_DDI_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi" / "ddi_predictions.csv"
OUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation" / "vlm_medgemma2_fair_v2"

SUBTYPE_CLASSES = ["bcc", "scc", "ack", "sek", "mel", "nev"]
SUBTYPE_TO_IDX = {c: i for i, c in enumerate(SUBTYPE_CLASSES)}
TRIAGE_CLASSES = ["malignant", "precancer", "benign"]
TRIAGE_TO_IDX = {c: i for i, c in enumerate(TRIAGE_CLASSES)}

FULL_TO_CODE = {
    "basal_cell_carcinoma": "bcc",
    "basal cell carcinoma": "bcc",
    "bcc": "bcc",
    "squamous_cell_carcinoma": "scc",
    "squamous cell carcinoma": "scc",
    "scc": "scc",
    "actinic_keratosis": "ack",
    "actinic keratosis": "ack",
    "ack": "ack",
    "seborrheic_keratosis": "sek",
    "seborrheic keratosis": "sek",
    "sek": "sek",
    "melanoma": "mel",
    "mel": "mel",
    "melanocytic_nevus": "nev",
    "melanocytic nevus": "nev",
    "nevus": "nev",
    "nev": "nev",
    "other_malignant": "unmapped",
    "other_benign": "unmapped",
    "unmapped": "unmapped",
}

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

PROMPT_INTERNAL = (
    "You are an expert clinical dermatologist evaluating a clinical smartphone photo of a skin lesion.\n"
    "Analyze the image step by step:\n"
    "1. Visual features (1-2 sentences: color, borders, asymmetry, surface texture).\n"
    "2. Clinical differential diagnosis (1 sentence).\n"
    "3. On the final line, output ONLY a single valid JSON object with exact keys:\n"
    '   - "diagnosis": one of ["basal_cell_carcinoma", "squamous_cell_carcinoma", "melanoma", '
    '"actinic_keratosis", "seborrheic_keratosis", "melanocytic_nevus"]\n'
    '   - "triage": one of ["malignant", "precancer", "benign"] '
    "(note: basal_cell_carcinoma, squamous_cell_carcinoma, melanoma -> malignant; "
    "actinic_keratosis -> precancer; seborrheic_keratosis, melanocytic_nevus -> benign)\n"
    '   - "zone": one of ["red", "yellow", "green"] '
    '(red = urgent referral / suspected cancer, yellow = routine consult / precancer / uncertain, green = low-risk benign)\n'
    '   - "p_malignant": number in [0.0, 1.0] estimating probability that this lesion is malignant.\n'
)

PROMPT_DDI = (
    "You are an expert clinical dermatologist evaluating a clinical photo of a skin lesion "
    "(which may be a common or rare dermatological condition across any Fitzpatrick skin tone I-VI).\n"
    "Analyze the image step by step:\n"
    "1. Visual features (1-2 sentences: color, borders, asymmetry, surface texture).\n"
    "2. Clinical differential diagnosis (1 sentence).\n"
    "3. On the final line, output ONLY a single valid JSON object with exact keys:\n"
    '   - "diagnosis": one of ["basal_cell_carcinoma", "squamous_cell_carcinoma", "melanoma", '
    '"actinic_keratosis", "seborrheic_keratosis", "melanocytic_nevus", "other_malignant", "other_benign"]\n'
    '   - "triage": one of ["malignant", "precancer", "benign"]\n'
    '   - "zone": one of ["red", "yellow", "green"] '
    '(red = urgent referral / suspected malignancy, yellow = routine consult / precancer / uncertain, green = low-risk benign)\n'
    '   - "p_malignant": number in [0.0, 1.0] estimating probability that this lesion is malignant.\n'
)


def _encode_image_b64(img_path: Path, max_side: int = 512) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Robustly extract the last JSON object from free-form VLM output."""
    matches = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and ("diagnosis" in obj or "triage" in obj or "p_malignant" in obj):
                return obj
        except Exception:
            continue
    return {}


def _query_ollama_fair(model_name: str, prompt: str, img_b64: str, timeout: int = 120) -> Tuple[str, Dict[str, Any], float]:
    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 280},
        "messages": [
            {"role": "user", "content": prompt, "images": [img_b64]},
        ],
    }
    t0 = time.perf_counter()
    resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    content = resp.json()["message"].get("content", "")
    parsed = _extract_json_block(content)
    return content, parsed, lat_ms


def _normalize_prediction(parsed: Dict[str, Any], raw_text: str, allow_other: bool) -> Dict[str, Any]:
    raw_diag = str(parsed.get("diagnosis", "")).strip().lower().replace("-", "_")
    code = FULL_TO_CODE.get(raw_diag, None)
    if code is None:
        # Fallback keyword match in raw_diag or raw_text
        low = (raw_diag + " " + raw_text).lower()
        if "melanoma" in low and "nevus" not in raw_diag:
            code = "mel"
        elif "basal cell" in low or "bcc" in low:
            code = "bcc"
        elif "squamous cell" in low or "scc" in low:
            code = "scc"
        elif "actinic" in low:
            code = "ack"
        elif "seborrheic" in low:
            code = "sek"
        elif "nevus" in low or "naevus" in low:
            code = "nev"
        else:
            code = "unmapped" if allow_other else "nev"

    raw_tri = str(parsed.get("triage", "")).strip().lower()
    if raw_tri not in TRIAGE_TO_IDX:
        if code in ("bcc", "scc", "mel") or raw_diag == "other_malignant":
            raw_tri = "malignant"
        elif code == "ack":
            raw_tri = "precancer"
        else:
            raw_tri = "benign"

    raw_zone = str(parsed.get("zone", "")).strip().lower()
    if raw_zone not in ("red", "yellow", "green"):
        raw_zone = "red" if raw_tri == "malignant" else ("yellow" if raw_tri == "precancer" else "green")

    try:
        p_mal = float(np.clip(float(parsed.get("p_malignant", 0.5)), 0.0, 1.0))
    except Exception:
        p_mal = 0.8 if raw_tri == "malignant" else (0.3 if raw_tri == "precancer" else 0.1)

    return {
        "vlm_raw_diagnosis": raw_diag or "parse_fallback",
        "vlm_pred_subtype": code,
        "vlm_pred_triage": raw_tri,
        "vlm_triage_zone": raw_zone,
        "vlm_prob_malignant": round(p_mal, 4),
        "json_parsed_ok": bool(parsed),
    }


def _compute_internal_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    y_sub = df["true_subtype"].map(SUBTYPE_TO_IDX).values
    p_sub = df["vlm_pred_subtype"].map(lambda x: SUBTYPE_TO_IDX.get(x, SUBTYPE_TO_IDX["nev"])).values
    y_tri = df["true_triage"].map(TRIAGE_TO_IDX).values
    p_tri = df["vlm_pred_triage"].map(TRIAGE_TO_IDX).values
    y_mal = (y_tri == TRIAGE_TO_IDX["malignant"]).astype(int)
    p_mal = df["vlm_prob_malignant"].astype(float).values
    z = df["vlm_triage_zone"].values

    mel_m = y_sub == SUBTYPE_TO_IDX["mel"]
    mal_m = y_tri == TRIAGE_TO_IDX["malignant"]
    ben_m = y_tri == TRIAGE_TO_IDX["benign"]

    prec, rec, f1c, sup = precision_recall_fscore_support(y_sub, p_sub, labels=list(range(6)), zero_division=0)
    return {
        "n_samples": int(len(df)),
        "json_parse_rate_pct": round(100.0 * float(df["json_parsed_ok"].mean()), 2),
        "subtype_macro_f1": round(float(f1_score(y_sub, p_sub, labels=list(range(6)), average="macro", zero_division=0)), 4),
        "subtype_balanced_acc": round(float(balanced_accuracy_score(y_sub, p_sub)), 4),
        "mel_recall_argmax": round(float(recall_score(mel_m, p_sub == SUBTYPE_TO_IDX["mel"], zero_division=0)), 4),
        "triage_macro_f1": round(float(f1_score(y_tri, p_tri, labels=[0, 1, 2], average="macro", zero_division=0)), 4),
        "triage_roc_auc": round(float(roc_auc_score(y_mal, p_mal)), 4),
        "triage_pr_auc": round(float(average_precision_score(y_mal, p_mal)), 4),
        "brier_malignant": round(float(brier_score_loss(y_mal, p_mal)), 4),
        "melanoma_red_recall": {"k": int(np.sum(mel_m & (z == "red"))), "n": int(np.sum(mel_m)), "rate": round(float(np.mean(z[mel_m] == "red")), 4)},
        "melanoma_non_green_recall": {"k": int(np.sum(mel_m & (z != "green"))), "n": int(np.sum(mel_m)), "rate": round(float(np.mean(z[mel_m] != "green")), 4)},
        "malignant_red_recall": {"k": int(np.sum(mal_m & (z == "red"))), "n": int(np.sum(mal_m)), "rate": round(float(np.mean(z[mal_m] == "red")), 4)},
        "malignant_green_frr": {"k": int(np.sum(mal_m & (z == "green"))), "n": int(np.sum(mal_m)), "rate": round(float(np.mean(z[mal_m] == "green")), 4)},
        "benign_non_red_spec": {"k": int(np.sum(ben_m & (z != "red"))), "n": int(np.sum(ben_m)), "rate": round(float(np.mean(z[ben_m] != "red")), 4)},
        "benign_green_rate": {"k": int(np.sum(ben_m & (z == "green"))), "n": int(np.sum(ben_m)), "rate": round(float(np.mean(z[ben_m] == "green")), 4)},
        "zone_distribution": {zk: int(np.sum(z == zk)) for zk in ["red", "yellow", "green"]},
        "per_class": {c: {"support": int(sup[i]), "precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4), "f1": round(float(f1c[i]), 4)} for i, c in enumerate(SUBTYPE_CLASSES)},
        "confusion_matrix_subtype": confusion_matrix(y_sub, p_sub, labels=list(range(6))).tolist(),
        "latency_steady_mean_ms": round(float(df["vlm_latency_ms"].iloc[1:].mean()) if len(df) > 1 else float(df["vlm_latency_ms"].mean()), 1),
    }


def _compute_ddi_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    y_mal = (df["true_triage"] == "malignant").astype(int).values
    p_mal = df["vlm_prob_malignant"].astype(float).values
    z = df["vlm_triage_zone"].values
    mel_m = (df["true_subtype"] == "mel").values
    mal_m = y_mal == 1
    ben_m = (df["true_triage"] == "benign").values

    df_map = df[df["true_subtype"].isin(SUBTYPE_CLASSES)]
    df_ood = df[~df["true_subtype"].isin(SUBTYPE_CLASSES)]

    by_fst = {}
    for st_code, lbl in [(12, "FST I-II (Light)"), (34, "FST III-IV (Medium)"), (56, "FST V-VI (Dark)")]:
        g = df[df["skin_tone"].astype(int) == st_code]
        ym = (g["true_triage"] == "malignant").astype(int).values
        pm = g["vlm_prob_malignant"].astype(float).values
        zg = g["vlm_triage_zone"].values
        by_fst[lbl] = {
            "n": int(len(g)),
            "triage_roc_auc": round(float(roc_auc_score(ym, pm)), 4),
            "malignant_red_recall": round(float(np.mean(zg[ym == 1] == "red")), 4),
            "malignant_green_frr": round(float(np.mean(zg[ym == 1] == "green")), 4),
            "benign_non_red_spec": round(float(np.mean(zg[g["true_triage"].values == "benign"] != "red")), 4),
        }

    return {
        "n_samples": int(len(df)),
        "json_parse_rate_pct": round(100.0 * float(df["json_parsed_ok"].mean()), 2),
        "all_656_triage_roc_auc": round(float(roc_auc_score(y_mal, p_mal)), 4),
        "all_656_triage_pr_auc": round(float(average_precision_score(y_mal, p_mal)), 4),
        "mapped_341_triage_roc_auc": round(float(roc_auc_score((df_map["true_triage"] == "malignant").astype(int), df_map["vlm_prob_malignant"])), 4),
        "unmapped_315_triage_roc_auc": round(float(roc_auc_score((df_ood["true_triage"] == "malignant").astype(int), df_ood["vlm_prob_malignant"])), 4),
        "melanoma_red_recall": {"k": int(np.sum(mel_m & (z == "red"))), "n": int(np.sum(mel_m)), "rate": round(float(np.mean(z[mel_m] == "red")), 4)},
        "melanoma_non_green_recall": {"k": int(np.sum(mel_m & (z != "green"))), "n": int(np.sum(mel_m)), "rate": round(float(np.mean(z[mel_m] != "green")), 4)},
        "malignant_red_recall": {"k": int(np.sum(mal_m & (z == "red"))), "n": int(np.sum(mal_m)), "rate": round(float(np.mean(z[mal_m] == "red")), 4)},
        "malignant_green_frr": {"k": int(np.sum(mal_m & (z == "green"))), "n": int(np.sum(mal_m)), "rate": round(float(np.mean(z[mal_m] == "green")), 4)},
        "benign_non_red_spec": {"k": int(np.sum(ben_m & (z != "red"))), "n": int(np.sum(ben_m)), "rate": round(float(np.mean(z[ben_m] != "red")), 4)},
        "zone_distribution": {zk: int(np.sum(z == zk)) for zk in ["red", "yellow", "green"]},
        "by_fitzpatrick_skin_tone": by_fst,
        "latency_steady_mean_ms": round(float(df["vlm_latency_ms"].iloc[1:].mean()) if len(df) > 1 else float(df["vlm_latency_ms"].mean()), 1),
    }


def run_dataset(dataset_key: str, model_name: str, limit: int = 0) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    is_ddi = (dataset_key == "ddi")
    src_csv = DDI_CSV if is_ddi else INTERNAL_CSV
    out_csv = OUT_DIR / f"{dataset_key}_vlm_fair_v2_predictions.csv"
    out_json = OUT_DIR / f"{dataset_key}_vlm_fair_v2_summary.json"
    prompt = PROMPT_DDI if is_ddi else PROMPT_INTERNAL

    df_src = pd.read_csv(src_csv)
    if limit > 0:
        df_src = df_src.head(limit).copy()

    done_map: Dict[str, Dict[str, Any]] = {}
    if out_csv.exists():
        for rec in pd.read_csv(out_csv).to_dict(orient="records"):
            done_map[str(rec["image_id"])] = rec
        print(f"[VLM Fair v2 | {dataset_key}] Resuming from {len(done_map)}/{len(df_src)}...", flush=True)

    rows: List[Dict[str, Any]] = list(done_map.values())
    t0 = time.time()
    n_new = 0

    for idx, r in enumerate(df_src.itertuples(index=False), start=1):
        iid = str(r.image_id)
        if iid in done_map:
            continue

        img_b64 = _encode_image_b64(PROJECT_ROOT / str(r.file_path), max_side=512)
        try:
            raw_txt, parsed, lat_ms = _query_ollama_fair(model_name, prompt, img_b64)
        except Exception as exc:
            print(f"[VLM Fair v2 | {dataset_key}] Error on {iid}: {exc} — retrying...", flush=True)
            time.sleep(2)
            raw_txt, parsed, lat_ms = _query_ollama_fair(model_name, prompt, img_b64)

        norm = _normalize_prediction(parsed, raw_txt, allow_other=is_ddi)
        row = {
            "image_id": iid,
            "dataset": str(r.dataset),
            "file_path": str(r.file_path),
            "true_subtype": str(r.subtype),
            "true_triage": str(r.triage_3class),
            "skin_tone": int(r.skin_tone) if is_ddi else -1,
            **norm,
            "vlm_response_text": raw_txt.replace("\n", " ")[:400],
            "vlm_latency_ms": round(lat_ms, 1),
        }
        rows.append(row)
        done_map[iid] = row
        n_new += 1

        if n_new % 15 == 0 or len(done_map) == len(df_src):
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            el = time.time() - t0
            rate = n_new / max(el, 1e-3)
            rem = (len(df_src) - len(done_map)) / max(rate, 1e-3)
            print(
                f"[VLM Fair v2 | {dataset_key}] {len(done_map)}/{len(df_src)} ({100*len(done_map)/len(df_src):.1f}%) | "
                f"last={lat_ms:.0f}ms ({norm['vlm_pred_subtype']}/{norm['vlm_triage_zone']}/p={norm['vlm_prob_malignant']}) | ETA {rem/60:.1f}m",
                flush=True,
            )

    df_out = pd.DataFrame(rows)
    order = {str(i): k for k, i in enumerate(df_src["image_id"].astype(str))}
    df_out = df_out[df_out["image_id"].astype(str).isin(order)].copy()
    df_out["_o"] = df_out["image_id"].astype(str).map(order)
    df_out = df_out.sort_values("_o").drop(columns=["_o"]).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)

    if len(df_out) >= 20:
        metrics = _compute_ddi_metrics(df_out) if is_ddi else _compute_internal_metrics(df_out)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"model": model_name, "dataset": dataset_key, "metrics": metrics}, f, indent=2, ensure_ascii=False)
        print(f"\n=== FAIR VLM v2 SUMMARY ({dataset_key}, n={len(df_out)}) ===", flush=True)
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="both", choices=["internal", "ddi", "both"])
    parser.add_argument("--model", type=str, default="medgemma2")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.dataset in ("internal", "both"):
        run_dataset("internal", args.model, args.limit)
    if args.dataset in ("ddi", "both"):
        run_dataset("ddi", args.model, args.limit)


if __name__ == "__main__":
    main()
