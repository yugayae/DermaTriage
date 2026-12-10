"""Fair Zero-Shot Cloud VLM Benchmark: OpenAI GPT-4.1-mini (or GPT-4o) vs DermaTriage ONNX
on Internal Test (n=367) and Stanford DDI (n=656).

Uses the exact same describe-first clinical prompts, class taxonomy, and evaluation metrics
as scripts/run_vlm_medgemma2_benchmark.py so comparisons are 100% apples-to-apples.
Reads OPENAI_API_KEY from environment, .env, or 12.env (never logs or prints the secret).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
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
    f1_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERNAL_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "internal_test.csv"
DDI_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "external_test_ddi.csv"
ONNX_INT_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_internal_test" / "internal_test_predictions.csv"
ONNX_DDI_CSV = PROJECT_ROOT / "artifacts" / "evaluation" / "phase4_external_ddi" / "ddi_predictions.csv"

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

# Approximate per-1M-token USD prices (input, output)
MODEL_PRICING = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5.4": (2.50, 15.00),
}

SYSTEM_PROMPT = (
    "You are a dermatology research assistant participating in an academic benchmark on anonymized "
    "public medical datasets (PAD-UFES-20, ISIC, MED-NODE, Stanford DDI). "
    "This output is strictly for offline research evaluation and is NOT medical advice for any real patient. "
    "Always provide your best visual research classification in the requested format."
)

PROMPT_INTERNAL = (
    "Evaluate this anonymized clinical photograph of a skin lesion for an academic dermatology benchmark.\n"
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
    "(red = urgent referral / suspected cancer, yellow = routine consult / precancer / uncertain, green = low-risk benign)\n"
    '   - "p_malignant": number in [0.0, 1.0] estimating probability that this lesion is malignant.\n'
)

PROMPT_DDI = (
    "Evaluate this anonymized clinical photograph of a skin lesion for an academic dermatology benchmark "
    "(which may be a common or rare dermatological condition across any Fitzpatrick skin tone I-VI).\n"
    "Analyze the image step by step:\n"
    "1. Visual features (1-2 sentences: color, borders, asymmetry, surface texture).\n"
    "2. Clinical differential diagnosis (1 sentence).\n"
    "3. On the final line, output ONLY a single valid JSON object with exact keys:\n"
    '   - "diagnosis": one of ["basal_cell_carcinoma", "squamous_cell_carcinoma", "melanoma", '
    '"actinic_keratosis", "seborrheic_keratosis", "melanocytic_nevus", "other_malignant", "other_benign"]\n'
    '   - "triage": one of ["malignant", "precancer", "benign"]\n'
    '   - "zone": one of ["red", "yellow", "green"] '
    "(red = urgent referral / suspected malignancy, yellow = routine consult / precancer / uncertain, green = low-risk benign)\n"
    '   - "p_malignant": number in [0.0, 1.0] estimating probability that this lesion is malignant.\n'
)


def _load_openai_api_key(env_file: Optional[str] = None) -> str:
    """Safely load OPENAI_API_KEY without ever printing it."""
    candidates: List[Path] = []
    if env_file:
        candidates.append(PROJECT_ROOT / env_file)
    candidates.extend([PROJECT_ROOT / "12.env", PROJECT_ROOT / ".env"])

    for p in candidates:
        if not p.exists():
            continue
        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("OPENAI_API_KEY", "GPT_API_KEY", "API_KEY") and v.startswith("sk-"):
                    return v
            elif line.startswith("sk-"):
                return line

    env_val = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_val:
        return env_val
    raise RuntimeError("OpenAI API key not found in 12.env, .env, or OPENAI_API_KEY environment variable.")


def _encode_image_b64(img_path: Path, max_side: int = 320) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_block(text: str) -> Dict[str, Any]:
    matches = re.findall(r"\{[^{}]*\}", text, flags=re.DOTALL)
    for m in reversed(matches):
        try:
            obj = json.loads(m)
            if isinstance(obj, dict) and ("diagnosis" in obj or "triage" in obj or "p_malignant" in obj):
                return obj
        except Exception:
            continue
    return {}


def _parse_response(text: str) -> Tuple[str, str, str, float, bool]:
    obj = _extract_json_block(text)
    if obj:
        raw_diag = str(obj.get("diagnosis", "")).strip().lower().replace("-", "_").replace(" ", "_")
        sub = FULL_TO_CODE.get(raw_diag, FULL_TO_CODE.get(raw_diag.replace("_", " "), ""))
        tri = str(obj.get("triage", "")).strip().lower()
        zone = str(obj.get("zone", "")).strip().lower()
        try:
            p_mal = float(np.clip(float(obj.get("p_malignant", 0.5)), 0.0, 1.0))
        except Exception:
            p_mal = 0.5
        if sub in ("bcc", "scc", "mel") and tri not in TRIAGE_TO_IDX:
            tri = "malignant"
        elif sub == "ack" and tri not in TRIAGE_TO_IDX:
            tri = "precancer"
        elif sub in ("sek", "nev") and tri not in TRIAGE_TO_IDX:
            tri = "benign"
        if tri not in TRIAGE_TO_IDX:
            tri = "malignant" if p_mal >= 0.5 else "benign"
        if zone not in ("red", "yellow", "green"):
            zone = "red" if tri == "malignant" else ("yellow" if tri == "precancer" else "green")
        if not sub:
            sub = "unmapped"
        return sub, tri, zone, p_mal, True

    return "parse_fail", "malignant", "yellow", 0.5, False


def _query_openai(
    api_key: str,
    model: str,
    img_path: Path,
    prompt: str,
    max_side: int = 320,
    max_retries: int = 4,
    reasoning_effort: Optional[str] = None,
) -> Dict[str, Any]:
    b64 = _encode_image_b64(img_path, max_side=max_side)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    is_gpt5 = model.startswith("gpt-5") or model.startswith("o1") or model.startswith("o3") or model.startswith("o4")
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"},
                    },
                ],
            },
        ],
    }
    if is_gpt5:
        payload["max_completion_tokens"] = 600
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    else:
        payload["temperature"] = 0.0
        payload["max_tokens"] = 280

    last_err = ""
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"] or ""
                usage = data.get("usage") or {}
                comp_details = usage.get("completion_tokens_details") or {}
                sub, tri, zone, p_mal, ok = _parse_response(content)
                return {
                    "vlm_subtype": sub,
                    "vlm_triage": tri,
                    "vlm_zone": zone,
                    "vlm_p_mal": round(p_mal, 4),
                    "vlm_parse_ok": ok,
                    "vlm_latency_ms": round(dt_ms, 1),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                    "reasoning_tokens": int(comp_details.get("reasoning_tokens", 0)),
                    "vlm_raw_text": content.replace("\n", " ")[:450],
                    "http_status": 200,
                }
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            # Fatal client error (e.g., 401 invalid key, 402/429 insufficient quota, 404 bad model)
            raise RuntimeError(f"OpenAI API error HTTP {resp.status_code}: {resp.text[:250]}")
        except requests.RequestException as exc:
            last_err = str(exc)
            time.sleep(min(15.0, 2.0 * (2**attempt)))

    return {
        "vlm_subtype": "api_error",
        "vlm_triage": "malignant",
        "vlm_zone": "yellow",
        "vlm_p_mal": 0.5,
        "vlm_parse_ok": False,
        "vlm_latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "vlm_raw_text": last_err[:300],
        "http_status": -1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["internal", "ddi"], default="internal")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--max-side", type=int, default=320)
    parser.add_argument("--limit", type=int, default=0, help="If >0, run only first N images (dry-run)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reasoning-effort", default=None, help="Optional reasoning_effort for gpt-5 (minimal/low/medium)")
    parser.add_argument("--dry-run", action="store_true", help="Do not overwrite full benchmark CSV")
    args = parser.parse_args()

    api_key = _load_openai_api_key(args.env_file)
    model_slug = args.model.replace(".", "_").replace("-", "_")
    out_dir = PROJECT_ROOT / "artifacts" / "evaluation" / f"vlm_openai_{model_slug}"
    out_dir.mkdir(parents=True, exist_ok=True)

    is_internal = args.dataset == "internal"
    df_meta = pd.read_csv(INTERNAL_CSV if is_internal else DDI_CSV)
    prompt = PROMPT_INTERNAL if is_internal else PROMPT_DDI
    out_csv = out_dir / (
        f"{args.dataset}_dryrun.csv" if args.dry_run else f"{args.dataset}_openai_{model_slug}_predictions.csv"
    )

    if args.limit > 0:
        if is_internal and "subtype" in df_meta.columns:
            df_run = df_meta.groupby("subtype", group_keys=False).head(1).head(args.limit).copy()
        else:
            df_run = df_meta.head(args.limit).copy()
    else:
        df_run = df_meta.copy()

    done_map: Dict[str, Dict[str, Any]] = {}
    if out_csv.exists() and not args.dry_run:
        prev = pd.read_csv(out_csv)
        for _, r in prev.iterrows():
            if bool(r.get("vlm_parse_ok", False)):
                done_map[str(r["image_id"])] = r.to_dict()
        print(f"Resuming {args.dataset}: {len(done_map)}/{len(df_run)} already completed.", flush=True)

    todo_rows = [row for _, row in df_run.iterrows() if str(row["image_id"]) not in done_map]
    print(
        f"Running OpenAI `{args.model}` on `{args.dataset}`: {len(todo_rows)} images "
        f"(max_side={args.max_side}, workers={args.workers})...",
        flush=True,
    )

    def _process(row_dict: Dict[str, Any]) -> Dict[str, Any]:
        img_path = PROJECT_ROOT / str(row_dict["file_path"])
        res = _query_openai(
            api_key,
            args.model,
            img_path,
            prompt,
            max_side=args.max_side,
            reasoning_effort=args.reasoning_effort,
        )
        sub_val = str(row_dict.get("subtype", row_dict.get("subtype_id", "unmapped")))
        tri_val = str(row_dict.get("triage_3class", row_dict.get("triage_zone", "")))
        out = {
            "image_id": str(row_dict["image_id"]),
            "dataset": str(row_dict.get("dataset", args.dataset)),
            "true_subtype": sub_val,
            "true_triage": tri_val,
            "true_malignant": int(tri_val == "malignant"),
        }
        if "skin_tone" in row_dict:
            out["skin_tone"] = row_dict["skin_tone"]
        out.update(res)
        return out

    completed = list(done_map.values())
    t_start = time.perf_counter()

    if args.workers <= 1 or len(todo_rows) <= 5:
        for idx, row in enumerate(todo_rows, 1):
            rec = _process(row.to_dict())
            completed.append(rec)
            if args.dry_run or idx % 20 == 0 or idx == len(todo_rows):
                print(
                    f"  [{idx}/{len(todo_rows)}] {rec['image_id']} | true={rec['true_subtype']}/{rec['true_triage']} "
                    f"-> pred={rec['vlm_subtype']}/{rec['vlm_zone']} (p_mal={rec['vlm_p_mal']:.2f}, "
                    f"tok={rec['prompt_tokens']}+{rec['completion_tokens']}, {rec['vlm_latency_ms']:.0f}ms, ok={rec['vlm_parse_ok']})",
                    flush=True,
                )
            if not args.dry_run and idx % 20 == 0:
                pd.DataFrame(completed).to_csv(out_csv, index=False)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_process, row.to_dict()) for row in todo_rows]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                completed.append(rec)
                if idx % 25 == 0 or idx == len(todo_rows):
                    elapsed = time.perf_counter() - t_start
                    rate = idx / max(elapsed, 1e-6)
                    eta = (len(todo_rows) - idx) / max(rate, 1e-6)
                    print(
                        f"  [{len(completed)}/{len(df_run)}] done | rate={rate:.2f} img/s | ETA={eta:.0f}s",
                        flush=True,
                    )
                    if not args.dry_run:
                        pd.DataFrame(completed).to_csv(out_csv, index=False)

    df_out = pd.DataFrame(completed)
    df_out.to_csv(out_csv, index=False)

    in_tok = int(df_out["prompt_tokens"].sum())
    out_tok = int(df_out["completion_tokens"].sum())
    p_in, p_out = MODEL_PRICING.get(args.model, (0.40, 1.60))
    actual_usd = (in_tok / 1e6) * p_in + (out_tok / 1e6) * p_out
    n_done = max(len(df_out), 1)
    proj_1023_usd = actual_usd * (1023.0 / n_done)

    print("\n=== TOKEN & COST SUMMARY ===", flush=True)
    print(f"Images processed: {len(df_out)} | Parse OK: {int(df_out['vlm_parse_ok'].sum())}/{len(df_out)}", flush=True)
    print(f"Avg tokens/image: prompt={in_tok/n_done:.1f}, completion={out_tok/n_done:.1f}", flush=True)
    print(f"Actual cost ({len(df_out)} imgs): ${actual_usd:.5f}", flush=True)
    print(f"Projected cost for all 1,023 imgs: ${proj_1023_usd:.3f}", flush=True)

    if not args.dry_run and len(df_out) >= 100:
        y_mal = df_out["true_malignant"].values
        p_mal = df_out["vlm_p_mal"].values
        auc = float(roc_auc_score(y_mal, p_mal))
        pr_auc = float(average_precision_score(y_mal, p_mal))
        mal_mask = y_mal == 1
        mal_frr = float((df_out.loc[mal_mask, "vlm_zone"] == "green").mean())
        mel_mask = df_out["true_subtype"] == "mel"
        mel_frr = float((df_out.loc[mel_mask, "vlm_zone"] == "green").mean()) if mel_mask.sum() > 0 else float("nan")
        summary: Dict[str, Any] = {
            "dataset": args.dataset,
            "model": args.model,
            "n_images": int(len(df_out)),
            "parse_ok_rate": round(float(df_out["vlm_parse_ok"].mean()), 4),
            "triage_roc_auc": round(auc, 4),
            "triage_pr_auc": round(pr_auc, 4),
            "malignant_green_frr": round(mal_frr, 4),
            "malignant_green_n": int((df_out.loc[mal_mask, "vlm_zone"] == "green").sum()),
            "malignant_total": int(mal_mask.sum()),
            "melanoma_green_frr": round(mel_frr, 4) if not np.isnan(mel_frr) else None,
            "melanoma_green_n": int((df_out.loc[mel_mask, "vlm_zone"] == "green").sum()) if mel_mask.sum() > 0 else 0,
            "melanoma_total": int(mel_mask.sum()),
            "mean_latency_ms": round(float(df_out["vlm_latency_ms"].mean()), 1),
            "total_prompt_tokens": in_tok,
            "total_completion_tokens": out_tok,
            "estimated_cost_usd": round(actual_usd, 4),
        }
        if is_internal:
            valid = df_out["vlm_subtype"].isin(SUBTYPE_CLASSES)
            y_true_sub = [SUBTYPE_TO_IDX[c] for c in df_out["true_subtype"]]
            y_pred_sub = [SUBTYPE_TO_IDX[c] if c in SUBTYPE_TO_IDX else 5 for c in df_out["vlm_subtype"]]
            summary["subtype_macro_f1"] = round(float(f1_score(y_true_sub, y_pred_sub, average="macro")), 4)
            summary["subtype_balanced_acc"] = round(float(balanced_accuracy_score(y_true_sub, y_pred_sub)), 4)
            y_true_tri = [TRIAGE_TO_IDX[c] for c in df_out["true_triage"]]
            y_pred_tri = [TRIAGE_TO_IDX[c] if c in TRIAGE_TO_IDX else 0 for c in df_out["vlm_triage"]]
            summary["triage_macro_f1"] = round(float(f1_score(y_true_tri, y_pred_tri, average="macro")), 4)
        else:
            mapped = df_out["true_subtype"].isin(SUBTYPE_CLASSES)
            if mapped.sum() > 0:
                summary["mapped_n"] = int(mapped.sum())
                summary["mapped_triage_roc_auc"] = round(
                    float(roc_auc_score(df_out.loc[mapped, "true_malignant"], df_out.loc[mapped, "vlm_p_mal"])), 4
                )
            ood = ~mapped
            if ood.sum() > 0:
                summary["ood_n"] = int(ood.sum())
                summary["ood_triage_roc_auc"] = round(
                    float(roc_auc_score(df_out.loc[ood, "true_malignant"], df_out.loc[ood, "vlm_p_mal"])), 4
                )
            if "skin_tone" in df_out.columns:
                fst = {}
                for tone in sorted(df_out["skin_tone"].dropna().unique()):
                    sub_df = df_out[df_out["skin_tone"] == tone]
                    if sub_df["true_malignant"].nunique() == 2:
                        fst[str(tone)] = {
                            "n": int(len(sub_df)),
                            "auc": round(float(roc_auc_score(sub_df["true_malignant"], sub_df["vlm_p_mal"])), 4),
                            "mal_frr": round(
                                float((sub_df.loc[sub_df["true_malignant"] == 1, "vlm_zone"] == "green").mean()), 4
                            ),
                        }
                summary["by_fitzpatrick"] = fst

        sum_path = out_dir / f"{args.dataset}_openai_{model_slug}_summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved summary -> {sum_path}", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
