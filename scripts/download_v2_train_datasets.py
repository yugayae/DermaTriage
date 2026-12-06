#!/usr/bin/env python3
"""Download 6-class training reinforcements: ISIC New (MILK) & Fitzpatrick17k."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request
import pandas as pd
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
META_DIR = ROOT / "data" / "metadata"
CAND_DIR = META_DIR / "candidates"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DermaTriage/2.0"}


def map_isic_6cls(row: pd.Series) -> str:
    s = " ".join(str(row.get(c, "")) for c in ["diagnosis_3", "diagnosis_2", "diagnosis_1"]).lower()
    if "melanoma" in s:
        return "mel"
    if "basal cell" in s:
        return "bcc"
    if "squamous cell" in s:
        return "scc"
    if "actinic" in s or "solar keratosis" in s:
        return "ack"
    if "seborrheic" in s or "solar lentigo" in s:
        return "sek"
    if "nevus" in s or "nevi" in s or "naevus" in s:
        return "nev"
    return "unmapped"


def map_fitz_6cls(lbl: str) -> str:
    s = str(lbl).lower().strip()
    if "melanoma" in s:
        return "mel"
    if "basal cell carcinoma" in s:
        return "bcc"
    if "squamous cell carcinoma" in s:
        return "scc"
    if "actinic keratosis" in s:
        return "ack"
    if "seborrheic keratosis" in s:
        return "sek"
    if "nevus" in s or "nevi" in s or "naevus" in s or "becker" in s:
        return "nev"
    return "unmapped"


def download_and_verify(image_id: str, url: str, dest: Path) -> dict:
    if dest.exists() and dest.stat().st_size > 0:
        data = dest.read_bytes()
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            return {
                "image_id": image_id,
                "status": "ok",
                "size_bytes": len(data),
                "width": w,
                "height": h,
                "sha256": hashlib.sha256(data).hexdigest(),
                "error": "",
            }
        except Exception:
            dest.unlink(missing_ok=True)

    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # Save as clean JPEG if not already valid JPEG
            if dest.suffix.lower() in {".jpg", ".jpeg"}:
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=95)
                out_bytes = buf.getvalue() if im.format != "JPEG" else data
            else:
                out_bytes = data
        dest.write_bytes(out_bytes)
        return {
            "image_id": image_id,
            "status": "ok",
            "size_bytes": len(out_bytes),
            "width": w,
            "height": h,
            "sha256": hashlib.sha256(out_bytes).hexdigest(),
            "error": "",
        }
    except Exception as e:
        return {
            "image_id": image_id,
            "status": "failed",
            "size_bytes": 0,
            "width": 0,
            "height": 0,
            "sha256": "",
            "error": str(e)[:120],
        }


def run_isic_milk() -> None:
    out_dir = RAW_DIR / "isic_milk"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.read_csv(CAND_DIR / "isic_clinical_all.csv")
    with open(META_DIR / "pad_ufes_20.json", "r", encoding="utf-8") as f:
        pad_ids = {x["isic_id"] for x in json.load(f)}
    dl_log = pd.read_csv(META_DIR / "isic_clinical_download_log.csv")
    have = pad_ids | set(dl_log[dl_log["status"] == "downloaded"]["image_id"])

    df_new = df_all[~df_all["isic_id"].isin(have)].copy()
    df_new["subtype_target"] = df_new.apply(map_isic_6cls, axis=1)
    df_target = df_new[df_new["subtype_target"] != "unmapped"].copy().reset_index(drop=True)
    print(f"[ISIC MILK] Target 6-class records to download: {len(df_target)}")

    results = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(
                download_and_verify,
                row["isic_id"],
                f"https://isic-archive.s3.amazonaws.com/images/{row['isic_id']}.jpg",
                out_dir / f"{row['isic_id']}.jpg",
            ): row["isic_id"]
            for _, row in df_target.iterrows()
        }
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results[res["image_id"]] = res
            done += 1
            if done % 500 == 0 or done == len(futs):
                ok_cnt = sum(1 for r in results.values() if r["status"] == "ok")
                print(f"[ISIC MILK] Progress: {done}/{len(futs)} (ok={ok_cnt})")

    res_df = pd.DataFrame(list(results.values()))
    merged = df_target.merge(res_df, left_on="isic_id", right_on="image_id", how="left")
    merged["file_path"] = merged["isic_id"].apply(lambda x: f"data/raw/isic_milk/{x}.jpg")
    merged.to_csv(META_DIR / "isic_milk_manifest.csv", index=False)
    print(f"[ISIC MILK] Saved manifest: {len(merged[merged['status'] == 'ok'])} ok / {len(merged)} total")


def run_fitzpatrick17k() -> None:
    out_dir = RAW_DIR / "fitzpatrick17k_6cls"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_fitz = pd.read_csv(CAND_DIR / "fitzpatrick17k.csv")
    df_fitz["subtype_target"] = df_fitz["label"].apply(map_fitz_6cls)
    df_target = df_fitz[(df_fitz["subtype_target"] != "unmapped") & (df_fitz["url"].notna())].copy().reset_index(drop=True)
    df_target["image_id"] = [f"fitz_{i:05d}_{h[:8]}" for i, h in enumerate(df_target["md5hash"].astype(str))]
    print(f"[Fitzpatrick17k] Target 6-class records with URL: {len(df_target)}")

    results = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(
                download_and_verify,
                row["image_id"],
                str(row["url"]),
                out_dir / f"{row['image_id']}.jpg",
            ): row["image_id"]
            for _, row in df_target.iterrows()
        }
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results[res["image_id"]] = res
            done += 1
            if done % 400 == 0 or done == len(futs):
                ok_cnt = sum(1 for r in results.values() if r["status"] == "ok")
                print(f"[Fitzpatrick17k] Progress: {done}/{len(futs)} (ok={ok_cnt})")

    res_df = pd.DataFrame(list(results.values()))
    merged = df_target.merge(res_df, on="image_id", how="left")
    merged["file_path"] = merged["image_id"].apply(lambda x: f"data/raw/fitzpatrick17k_6cls/{x}.jpg")
    merged.to_csv(META_DIR / "fitzpatrick17k_6cls_manifest.csv", index=False)
    print(f"[Fitzpatrick17k] Saved manifest: {len(merged[merged['status'] == 'ok'])} ok / {len(merged)} total")


if __name__ == "__main__":
    run_isic_milk()
    run_fitzpatrick17k()
