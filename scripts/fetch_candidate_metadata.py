#!/usr/bin/env python3
"""Fetch candidate dataset metadata (ISIC full clinical:close-up, Fitzpatrick17k, Google SCIN)."""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "metadata" / "candidates"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "DermaTriage/2.0"}


def fetch_scin() -> None:
    base = "https://storage.googleapis.com/dx-scin-public-data/dataset"
    for fname in ["scin_cases.csv", "scin_labels.csv"]:
        url = f"{base}/{fname}"
        dest = OUT_DIR / fname
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[SCIN] Saved {dest.name} ({dest.stat().st_size} bytes)")
        except Exception as e:
            print(f"[SCIN] Failed {fname}: {e}")


def fetch_isic_all_clinical() -> None:
    query = 'image_type:"clinical: close-up"'
    url = f"https://api.isic-archive.com/api/v2/images/search/?query={urllib.parse.quote(query)}&limit=100"
    rows = []
    page = 1
    while url:
        req = urllib.request.Request(url, headers=HEADERS)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(2)
        for item in data.get("results", []):
            meta = item.get("metadata", {})
            clin = meta.get("clinical", {})
            acq = meta.get("acquisition", {})
            rows.append({
                "isic_id": item.get("isic_id"),
                "copyright_license": item.get("copyright_license"),
                "attribution": item.get("attribution"),
                "patient_id": clin.get("patient_id"),
                "lesion_id": clin.get("lesion_id"),
                "diagnosis_1": clin.get("diagnosis_1"),
                "diagnosis_2": clin.get("diagnosis_2"),
                "diagnosis_3": clin.get("diagnosis_3"),
                "diagnosis_confirm_type": clin.get("diagnosis_confirm_type"),
                "age_approx": clin.get("age_approx"),
                "sex": clin.get("sex"),
                "anatom_site_1": clin.get("anatom_site_1"),
                "pixels_x": acq.get("pixels_x"),
                "pixels_y": acq.get("pixels_y"),
                "image_type": acq.get("image_type"),
            })
        url = data.get("next")
        if page % 15 == 0 or not url:
            print(f"[ISIC] Page {page}: {len(rows)} records")
        page += 1
    df = pd.DataFrame(rows)
    dest = OUT_DIR / "isic_clinical_all.csv"
    df.to_csv(dest, index=False)
    print(f"[ISIC] Saved {dest.name}: {len(df)} rows")


if __name__ == "__main__":
    fetch_scin()
    fetch_isic_all_clinical()
