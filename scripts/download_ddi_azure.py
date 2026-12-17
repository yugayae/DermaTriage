#!/usr/bin/env python3
"""Download Stanford DDI Dataset from official Azure Blob Storage using a user-provided SAS token.

Because Stanford AIMI requires accepting the dataset license individually and issues
time-limited Azure SAS tokens, no SAS token is hardcoded in this repository.

Usage:
    python scripts/download_ddi_azure.py --sas "sv=2019-02-02&sr=c&sig=..."
    # or via environment variable:
    DDI_SAS_QUERY="sv=..." python scripts/download_ddi_azure.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time
from typing import Tuple
import urllib.request
import xml.etree.ElementTree as ET

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw" / "ddi"
BASE_URL = "https://aimistanforddatasets01.blob.core.windows.net/ddidiversedermatologyimages"


def download_blob(blob_name: str, sas_query: str) -> Tuple[str, bool, int]:
    """Download a single blob from the Stanford DDI Azure container."""
    blob_url = f"{BASE_URL}/{blob_name}?{sas_query}"
    dest_path = TARGET_DIR / blob_name
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return blob_name, True, dest_path.stat().st_size

    try:
        req = urllib.request.Request(blob_url, headers={"User-Agent": "DermaTriage-Downloader/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)
        return blob_name, True, len(data)
    except Exception as e:
        print(f"[-] Error downloading {blob_name}: {e}")
        return blob_name, False, 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Stanford DDI dataset using a Stanford AIMI Azure SAS token.")
    parser.add_argument(
        "--sas",
        type=str,
        default=os.environ.get("DDI_SAS_QUERY", ""),
        help="Azure Blob SAS query string obtained from Stanford AIMI (without leading '?').",
    )
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel download workers.")
    args = parser.parse_args()

    sas_query = args.sas.strip().lstrip("?")
    if not sas_query:
        print("=" * 80)
        print(" Stanford DDI requires a personal Azure SAS token from Stanford AIMI:")
        print("   https://stanfordaimi.azurewebsites.net/datasets/35866158-8196-48d8-87bf-50dca81df965")
        print(" Pass the token via --sas \"sv=...\" or set the DDI_SAS_QUERY environment variable.")
        print(" Note: Notebook 09b already includes saved evaluation outputs even without raw DDI images.")
        print("=" * 80)
        sys.exit(1)

    print("=" * 80)
    print(" Downloading Stanford DDI Dataset from Azure Blob Storage")
    print(f" Target Directory: {TARGET_DIR}")
    print("=" * 80)

    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    # 1. List Blobs
    print("[*] Querying container blob listing...")
    list_url = f"{BASE_URL}?restype=container&comp=list&{sas_query}"
    req = urllib.request.Request(list_url, headers={"User-Agent": "DermaTriage-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_content = resp.read()

    root = ET.fromstring(xml_content)
    blobs = [b.find("Name").text for b in root.findall(".//Blob") if b.find("Name") is not None]
    print(f"[+] Discovered {len(blobs)} files in container.\n")

    # 2. Multithreaded Download
    t0 = time.time()
    total_bytes = 0
    success_count = 0

    print(f"[*] Downloading {len(blobs)} files with {args.workers} parallel workers...")
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_blob, b, sas_query): b for b in blobs}
        for i, fut in enumerate(as_completed(futures), 1):
            _, ok, size = fut.result()
            if ok:
                success_count += 1
                total_bytes += size
            if i % 100 == 0 or i == len(blobs):
                print(
                    f"    Progress: {i}/{len(blobs)} files "
                    f"({total_bytes / (1024 * 1024):.1f} MB, {time.time() - t0:.1f}s)..."
                )

    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print(f"[+] Download complete: {success_count}/{len(blobs)} files downloaded successfully.")
    print(
        f"    Total Volume: {total_bytes / (1024 * 1024):.2f} MB in {elapsed:.1f}s "
        f"({total_bytes / (1024 * 1024) / max(elapsed, 0.1):.2f} MB/s)"
    )
    print(f"    Metadata CSV: {TARGET_DIR / 'ddi_metadata.csv'} (exists: {(TARGET_DIR / 'ddi_metadata.csv').exists()})")
    print(f"    Image files: {len(list(TARGET_DIR.glob('*.png')))} PNG files verified.")
    print("=" * 80)


if __name__ == "__main__":
    main()
