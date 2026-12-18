#!/usr/bin/env python3
"""One-command reproducible bootstrap for DermaTriage v1.0 on a new machine.

Restores everything excluded from the lightweight handover archive / GitHub repository:
1. Creates .env from .env.example (if absent).
2. Installs Python dependencies from pyproject.toml (optional with --skip-install).
3. Downloads and SHA-256-verifies model weights & embeddings from GitHub Release
   (or a custom HTTPS / Google Drive URL via --weights-url, or a local zip via --weights-zip).
4. Downloads the 4 open datasets referenced by data/splits/v2/ (7,291 images total):
   - PAD-UFES-20 (2,298 images, ISIC Archive / S3)
   - ISIC Clinical (79 images, ISIC Archive / S3)
   - ISIC MILK (4,744 images, ISIC Archive / S3)
   - MED-NODE (170 images, University of Groningen)
   Optionally downloads Stanford DDI when --ddi-sas is supplied.
5. Builds the 320x320 training cache (data/cache_320/) from data/raw/.
6. Runs a smoke check of OnnxPredictor + pytest to confirm end-to-end readiness.

Usage:
    python scripts/setup_project.py
    python scripts/setup_project.py --check-only
    python scripts/setup_project.py --weights-url "https://drive.google.com/file/d/<ID>/view?usp=sharing"
    python scripts/setup_project.py --weights-zip path/to/dermatriage-v1.0-weights.zip
    python scripts/setup_project.py --ddi-sas "sv=2019-02-02&..."
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "configs" / "release_manifest.json"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits" / "v2"
META_DIR = PROJECT_ROOT / "data" / "metadata"
HEADERS = {"User-Agent": "DermaTriage-Setup/1.0"}


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_release_manifest() -> Dict[str, Any]:
    """Load configs/release_manifest.json."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Release manifest not found at {MANIFEST_PATH}. "
            "Run scripts/package_release.py on the source workstation first."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def ensure_env_file() -> None:
    """Create .env from .env.example if .env does not exist yet."""
    env_path = PROJECT_ROOT / ".env"
    example_path = PROJECT_ROOT / ".env.example"
    if env_path.exists():
        print("[1/6] .env already exists — keeping your local configuration.")
        return
    if example_path.exists():
        shutil.copy2(example_path, env_path)
        print("[1/6] Created .env from .env.example (fill TELEGRAM_BOT_TOKEN before launching the bot).")
    else:
        print("[1/6] WARNING: .env.example not found; skipping .env creation.")


def install_dependencies(install_miniapp: bool = False) -> None:
    """Install Python dependencies defined in pyproject.toml."""
    print("\n[2/6] Installing Python dependencies from pyproject.toml...")
    cmd = [sys.executable, "-m", "pip", "install", "-e", ".[ml,serve,bot,notebooks,dev]"]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    if install_miniapp and (PROJECT_ROOT / "miniapp" / "package.json").exists():
        npm_bin = shutil.which("npm")
        if npm_bin:
            print("      Installing Mini App dependencies (npm ci)...")
            subprocess.run([npm_bin, "ci"], cwd=PROJECT_ROOT / "miniapp", check=True)
        else:
            print("      npm not found on PATH — skipping miniapp/node_modules (dist/ is already prebuilt).")


def check_weights_status(manifest: Dict[str, Any], verify_hash: bool = False) -> Tuple[List[str], List[str]]:
    """Return (present_files, missing_or_corrupt_files) relative paths from release_manifest."""
    present: List[str] = []
    missing: List[str] = []
    for entry in manifest.get("files", []):
        rel = entry["path"]
        p = PROJECT_ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            missing.append(rel)
            continue
        if verify_hash and entry.get("sha256"):
            if sha256_file(p).lower() != entry["sha256"].lower():
                missing.append(rel)
                continue
        present.append(rel)
    return present, missing


def _is_google_drive_url(url: str) -> bool:
    return "drive.google.com" in url or "docs.google.com" in url


def _extract_gdrive_id(url: str) -> Optional[str]:
    for pat in (r"/file/d/([a-zA-Z0-9_-]+)", r"[?&]id=([a-zA-Z0-9_-]+)"):
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _download_file_with_progress(url: str, dest: Path) -> None:
    """Download a direct HTTPS URL or a Google Drive URL with streaming progress."""
    if _is_google_drive_url(url):
        print("      Detected Google Drive link — downloading via gdown...")
        try:
            import gdown  # type: ignore
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown  # type: ignore

        file_id = _extract_gdrive_id(url)
        if file_id:
            out = gdown.download(id=file_id, output=str(dest), quiet=False)
        else:
            out = gdown.download(url=url, output=str(dest), quiet=False, fuzzy=True)
        if not out or not dest.exists() or dest.stat().st_size == 0:
            raise RuntimeError("Google Drive download failed (check link sharing permissions or quota).")
        return

    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        t0 = time.time()
        last_print = 0.0
        with open(dest, "wb") as f:
            while chunk := resp.read(1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_print >= 1.5 or (total and downloaded >= total):
                    last_print = now
                    mb = downloaded / (1024 * 1024)
                    speed = mb / max(now - t0, 0.1)
                    if total > 0:
                        tot_mb = total / (1024 * 1024)
                        pct = (downloaded / total) * 100.0
                        print(f"      Downloading: {mb:6.1f} / {tot_mb:6.1f} MB ({pct:5.1f}%) | {speed:4.1f} MB/s")
                    else:
                        print(f"      Downloading: {mb:6.1f} MB | {speed:4.1f} MB/s")


def _safe_extract_zip(zip_path: Path, dest_root: Path) -> None:
    """Extract zip safely while blocking Zip Slip path traversal."""
    root_resolved = dest_root.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (dest_root / member.filename).resolve()
            if not str(target).startswith(str(root_resolved) + os.sep):
                raise ValueError(f"Unsafe path in zip archive: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def restore_weights(
    manifest: Dict[str, Any],
    weights_url: Optional[str] = None,
    weights_zip: Optional[Path] = None,
    skip_hash: bool = False,
) -> None:
    """Download/extract model weights and verify SHA-256 checksums."""
    present, missing = check_weights_status(manifest, verify_hash=False)
    if not missing:
        print(f"\n[3/6] All {len(present)} weight & embedding files are already present — skipping download.")
        return

    print(f"\n[3/6] Restoring {len(missing)} missing weight/embedding files...")
    expected_sha = str(manifest.get("weights_sha256", "")).strip().lower()

    if weights_zip is not None:
        zip_path = Path(weights_zip).resolve()
        if not zip_path.exists():
            raise FileNotFoundError(f"Local weights zip not found: {zip_path}")
        print(f"      Using local weights archive: {zip_path}")
        if not skip_hash and len(expected_sha) == 64:
            actual = sha256_file(zip_path).lower()
            if actual != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {zip_path.name}: expected {expected_sha}, got {actual}")
            print("      SHA-256 verified OK.")
        _safe_extract_zip(zip_path, PROJECT_ROOT)
    else:
        url = (weights_url or manifest.get("weights_default_url", "")).strip()
        if not url:
            raise ValueError("No weights URL provided and configs/release_manifest.json has empty weights_default_url.")
        print(f"      Source URL: {url}")
        with tempfile.TemporaryDirectory(prefix="dermatriage_weights_") as tmpdir:
            tmp_zip = Path(tmpdir) / manifest.get("weights_archive_name", "dermatriage-v1.0-weights.zip")
            try:
                _download_file_with_progress(url, tmp_zip)
            except urllib.error.HTTPError as exc:
                raise RuntimeError(
                    f"HTTP {exc.code} while downloading weights from {url}.\n"
                    "Make sure the GitHub Release asset is published, or pass --weights-url <URL> / --weights-zip <PATH>."
                ) from exc

            if not skip_hash and len(expected_sha) == 64:
                print("      Verifying SHA-256 checksum...")
                actual = sha256_file(tmp_zip).lower()
                if actual != expected_sha:
                    raise ValueError(f"Weights archive SHA-256 mismatch: expected {expected_sha}, got {actual}")
                print("      SHA-256 verified OK.")

            print("      Extracting weights into artifacts/...")
            _safe_extract_zip(tmp_zip, PROJECT_ROOT)

    _, still_missing = check_weights_status(manifest, verify_hash=not skip_hash)
    if still_missing:
        raise RuntimeError(f"Weight verification failed for: {still_missing}")
    print("[+] All weights restored and verified.")


def _load_split_image_records() -> List[Dict[str, str]]:
    """Collect unique (image_id, dataset, file_path) records from dev_pool_5fold.csv and internal_test.csv."""
    import csv

    records: Dict[str, Dict[str, str]] = {}
    for split_name in ("dev_pool_5fold.csv", "internal_test.csv"):
        csv_path = SPLITS_DIR / split_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Required split file missing: {csv_path}")
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel = row["file_path"].replace("\\", "/").strip()
                records[rel] = {
                    "image_id": row["image_id"].strip(),
                    "dataset": row["dataset"].strip(),
                    "file_path": rel,
                }
    return list(records.values())


def _build_url_lookup() -> Dict[str, str]:
    """Build exact image_id -> source_url map from local metadata manifests."""
    import csv

    urls: Dict[str, str] = {}

    pad_json = META_DIR / "pad_ufes_20.json"
    if pad_json.exists():
        items = json.loads(pad_json.read_text(encoding="utf-8"))
        for item in items:
            iid = str(item.get("isic_id", "")).strip()
            url = item.get("files", {}).get("full", {}).get("url")
            if iid and url:
                urls[iid] = str(url)

    isic_csv = META_DIR / "isic_clinical_manifest.csv"
    if isic_csv.exists():
        with open(isic_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                iid = row.get("image_id", "").strip()
                url = row.get("source_url", "").strip()
                if iid and url:
                    urls[iid] = url

    return urls


def _download_single_image(url: str, dest: Path, retries: int = 3) -> Tuple[str, str]:
    """Download one image atomically with retries. Returns (status, error_msg)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "skipped", ""

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) < 256:
                raise ValueError(f"Suspiciously small payload ({len(data)} bytes)")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "downloaded", ""
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                return "failed", str(exc)[:140]
            time.sleep(0.8 * attempt)
    return "failed", "unreachable"


def download_open_datasets(workers: int = 12, ddi_sas: str = "", include_fitzpatrick: bool = False) -> None:
    """Download all 4 open datasets referenced by data/splits/v2/ (plus optional DDI/Fitzpatrick)."""
    print("\n[4/6] Checking & downloading open datasets (PAD-UFES-20, ISIC Clinical, ISIC MILK, MED-NODE)...")
    records = _load_split_image_records()
    url_map = _build_url_lookup()

    mednode_missing = [r for r in records if r["dataset"] == "mednode" and not (PROJECT_ROOT / r["file_path"]).exists()]
    if mednode_missing:
        print(f"      MED-NODE: {len(mednode_missing)} files missing — running scripts/download_mednode.py...")
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "download_mednode.py")], cwd=PROJECT_ROOT, check=True)
    else:
        print("      MED-NODE (170 images): already present.")

    isic_tasks: List[Tuple[str, Path]] = []
    already_ok = 0
    for r in records:
        if r["dataset"] == "mednode":
            continue
        dest = PROJECT_ROOT / r["file_path"]
        if dest.exists() and dest.stat().st_size > 0:
            already_ok += 1
            continue
        iid = r["image_id"]
        url = url_map.get(iid) or f"https://isic-archive.s3.amazonaws.com/images/{iid}.jpg"
        isic_tasks.append((url, dest))

    if not isic_tasks:
        print(f"      ISIC pools (PAD-UFES-20 + ISIC Clinical + ISIC MILK): all {already_ok} images already present.")
    else:
        print(
            f"      ISIC pools: {already_ok} already present, downloading {len(isic_tasks)} images "
            f"with {workers} workers..."
        )
        t0 = time.time()
        ok_cnt = 0
        fail_cnt = 0
        first_errors: List[str] = []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_download_single_image, url, dest): dest.name for url, dest in isic_tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                status, err = fut.result()
                if status in ("downloaded", "skipped"):
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                    if len(first_errors) < 5:
                        first_errors.append(f"{futs[fut]}: {err}")
                if i % 250 == 0 or i == len(isic_tasks):
                    print(
                        f"      Progress: {i:4d}/{len(isic_tasks)} | ok={ok_cnt} | failed={fail_cnt} "
                        f"| elapsed={time.time() - t0:.1f}s"
                    )

        if fail_cnt > 0:
            print(f"      WARNING: {fail_cnt} images failed to download. Sample errors: {first_errors}")
            print("               Re-run `python scripts/setup_project.py --skip-install` to retry failed files.")

    # Optional: Stanford DDI (requires personal Stanford AIMI SAS token)
    ddi_dir = PROJECT_ROOT / "data" / "raw" / "ddi"
    ddi_count = len(list(ddi_dir.glob("*.png"))) if ddi_dir.exists() else 0
    if ddi_count >= 656:
        print(f"      Stanford DDI: all {ddi_count} PNG images already present.")
    elif ddi_sas.strip():
        print("      Stanford DDI: downloading with provided --ddi-sas token...")
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "download_ddi_azure.py"), "--sas", ddi_sas.strip()],
            cwd=PROJECT_ROOT,
            check=True,
        )
    else:
        print(
            "      Stanford DDI: skipped (requires personal Stanford AIMI SAS token; pass --ddi-sas to download).\n"
            "                    Note: API/Bot and 24/25 notebooks work without DDI, and 09b has saved metrics."
        )

    # Optional: Fitzpatrick17k OOD stress-test images
    if include_fitzpatrick:
        fitz_dir = PROJECT_ROOT / "data" / "ood_benchmark" / "fitzpatrick17k_full_6cls"
        existing_fitz = len(list(fitz_dir.glob("*.jpg"))) if fitz_dir.exists() else 0
        if existing_fitz >= 550:
            print(f"      Fitzpatrick17k OOD: {existing_fitz} images already present.")
        else:
            print("      Fitzpatrick17k OOD: downloading via scripts/download_v2_train_datasets.py...")
            subprocess.run(
                [sys.executable, "-c", "from scripts.download_v2_train_datasets import run_fitzpatrick17k; run_fitzpatrick17k()"],
                cwd=PROJECT_ROOT,
                check=False,
            )


def build_cache_320() -> None:
    """Build 320x320 training cache from data/raw/ if incomplete."""
    cache_dir = PROJECT_ROOT / "data" / "cache_320"
    n_cached = len(list(cache_dir.glob("*.jpg"))) if cache_dir.exists() else 0
    if n_cached >= 6924:
        print(f"\n[5/6] data/cache_320/ already complete ({n_cached} images) — skipping.")
        return

    print(f"\n[5/6] Building data/cache_320/ ({n_cached}/6924 present) via scripts/build_image_cache.py...")
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "build_image_cache.py")], cwd=PROJECT_ROOT, check=True)


def run_verification() -> None:
    """Verify ONNX bundle loading, FastAPI/DB initialization, sample inference, and pytest suite."""
    print("\n[6/6] Running end-to-end verification (OnnxPredictor + FastAPI/DB + pytest)...")
    smoke_code = (
        "from pathlib import Path; "
        "from backend.app.main import app; "
        "from backend.app.db.database import init_db; "
        "init_db(); "
        "print('      FastAPI + DB init OK:', app.title, app.version); "
        "from ml.inference.predictor import OnnxPredictor; "
        "p = OnnxPredictor(Path('artifacts/models/smartphone_clinical')); "
        "print('      ONNX bundle OK:', p.profile, '| classes:', len(p.classes), '| k-NN:', p.knn_index is not None); "
        "sample = next(Path('data/raw/pad_ufes_20').glob('*.jpg'), None); "
        "res = p.predict_bytes(sample.read_bytes()) if sample else None; "
        "print('      Sample inference:', sample.name, res.status, res.predicted_class_id, res.confidence, f'{res.latency_ms}ms') if res else print('      Sample inference skipped (no raw sample).')"
    )
    subprocess.run([sys.executable, "-c", smoke_code], cwd=PROJECT_ROOT, check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_ROOT, check=True)


def print_status_report(manifest: Dict[str, Any]) -> None:
    """Print read-only readiness summary without modifying anything."""
    print("=" * 72)
    print(" DermaTriage v1.0 — Environment & Assets Status Check")
    print("=" * 72)
    print(f" .env present            : {(PROJECT_ROOT / '.env').exists()}")
    present_w, missing_w = check_weights_status(manifest, verify_hash=False)
    print(f" Weight files            : {len(present_w)}/{len(present_w) + len(missing_w)} present")
    if missing_w:
        print(f"   Missing weights       : {missing_w}")

    records = _load_split_image_records()
    by_ds: Dict[str, Tuple[int, int]] = {}
    for r in records:
        ds = r["dataset"]
        ok = (PROJECT_ROOT / r["file_path"]).exists()
        cur_ok, cur_tot = by_ds.get(ds, (0, 0))
        by_ds[ds] = (cur_ok + int(ok), cur_tot + 1)
    for ds, (ok, tot) in sorted(by_ds.items()):
        print(f" Dataset {ds:15s} : {ok:4d}/{tot:4d} images")

    ddi_dir = PROJECT_ROOT / "data" / "raw" / "ddi"
    ddi_cnt = len(list(ddi_dir.glob("*.png"))) if ddi_dir.exists() else 0
    print(f" Dataset stanford_ddi    : {ddi_cnt:4d}/ 656 images (optional external test)")

    cache_dir = PROJECT_ROOT / "data" / "cache_320"
    cache_cnt = len(list(cache_dir.glob("*.jpg"))) if cache_dir.exists() else 0
    print(f" Cache data/cache_320    : {cache_cnt:4d}/6924 images")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap DermaTriage v1.0 weights, open datasets, cache, and tests.")
    parser.add_argument("--check-only", action="store_true", help="Only print status of weights/datasets/cache and exit.")
    parser.add_argument("--weights-url", type=str, default=None, help="Override weights zip URL (HTTPS or Google Drive).")
    parser.add_argument("--weights-zip", type=Path, default=None, help="Use a local weights zip instead of downloading.")
    parser.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 verification for custom weight archives.")
    parser.add_argument("--ddi-sas", type=str, default=os.environ.get("DDI_SAS_QUERY", ""), help="Optional Stanford DDI SAS query.")
    parser.add_argument("--include-fitzpatrick", action="store_true", help="Also download Fitzpatrick17k OOD images.")
    parser.add_argument("--install-miniapp", action="store_true", help="Also run `npm ci` inside miniapp/.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel threads for ISIC image downloads.")
    parser.add_argument("--skip-install", action="store_true", help="Skip `pip install`.")
    parser.add_argument("--skip-weights", action="store_true", help="Skip downloading/extracting weights.")
    parser.add_argument("--skip-datasets", action="store_true", help="Skip downloading open datasets.")
    parser.add_argument("--skip-cache", action="store_true", help="Skip building data/cache_320/.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip ONNX smoke test and pytest.")
    args = parser.parse_args()

    manifest = load_release_manifest()
    if args.check_only:
        print_status_report(manifest)
        return

    print("=" * 72)
    print(" DermaTriage v1.0 — Reproducible Project Bootstrap")
    print("=" * 72)

    ensure_env_file()
    if not args.skip_install:
        install_dependencies(install_miniapp=args.install_miniapp)
    else:
        print("\n[2/6] Skipping pip install (--skip-install).")

    if not args.skip_weights:
        restore_weights(
            manifest,
            weights_url=args.weights_url,
            weights_zip=args.weights_zip,
            skip_hash=args.skip_hash,
        )
    else:
        print("\n[3/6] Skipping weights restoration (--skip-weights).")

    if not args.skip_datasets:
        download_open_datasets(
            workers=args.workers,
            ddi_sas=args.ddi_sas,
            include_fitzpatrick=args.include_fitzpatrick,
        )
    else:
        print("\n[4/6] Skipping dataset downloads (--skip-datasets).")

    if not args.skip_cache:
        build_cache_320()
    else:
        print("\n[5/6] Skipping cache_320 build (--skip-cache).")

    if not args.skip_verify:
        run_verification()
    else:
        print("\n[6/6] Skipping verification (--skip-verify).")

    print("\n" + "=" * 72)
    print(" [OK] DermaTriage v1.0 setup complete!")
    print(" Next steps:")
    print("   1. Put your TELEGRAM_BOT_TOKEN in .env (optional for API-only / notebooks).")
    print("   2. Run API + Bot:  start_dermatriage.bat  (or uvicorn backend.app.main:app)")
    print("   3. Open notebooks: jupyter lab notebooks/")
    print("=" * 72)


if __name__ == "__main__":
    main()
