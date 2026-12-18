#!/usr/bin/env python3
"""Build clean portable release archives for DermaTriage v1.0.

Produces two archives inside release_dist/ (gitignored) and updates configs/release_manifest.json:
1. release_dist/dermatriage-v1.0-weights.zip
   - Production ONNX ensemble + k-NN index + manifest.yaml
   - 4 minimal fold_0_best.pt checkpoints needed to re-run notebooks 05b and 08b
   - 3 OOF embedding archives (s24c_*) needed to re-run Stage 2.6 / 3.5 scripts
   Upload this single file to GitHub Release tag `v1.0.0`.

2. release_dist/DermaTriage_v1.0_project.zip
   - Clean handover archive (~180 MB): full source code, all 25 executed notebooks
     (viewable immediately without re-running), docs & DS13 slides, splits, metadata,
     compact OOD benchmark (~10 MB), experiment CSV/JSON/PNG summaries, and setup_project.py.
   - Strictly excludes secrets (.env), agent settings (.agents/, AGENTS.md), .git/,
     node_modules/, raw datasets, image caches, and heavy weight binaries.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RELEASE_DIR = PROJECT_ROOT / "release_dist"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "release_manifest.json"

DEFAULT_REPO = "yugayae/DermaTriage"
DEFAULT_TAG = "v1.0.0"
WEIGHTS_ZIP_NAME = "dermatriage-v1.0-weights.zip"
PROJECT_ZIP_NAME = "DermaTriage_v1.0_project.zip"

WEIGHT_FILES = [
    "artifacts/models/smartphone_clinical/model.onnx",
    "artifacts/models/smartphone_clinical/knn_index.npz",
    "artifacts/models/smartphone_clinical/manifest.yaml",
    "artifacts/experiments/exp01_baseline_effnet_b0_ce_basic/fold_0_best.pt",
    "artifacts/experiments/s24c_convnext_tiny_5fold/fold_0_best.pt",
    "artifacts/experiments/s24c_swin_tiny_5fold/fold_0_best.pt",
    "artifacts/experiments/s24c_dinov2_small_5fold/fold_0_best.pt",
    "artifacts/experiments/s24c_convnext_tiny_5fold/oof_embeddings.npz",
    "artifacts/experiments/s24c_swin_tiny_5fold/oof_embeddings.npz",
    "artifacts/experiments/s24c_dinov2_small_5fold/oof_embeddings.npz",
]

# Top-level directories and files excluded from the portable project archive
EXCLUDED_TOP_LEVEL = {
    ".git",
    ".agents",
    ".venv",
    "venv",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "release_dist",
    "scratch",
    "tmp",
    "temp",
    "__pycache__",
    "AGENTS.md",
    ".env",
    "dermatriage_dev.db",
}

EXCLUDED_REL_PREFIXES = (
    "data/raw/",
    "data/cache_320/",
    "data/cache_320_autocrop/",
    "data/cache_320_autocrop_v2/",
    "data/ood_benchmark/fitzpatrick17k_full_6cls/",
    "miniapp/node_modules/",
    "artifacts/experiments/autocrop_pretraining_08d/cache_raw_320/",
    "artifacts/experiments/autocrop_pretraining_08d/cache_autocrop_320/",
)

EXCLUDED_EXACT_REL_PATHS = {
    "docs/DermaTriage_v1_Defense_Short.pptx",
    "docs/SPEAKER_SCRIPT_AND_QA.md",
    "artifacts/models/smartphone_clinical/model.onnx",
    "artifacts/models/smartphone_clinical/knn_index.npz",
}

EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}

EXCLUDED_EXTENSIONS = {
    ".pt",
    ".pth",
    ".onnx",
    ".ckpt",
    ".safetensors",
    ".pyc",
    ".pyo",
    ".log",
    ".tmp",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
}


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 4 MB streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def should_include_in_project_zip(rel_posix: str) -> bool:
    """Return True if a project-relative POSIX path belongs in the clean handover archive."""
    parts = rel_posix.split("/")
    if not parts or parts[0] in EXCLUDED_TOP_LEVEL:
        return False

    if any(p in EXCLUDED_DIR_NAMES for p in parts[:-1]):
        return False

    if rel_posix in EXCLUDED_EXACT_REL_PATHS:
        return False

    # Never pack any .env secret file (keep .env.example)
    filename = parts[-1]
    if filename == ".env" or (filename.startswith(".env.") and filename != ".env.example"):
        return False

    # Never pack raw SQLite / Postgres dumps (keep Optuna .db studies inside artifacts/experiments/optuna/)
    if filename.endswith((".sqlite", ".sqlite3")) or (filename.endswith(".db") and "optuna" not in rel_posix):
        return False

    for prefix in EXCLUDED_REL_PREFIXES:
        if rel_posix.startswith(prefix):
            return False

    suffix = Path(filename).suffix.lower()
    if suffix in EXCLUDED_EXTENSIONS:
        return False

    # Exclude large oof_embeddings.npz (delivered via weights zip); keep tiny pca_and_lda_arrays.npz
    if filename == "oof_embeddings.npz":
        return False

    return True


def build_weights_archive(repo: str, tag: str) -> Path:
    """Create release_dist/dermatriage-v1.0-weights.zip and update configs/release_manifest.json."""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    weights_zip = RELEASE_DIR / WEIGHTS_ZIP_NAME

    missing = [rel for rel in WEIGHT_FILES if not (PROJECT_ROOT / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Cannot build weights archive; missing required files: {missing}")

    print(f"[1/2] Building weights archive: {weights_zip}")
    included_meta = []
    with zipfile.ZipFile(weights_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in WEIGHT_FILES:
            src = PROJECT_ROOT / rel
            digest = sha256_file(src)
            size_b = src.stat().st_size
            print(f"      + {rel} ({size_b / (1024 * 1024):.2f} MB)")
            zf.write(src, arcname=rel)
            included_meta.append({
                "path": rel,
                "size_bytes": size_b,
                "sha256": digest,
            })

    zip_sha256 = sha256_file(weights_zip)
    zip_size = weights_zip.stat().st_size

    manifest = {
        "schema_version": "1.0",
        "project": "DermaTriage",
        "release_tag": tag,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "weights_archive_name": WEIGHTS_ZIP_NAME,
        "weights_default_url": f"https://github.com/{repo}/releases/download/{tag}/{WEIGHTS_ZIP_NAME}",
        "weights_size_bytes": zip_size,
        "weights_sha256": zip_sha256,
        "files": included_meta,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[+] Weights archive ready: {weights_zip.name} ({zip_size / (1024 * 1024):.2f} MB)")
    print(f"    SHA-256: {zip_sha256}")
    print(f"[+] Updated manifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")
    return weights_zip


def build_project_archive() -> Path:
    """Create clean portable release_dist/DermaTriage_v1.0_project.zip."""
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    project_zip = RELEASE_DIR / PROJECT_ZIP_NAME
    root_folder = "DermaTriage"

    print(f"\n[2/2] Building clean project archive: {project_zip}")
    file_count = 0
    raw_bytes = 0

    with zipfile.ZipFile(project_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel_posix = path.relative_to(PROJECT_ROOT).as_posix()
            if not should_include_in_project_zip(rel_posix):
                continue
            zf.write(path, arcname=f"{root_folder}/{rel_posix}")
            file_count += 1
            raw_bytes += path.stat().st_size

    zip_size = project_zip.stat().st_size
    print(
        f"[+] Project archive ready: {project_zip.name} "
        f"({zip_size / (1024 * 1024):.2f} MB compressed / {raw_bytes / (1024 * 1024):.2f} MB raw, {file_count} files)"
    )
    return project_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DermaTriage portable project and weights release archives.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo for Release download URL.")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="GitHub Release tag (default: v1.0.0).")
    parser.add_argument("--project-only", action="store_true", help="Only rebuild the clean project zip.")
    args = parser.parse_args()

    if not args.project_only:
        build_weights_archive(repo=args.repo, tag=args.tag)
    build_project_archive()


if __name__ == "__main__":
    main()
