"""Build a 320x320 LANCZOS (JPEG q=95) training cache for Dev Pool images.

Rationale:
- Keeps data/raw/ 100% immutable.
- Eliminates repeated single-threaded CPU decoding of 2000-3000px originals on
  every training epoch (removing the I/O bottleneck on external storage).
- 320x320 provides ~43% margin above the 224x224 model input for RandomResizedCrop
  and rotations.
- Final evaluation on Internal Test and External Test (Stanford DDI) always reads
  directly from data/raw/ originals.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import pandas as pd
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_CSV = PROJECT_ROOT / "data" / "splits" / "v2" / "dev_pool_5fold.csv"
CACHE_DIR = PROJECT_ROOT / "data" / "cache_320"
TARGET_SIZE = (320, 320)


def _process_one(args: Tuple[str, str]) -> int:
    image_id, rel_path = args
    dst = CACHE_DIR / f"{image_id}.jpg"
    if dst.exists():
        return 0
    src = PROJECT_ROOT / rel_path.replace("\\", "/")
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = im.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        im.save(dst, format="JPEG", quality=95, subsampling=0)
    return 1


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS_CSV)
    tasks = list(zip(df["image_id"].astype(str), df["file_path"].astype(str)))

    created = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process_one, tasks):
            created += res

    total_files = len(list(CACHE_DIR.glob("*.jpg")))
    total_mb = sum(p.stat().st_size for p in CACHE_DIR.glob("*.jpg")) / (1024 * 1024)
    print(
        f"Cache ready in {CACHE_DIR}: {total_files}/{len(tasks)} files "
        f"(newly created: {created}, size: {total_mb:.1f} MB, elapsed: {time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
