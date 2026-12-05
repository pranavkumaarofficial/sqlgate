"""Download the BIRD dev databases and the cleaned dev questions into data/raw/bird.

Safe to re-run: anything already present is skipped. Works the same locally and on Colab.

    python scripts/01_download_bird.py              # uses configs/default.yaml
    python scripts/01_download_bird.py --keep-zips  # keep the ~690 MB of zip files
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset

DEV_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip"
CLEAN_DEV_URL = (
    "https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106/"
    "resolve/main/data/dev_20251106-00000-of-00001.json"
)
EXPECTED_DBS = 11
EXPECTED_QUESTIONS = 1534


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}\n  -> {dest}")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(blocks * block_size, total)
            sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    print()
    tmp.rename(dest)


def extract(zip_path: Path, dest: Path) -> None:
    print(f"Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--keep-zips", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root: Path = cfg["paths"]["bird_root"]
    questions_path = root / cfg["data"]["questions_file"]
    databases_dir = root / cfg["data"]["databases_dir"]
    release_dir = databases_dir.parent  # dev_20240627/

    # 1. Databases (inside the official dev.zip, which itself contains dev_databases.zip)
    if databases_dir.exists() and len(list(databases_dir.glob("*/*.sqlite"))) >= EXPECTED_DBS:
        print(f"Databases already present: {databases_dir}")
    else:
        dev_zip = root / "dev.zip"
        if not dev_zip.exists():
            download(DEV_ZIP_URL, dev_zip)
        extract(dev_zip, root)
        inner = release_dir / "dev_databases.zip"
        extract(inner, release_dir)
        if not args.keep_zips:
            dev_zip.unlink(missing_ok=True)
            inner.unlink(missing_ok=True)
    shutil.rmtree(root / "__MACOSX", ignore_errors=True)
    shutil.rmtree(release_dir / "__MACOSX", ignore_errors=True)

    # 2. Cleaned questions (2025-11-06 release on Hugging Face)
    if questions_path.exists():
        print(f"Questions already present: {questions_path}")
    else:
        download(CLEAN_DEV_URL, questions_path)

    # 3. Verify
    ds = BirdDataset.from_config(cfg)
    qs = ds.questions()
    missing = sorted({q.db_id for q in qs} - set(ds.db_ids))
    print(f"Questions: {len(qs)} (expected {EXPECTED_QUESTIONS})")
    print(f"Databases: {len(ds.db_ids)} (expected {EXPECTED_DBS})")
    if len(qs) != EXPECTED_QUESTIONS or len(ds.db_ids) != EXPECTED_DBS or missing:
        sys.exit(f"Verification failed. Databases missing for: {missing}")
    print("OK")


if __name__ == "__main__":
    main()
