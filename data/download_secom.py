"""Download the UCI SECOM semiconductor manufacturing dataset into data/raw/."""

from __future__ import annotations

import argparse
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ZIP_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
DIRECT_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/secom"
EXPECTED_ROWS = 1567
REQUIRED_FILES = ("secom.data", "secom_labels.data")


def _count_lines(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def _is_valid(data_dir: Path) -> bool:
    for name in REQUIRED_FILES:
        p = data_dir / name
        if not p.exists() or _count_lines(p) != EXPECTED_ROWS:
            return False
    return True


def _download_file(url: str, dest: Path, timeout: int = 30) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "change-audit/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def download_secom(data_dir: str | Path = "data/raw", force: bool = False) -> Path:
    """Download and extract SECOM files into ``data_dir``. Idempotent unless ``force=True``."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not force and _is_valid(out_dir):
        print(f"SECOM already present and valid in {out_dir} ({EXPECTED_ROWS} rows).")
        return out_dir

    zip_path = out_dir / "secom.zip"
    try:
        print(f"Downloading {ZIP_URL} ...")
        _download_file(ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                base = Path(member.filename).name
                if base in (*REQUIRED_FILES, "secom.names"):
                    target = out_dir / base
                    with zf.open(member) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
    except (urllib.error.URLError, zipfile.BadZipFile, OSError) as exc:
        zip_path.unlink(missing_ok=True)
        print(f"Zip download failed ({exc}); falling back to direct file URLs ...")
        for name in (*REQUIRED_FILES, "secom.names"):
            url = f"{DIRECT_BASE}/{name}"
            print(f"Downloading {url} ...")
            _download_file(url, out_dir / name)

    if not _is_valid(out_dir):
        raise RuntimeError(
            f"Downloaded SECOM files in {out_dir} did not pass validation "
            f"(expected {EXPECTED_ROWS} non-empty lines in {REQUIRED_FILES})."
        )

    print(f"Downloaded and validated SECOM in {out_dir}.")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the UCI SECOM dataset.")
    parser.add_argument(
        "--data-dir",
        default="data/raw",
        help="Destination directory for raw SECOM files (default: data/raw)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if valid files already exist",
    )
    args = parser.parse_args()
    download_secom(data_dir=args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
