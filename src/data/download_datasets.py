"""
Download the 3 public raw SMS datasets into Dataset/raw/ for PhishGuard.

Datasets downloaded (all open-licensed with attribution in Dataset/README.md):
  1. shariul-islam/bengali-sms-smishing-dataset (Hugging Face, MIT)
  2. Mishra & Soni SMS Phishing Dataset DOI 10.17632/f45bkkt8pr.1 (Mendeley, CC BY 4.0)
  3. ExAIS_SMS AbayomiAlli/SMS-Spam-Dataset (GitHub, Apache 2.0)

Usage:
  python src/data/download_datasets.py
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "Dataset" / "raw"
HEADERS = {"User-Agent": "PhishGuard-Downloader/1.0"}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} already exists")
        return
    print(f"  Downloading {dest.relative_to(ROOT)} ...")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    print(f"  Saved {dest.stat().st_size:,} bytes")


def main() -> None:
    print("1/3 Fetching Bengali SMS Smishing Dataset (Hugging Face, MIT)...")
    hf_dir = RAW_DIR / "bengali_sms_smishing"
    hf_files = {
        "train.parquet": "https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset/resolve/main/data/train-00000-of-00001.parquet",
        "validation.parquet": "https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset/resolve/main/data/validation-00000-of-00001.parquet",
        "test.parquet": "https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset/resolve/main/data/test-00000-of-00001.parquet",
        "README.md": "https://huggingface.co/datasets/shariul-islam/bengali-sms-smishing-dataset/raw/main/README.md",
    }
    for fname, url in hf_files.items():
        download_file(url, hf_dir / fname)

    print("\n2/3 Fetching Mendeley SMS Phishing Dataset (CC BY 4.0)...")
    mendeley_dir = RAW_DIR / "mendeley_sms_phishing"
    meta_url = "https://data.mendeley.com/public-api/datasets/f45bkkt8pr/files?folder_id=root&version=1"
    r = requests.get(meta_url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    zip_entry = next((x for x in r.json() if x.get("filename") == "Dataset_5971.zip"), None)
    if not zip_entry:
        raise RuntimeError("Dataset_5971.zip not found in Mendeley API response.")
    m_zip = mendeley_dir / "Dataset_5971.zip"
    download_file(zip_entry["content_details"]["download_url"], m_zip)
    with zipfile.ZipFile(m_zip, "r") as zf:
        zf.extractall(mendeley_dir)
    print(f"  Extracted -> {mendeley_dir.relative_to(ROOT)}")

    print("\n3/3 Fetching ExAIS_SMS Dataset (GitHub, Apache 2.0)...")
    exais_dir = RAW_DIR / "exais_sms"
    exais_zip = exais_dir / "ExAIS_SMS_Spam_Dataset.zip"
    download_file(
        "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/main/ExAIS_SMS%20Spam%20Dataset.zip",
        exais_zip,
    )
    download_file(
        "https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/main/README.md",
        exais_dir / "README.md",
    )
    with zipfile.ZipFile(exais_zip, "r") as zf:
        zf.extractall(exais_dir)
    print(f"  Extracted -> {exais_dir.relative_to(ROOT)}")

    print("\nDone! Next run: python src/data/build_processed_datasets.py")


if __name__ == "__main__":
    main()
