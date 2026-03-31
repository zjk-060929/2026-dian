from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "FashionMNIST" / "raw"
BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        gz_path = RAW_DIR / filename
        extracted_path = RAW_DIR / filename.removesuffix(".gz")
        if not gz_path.exists():
            url = BASE_URL + filename
            print(f"[download] {url}")
            urlretrieve(url, gz_path)
        else:
            print(f"[exists] {gz_path}")

        if not extracted_path.exists():
            print(f"[extract] {gz_path} -> {extracted_path}")
            with gzip.open(gz_path, "rb") as source, extracted_path.open("wb") as target:
                shutil.copyfileobj(source, target)
        else:
            print(f"[exists] {extracted_path}")

    print(f"[done] {RAW_DIR}")


if __name__ == "__main__":
    main()
