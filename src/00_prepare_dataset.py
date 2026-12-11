"""
00_prepare_dataset.py

Builds data/Images/ and data/raw/ from the Kaggle dataset "classification snake species"
(https://www.kaggle.com/datasets/nikhilshingadiya/sample-0).

The Kaggle download contains:
    sample_0/
    ├── Non-venom_0/                    ~26.8k images
    ├── Venom_0/                        ~14.5k images
    └── sample_0_venom_nonvenom.csv     labels + metadata

IMPORTANT: the two folders are NOT reliable labels. Both contain a mixture of venomous and
non-venomous snakes (see the dataset's note on Kaggle). This script therefore merges both
folders into one flat folder; the label for every image is taken later from the CSV's
`poisonous` column (1 = venomous, 0 = non-venomous), never from the folder name.

Usage (after downloading and extracting the Kaggle zip):
    python src/00_prepare_dataset.py --src "C:/Downloads/archive/sample_0"
    python src/00_prepare_dataset.py --src "C:/Downloads/archive/sample_0" --move   # move instead of copy
"""

import os
import sys
import shutil
import argparse

import pandas as pd
from tqdm import tqdm

from config import IMAGES_DIR, RAW_CSV

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CSV_NAME = "sample_0_venom_nonvenom.csv"


def find_csv(src):
    """Locate the label CSV inside the extracted download."""
    for root, _, files in os.walk(src):
        if CSV_NAME in files:
            return os.path.join(root, CSV_NAME)
    return None


def collect_images(src):
    """Map file name -> full path for every image in every sub-folder (Non-venom_0, Venom_0, ...)."""
    found = {}
    for root, _, files in os.walk(src):
        for fn in files:
            if fn.lower().endswith(IMAGE_EXTS):
                found.setdefault(fn, os.path.join(root, fn))  # same file in both folders -> keep one
    return found


def main():
    ap = argparse.ArgumentParser(description="Merge the Kaggle Venom_0 / Non-venom_0 folders into data/Images/")
    ap.add_argument("--src", required=True, help="Path to the extracted Kaggle 'sample_0' folder")
    ap.add_argument("--move", action="store_true", help="Move files instead of copying (saves 6.6 GB of disk)")
    args = ap.parse_args()

    if not os.path.isdir(args.src):
        sys.exit(f"[ERROR] Folder not found: {args.src}")

    # 1. Label CSV -> data/raw/
    csv_src = find_csv(args.src)
    if csv_src is None:
        sys.exit(f"[ERROR] {CSV_NAME} not found under {args.src}")
    os.makedirs(os.path.dirname(RAW_CSV), exist_ok=True)
    shutil.copy2(csv_src, RAW_CSV)
    print(f"[OK] CSV copied -> {RAW_CSV}")

    # 2. Merge both image folders into one flat folder
    images = collect_images(args.src)
    print(f"[INFO] Found {len(images)} images in the download.")
    os.makedirs(IMAGES_DIR, exist_ok=True)
    op = shutil.move if args.move else shutil.copy2
    placed = 0
    for fn, path in tqdm(images.items(), desc="Moving" if args.move else "Copying"):
        dst = os.path.join(IMAGES_DIR, fn)
        if not os.path.exists(dst):
            op(path, dst)
            placed += 1
    print(f"[OK] {placed} images placed in {IMAGES_DIR} "
          f"({len(images) - placed} were already there).")

    # 3. Check that every image listed in the CSV is now present
    df = pd.read_csv(RAW_CSV)
    listed = df["uuid_image"].astype(str)
    missing = [u for u in listed if not os.path.exists(os.path.join(IMAGES_DIR, u))]
    print("\n=== Dataset check ===")
    print(f"Images listed in CSV : {len(listed)}")
    print(f"Venomous (1)         : {(df['poisonous'] == 1).sum()}")
    print(f"Non-venomous (0)     : {(df['poisonous'] == 0).sum()}")
    print(f"Missing images       : {len(missing)}")
    if missing:
        print("First missing:", missing[:5])
        print("[WARN] 01_validate_data.py will drop missing images automatically.")
    else:
        print("[OK] All images present. Next: python src/01_validate_data.py")


if __name__ == "__main__":
    main()
