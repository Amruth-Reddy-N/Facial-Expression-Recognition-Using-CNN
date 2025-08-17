
"""
Prepare FER2013 dataset from the Kaggle CSV into directory structure:

data/processed/train/<class>/*.png
data/processed/val/<class>/*.png

Usage:
    python scripts/prepare_from_fer2013_csv.py --csv path/to/fer2013.csv --val_split 0.15
"""
import os
import csv
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import DATA_PROCESSED, TRAIN_DIR, VAL_DIR

LABELS = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "sad",
    5: "surprise",
    6: "neutral"
}

def write_image(split_dir: Path, label: str, idx: int, arr: np.ndarray):
    out_dir = split_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr.astype(np.uint8), mode="L")
    img.save(out_dir / f"{label}_{idx:06d}.png")

def main(csv_path: str, val_split: float):
    csv_path = Path(csv_path)
    assert csv_path.exists(), f"CSV not found: {csv_path}"

    images = []
    labels = []

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            emotion = int(row["emotion"])
            pixels = np.array(list(map(int, row["pixels"].split())), dtype=np.uint8)
            img = pixels.reshape(48,48)
            images.append(img)
            labels.append(emotion)

    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=val_split, random_state=42, stratify=labels)

    # Write images
    for i, (img, y) in enumerate(zip(X_train, y_train)):
        write_image(TRAIN_DIR, LABELS[y], i, img)

    for i, (img, y) in enumerate(zip(X_val, y_val)):
        write_image(VAL_DIR, LABELS[y], i, img)

    print(f"Wrote training images to {TRAIN_DIR}")
    print(f"Wrote validation images to {VAL_DIR}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to fer2013.csv from Kaggle")
    parser.add_argument("--val_split", type=float, default=0.15)
    args = parser.parse_args()
    main(args.csv, args.val_split)
