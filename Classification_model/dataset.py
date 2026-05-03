"""
dataset.py
----------
Dataset class, data-loading helpers, label-map management, and transforms.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# --------------------------------------------------------------------------- #
# Dataset                                                                       #
# --------------------------------------------------------------------------- #

class PlanktonDataset(Dataset):
    """
    Loads cropped plankton images described by LabelChecker CSV records.

    Each image is opened as grayscale then converted to RGB so that
    ImageNet-pretrained models receive the expected 3-channel input.
    """

    def __init__(self, records: list[dict], label2idx: dict, transform=None):
        self.records   = records
        self.label2idx = label2idx
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        image_file = Path(rec["csv_dir"]) / rec["CollageFile"]

        x, y = int(rec["ImageX"]), int(rec["ImageY"])
        w, h = int(rec["ImageW"]), int(rec["ImageH"])
        box  = (x, y, x + w, y + h)

        with Image.open(image_file) as img:
            gray = img.convert("L").crop(box)
            rgb  = gray.convert("RGB")

        if self.transform:
            rgb = self.transform(rgb)

        label = self.label2idx[rec["label"]]
        return rgb, label


# --------------------------------------------------------------------------- #
# Data loading helpers                                                          #
# --------------------------------------------------------------------------- #

def load_records(data_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Reads all LabelChecker CSVs and returns (train_records, val_records,
    test_records) for rows that have a non-empty Split value.
    Raises ValueError if the Split column is missing (run prepare_splits.py first).
    """
    csv_files = sorted(data_dir.glob("**/LabelChecker*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No LabelChecker*.csv found under {data_dir}")

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if "Split" not in df.columns:
            raise ValueError(
                f"'Split' column missing in {csv_path}. "
                "Run prepare_splits.py first."
            )
        csv_dir = str(csv_path.parent)
        for _, row in df.iterrows():
            split = str(row.get("Split", "")).strip()
            label = str(row.get("LabelTrue", "")).strip()
            if split not in splits or not label:
                continue
            splits[split].append(
                {
                    "csv_dir"    : csv_dir,
                    "CollageFile": row["CollageFile"],
                    "ImageX"     : row["ImageX"],
                    "ImageY"     : row["ImageY"],
                    "ImageW"     : row["ImageW"],
                    "ImageH"     : row["ImageH"],
                    "label"      : label,
                }
            )

    return splits["train"], splits["val"], splits["test"]


def load_or_update_label_map(label_map_path: Path, records: list[dict]) -> dict:
    """
    Load the label map from *label_map_path* if it exists, then append any
    classes present in *records* that are not yet in the map.

    Existing indices are never changed so older checkpoints remain compatible.
    New classes are appended in sorted order for determinism.
    The (possibly updated) map is always written back to disk.
    """
    if label_map_path.exists():
        with open(label_map_path) as fp:
            label2idx: dict = json.load(fp)
        print(f"Label map loaded from {label_map_path}  ({len(label2idx)} classes)")
    else:
        label2idx = {}

    known = set(label2idx.keys())
    new_classes = sorted({r["label"] for r in records} - known)
    if new_classes:
        next_idx = max(label2idx.values(), default=-1) + 1
        for cls in new_classes:
            label2idx[cls] = next_idx
            next_idx += 1
        print(f"  Added {len(new_classes)} new class(es): {new_classes}")

    with open(label_map_path, "w") as fp:
        json.dump(label2idx, fp, indent=2)
    print(f"Label map saved → {label_map_path}  ({len(label2idx)} classes total)")

    return label2idx


# --------------------------------------------------------------------------- #
# Transforms                                                                    #
# --------------------------------------------------------------------------- #

def get_transforms(img_size: int):
    """Returns (train_transform, val_transform)."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return train_tf, val_tf


# --------------------------------------------------------------------------- #
# DataLoader factory                                                            #
# --------------------------------------------------------------------------- #

def build_dataloaders(
    train_recs : list[dict],
    val_recs   : list[dict],
    test_recs  : list[dict],
    label2idx  : dict,
    img_size   : int  = 224,
    batch_size : int  = 32,
    num_workers: int  = 4,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_tf, val_tf = get_transforms(img_size)

    train_ds = PlanktonDataset(train_recs, label2idx, transform=train_tf)
    val_ds   = PlanktonDataset(val_recs,   label2idx, transform=val_tf)
    test_ds  = PlanktonDataset(test_recs,  label2idx, transform=val_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader
