"""
prepare_splits.py
-----------------
Scans all LabelChecker*.csv files under the dataset root, filters rows where
LabelTrue is not empty, and writes a 'Split' column (train / val / test)
back into each CSV using a stratified 8:1:1 ratio.

Usage:
    python prepare_splits.py --data_dir "D:/IGB/CassTrainingData/connect_training_new"
"""

import argparse
from pathlib import Path

import random
from collections import defaultdict

import pandas as pd


def normalize_label(label: str) -> str:
    """Strip whitespace from label (preserves original casing)."""
    return label.strip()


def assign_splits(data_dir: str, seed: int = 42) -> None:
    data_dir = Path(data_dir)
    csv_files = sorted(data_dir.glob("**/LabelChecker*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No LabelChecker*.csv found under {data_dir}")

    print(f"Found {len(csv_files)} CSV file(s).")

    # ------------------------------------------------------------------ #
    # 1. Load every CSV and collect labeled rows across all files          #
    # ------------------------------------------------------------------ #
    all_frames = {}
    for f in csv_files:
        df = pd.read_csv(f)
        df["_csv_path"] = str(f)
        df["Split"] = ""  # initialise column
        all_frames[str(f)] = df

    # Build a combined index of labeled rows
    labeled_rows = []
    for path, df in all_frames.items():
        mask = df["LabelTrue"].notna() & (df["LabelTrue"].str.strip() != "")
        for idx in df[mask].index:
            label = normalize_label(df.at[idx, "LabelTrue"])
            df.at[idx, "LabelTrue"] = label  # write normalised label back
            labeled_rows.append((path, idx, label))

    if not labeled_rows:
        raise ValueError("No labeled rows found (LabelTrue is empty everywhere).")

    print(f"Total labeled rows: {len(labeled_rows)}")

    # ------------------------------------------------------------------ #
    # 2. Stratified train / val / test split                               #
    # ------------------------------------------------------------------ #
    indices = list(range(len(labeled_rows)))
    labels_for_split = [r[2] for r in labeled_rows]

    # Group indices by class
    from collections import Counter
    counts = Counter(labels_for_split)
    rare = {lbl for lbl, cnt in counts.items() if cnt < 3}
    if rare:
        print(
            f"  Warning: {len(rare)} class(es) have fewer than 3 samples and will "
            "be assigned to 'train' only: "
            + ", ".join(sorted(rare))
        )

    rng = random.Random(seed)

    # Stratified split: for each class shuffle then assign 80/10/10
    split_map = {}
    by_class = defaultdict(list)
    for i in indices:
        by_class[labels_for_split[i]].append(i)

    for lbl, idx_list in by_class.items():
        shuffled = idx_list[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        if lbl in rare or n < 3:
            for i in shuffled:
                split_map[i] = "train"
        else:
            n_val  = max(1, round(n * 0.1))
            n_test = max(1, round(n * 0.1))
            for i in shuffled[:n - n_val - n_test]:
                split_map[i] = "train"
            for i in shuffled[n - n_val - n_test : n - n_test]:
                split_map[i] = "val"
            for i in shuffled[n - n_test:]:
                split_map[i] = "test"

    # Write splits back into the dataframes
    for global_i, (path, df_idx, _label) in enumerate(labeled_rows):
        all_frames[path].at[df_idx, "Split"] = split_map[global_i]

    # ------------------------------------------------------------------ #
    # 3. Save updated CSVs                                                 #
    # ------------------------------------------------------------------ #
    for path, df in all_frames.items():
        df.drop(columns=["_csv_path"], inplace=True)
        df.to_csv(path, index=False)
        labeled_in_file = df[df["Split"] != ""].shape[0]
        print(f"  Saved {path}  (labeled rows with split: {labeled_in_file})")

    # Summary
    from collections import Counter
    split_counts = Counter(split_map.values())
    print("\nSplit summary:")
    for split in ("train", "val", "test"):
        print(f"  {split:6s}: {split_counts[split]:6d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        default="D:/IGB/CassTrainingData/connect_training_new",
        help="Root directory containing the LabelChecker CSV files",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assign_splits(args.data_dir, seed=args.seed)
