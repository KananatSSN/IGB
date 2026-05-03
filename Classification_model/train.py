"""
train.py
--------
Thin CLI entry point.  All logic lives in dataset.py, model.py, trainer.py.

Usage
-----
    python train.py --data_dir "D:/IGB/CassTrainingData/connect_training_new"
"""

import argparse
from pathlib import Path

import torch

from dataset import load_records, load_or_update_label_map, build_dataloaders
from model   import build_model
from trainer import set_seed, train, evaluate


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    train_recs, val_recs, test_recs = load_records(data_dir)
    print(
        f"Records  —  train: {len(train_recs)}, "
        f"val: {len(val_recs)}, test: {len(test_recs)}"
    )

    label_map_path = output_dir / "label_map.json"
    label2idx      = load_or_update_label_map(label_map_path, train_recs)
    idx2label      = {v: k for k, v in label2idx.items()}
    num_classes    = len(label2idx)
    print(f"Classes: {num_classes}")

    train_loader, val_loader, test_loader = build_dataloaders(
        train_recs, val_recs, test_recs, label2idx,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(num_classes).to(device)

    train(
        model, train_loader, val_loader, label2idx,
        output_dir=output_dir,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        resume=args.resume,
    )

    print("\n--- Test evaluation ---")
    best_ckpt = torch.load(output_dir / "best_model.pth", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    evaluate(model, test_loader, idx2label, device=device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ConvNeXt-Tiny on labelled plankton images."
    )
    parser.add_argument(
        "--data_dir",
        default="D:/IGB/CassTrainingData/connect_training_new",
    )
    parser.add_argument("--output_dir",  default="./output")
    parser.add_argument("--img_size",    type=int,   default=224)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--epochs",      type=int,   default=30)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int,   default=4)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--resume",      default=None)

    main(parser.parse_args())
