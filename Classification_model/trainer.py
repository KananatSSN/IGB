"""
trainer.py
----------
Training loop, evaluation, and checkpoint management.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# Reproducibility                                                               #
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Single epoch                                                                  #
# --------------------------------------------------------------------------- #

def run_epoch(
    model    : nn.Module,
    loader   : DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device   : torch.device,
    phase    : str,
) -> tuple[float, float]:
    """Run one epoch. Returns (avg_loss, accuracy)."""
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, desc=phase, leave=False):
            images, labels = images.to(device), labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


# --------------------------------------------------------------------------- #
# Full training run                                                             #
# --------------------------------------------------------------------------- #

def train(
    model       : nn.Module,
    train_loader: DataLoader,
    val_loader  : DataLoader,
    label2idx   : dict,
    output_dir  : Path,
    epochs      : int   = 30,
    lr          : float = 1e-4,
    device      : torch.device | None = None,
    resume      : str | None = None,
) -> list[dict]:
    """
    Full training loop.

    Parameters
    ----------
    model        : ConvNeXt model (already moved to *device*)
    train_loader : DataLoader for training split
    val_loader   : DataLoader for validation split
    label2idx    : class-name → index mapping (saved inside checkpoints)
    output_dir   : directory for checkpoints and history JSON
    epochs       : total number of epochs to train
    lr           : initial learning rate for AdamW
    device       : torch.device; defaults to CUDA if available
    resume       : path to a checkpoint file to resume from

    Returns
    -------
    history : list of per-epoch dicts with train/val loss and accuracy
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch  = 0
    best_val_acc = 0.0
    best_val_loss = 1.0
    history      = []

    # ---- optional resume ---- #
    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        print(f"Resumed from epoch {start_epoch}  (best val acc: {best_val_acc:.4f})")

    # ---- loop ---- #
    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}  lr={scheduler.get_last_lr()[0]:.2e}")

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, "train"
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device, "val"
        )

        scheduler.step()

        history.append(
            {
                "epoch"     : epoch + 1,
                "train_loss": round(train_loss, 5),
                "train_acc" : round(train_acc,  5),
                "val_loss"  : round(val_loss,   5),
                "val_acc"   : round(val_acc,    5),
            }
        )
        print(
            f"  train  loss={train_loss:.4f}  acc={train_acc:.4f}\n"
            f"  val    loss={val_loss:.4f}  acc={val_acc:.4f}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch"        : epoch,
                    "model"        : model.state_dict(),
                    "optimizer"    : optimizer.state_dict(),
                    "scheduler"    : scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_acc" : best_val_acc,
                    "label2idx"    : label2idx,
                },
                output_dir / "best_model_acc.pth",
            )
            print(f"  ✓ Best model (acc) saved  (val_acc={best_val_acc:.4f})")

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch"        : epoch,
                    "model"        : model.state_dict(),
                    "optimizer"    : optimizer.state_dict(),
                    "scheduler"    : scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_acc" : best_val_acc,
                    "label2idx"    : label2idx,
                },
                output_dir / "best_model.pth",
            )
            print(f"  ✓ Best model (loss) saved  (val_loss={best_val_loss:.4f})")

        # Always save latest checkpoint
        torch.save(
            {
                "epoch"        : epoch,
                "model"        : model.state_dict(),
                "optimizer"    : optimizer.state_dict(),
                "scheduler"    : scheduler.state_dict(),
                "best_val_acc" : best_val_acc,
                "label2idx"    : label2idx,
            },
            output_dir / "last_checkpoint.pth",
        )

    # Save history
    history_path = output_dir / "training_history.json"
    with open(history_path, "w") as fp:
        json.dump(history, fp, indent=2)
    print(f"\nTraining history saved → {history_path}")

    return history


# --------------------------------------------------------------------------- #
# Test evaluation                                                               #
# --------------------------------------------------------------------------- #

def evaluate(
    model      : nn.Module,
    test_loader: DataLoader,
    idx2label  : dict,
    device     : torch.device | None = None,
) -> None:
    """Print overall and per-class accuracy on the test set."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    criterion   = nn.CrossEntropyLoss()
    test_loss, test_acc = run_epoch(
        model, test_loader, criterion, None, device, "test"
    )
    print(f"Test  loss={test_loss:.4f}  acc={test_acc:.4f}")

    num_classes   = len(idx2label)
    class_correct = [0] * num_classes
    class_total   = [0] * num_classes

    model.eval()
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            for i in range(len(labels)):
                lbl = labels[i].item()
                class_correct[lbl] += int(preds[i] == labels[i])
                class_total[lbl]   += 1

    print("\nPer-class accuracy (test):")
    for i in range(num_classes):
        if class_total[i] > 0:
            acc_i = class_correct[i] / class_total[i]
            print(
                f"  [{i:3d}] {idx2label[i]:<40s}  "
                f"{acc_i:.3f}  ({class_correct[i]}/{class_total[i]})"
            )
