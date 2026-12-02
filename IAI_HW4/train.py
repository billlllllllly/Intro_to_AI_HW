"""Train a CNN on the HW4 train/ directory and its labels."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from src.cnn import TextureCNN
from src.image_data import DEGRADATIONS, EVAL_OFFSETS, ImagePatches, make_loader, read_samples, split_training


PROJECT = Path(__file__).resolve().parent
# Approximate image budget (train + validation), then epochs.
PRESETS = {"smoke": (32, 1), "quick": (2048, 2), "full": (None, 12)}


def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    for step, (pixels, labels, _) in enumerate(loader, 1):
        pixels = pixels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(pixels).float()
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach() * labels.numel()
        correct += ((logits.detach() >= 0) == labels).sum()
        if step % 200 == 0:
            print(f"  training batch {step}/{len(loader)}", flush=True)
    total = len(loader.dataset)
    return loss_sum.item() / total, correct.item() / total


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    totals, hits = Counter(), Counter()
    for crops, labels, degradations in loader:
        crops = crops.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model.image_logits(crops)
        loss_sum += F.binary_cross_entropy_with_logits(
            logits, labels.to(device).float(), reduction="sum")
        correct = (logits.cpu() >= 0) == labels
        for kind, hit in zip(degradations, correct.tolist()):
            totals[kind] += 1
            hits[kind] += int(hit)
    total = sum(totals.values())
    scores = {k: hits[k] / totals[k] for k in DEGRADATIONS if totals[k]}
    return loss_sum.item() / total, sum(hits.values()) / total, scores


def save_best(path, model, patch_size, epoch, accuracy, seed, mode):
    # Keep a previous good checkpoint usable if a Colab session stops during the write.
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save({"model_state": model.state_dict(), "patch_size": patch_size, "epoch": epoch,
                    "val_accuracy": accuracy, "seed": seed, "mode": mode}, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT)
    parser.add_argument("--run-dir", type=Path, help="Default: runs/<mode> in the project")
    parser.add_argument("--mode", choices=PRESETS, default="quick",
                        help="smoke accepts partial local data; quick/full verify the complete manifest")
    parser.add_argument("--epochs", type=int, help="Override the selected mode")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=160)
    parser.add_argument("--workers", type=int, help="Data loader workers (smoke: 0, otherwise: 2)")
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--degradation-prob", type=float, default=0.45,
                        help="Chance to degrade a clean training crop")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    limit, default_epochs = PRESETS[args.mode]
    epochs = args.epochs if args.epochs is not None else default_epochs
    workers = args.workers if args.workers is not None else (0 if args.mode == "smoke" else 2)
    if min(epochs, args.batch_size) < 1 or args.patch_size < 32 or workers < 0 or args.lr <= 0:
        parser.error("Use positive epochs, batch size and learning rate, patch size >= 32 and workers >= 0.")
    if not 0 <= args.degradation_prob <= 1 or not 0 < args.val_fraction < 1:
        parser.error("Use --degradation-prob in [0, 1] and --val-fraction in (0, 1).")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = read_samples(args.data_dir, "train", allow_missing=args.mode == "smoke")
    train, valid = split_training(samples, args.val_fraction, args.seed, limit)
    print(f"{args.mode} | {device} | {len(train):,} train / {len(valid):,} validation", flush=True)
    print("Validation image counts:", dict(Counter(s.degradation for s in valid)), flush=True)
    if args.mode == "smoke":
        print("Partial-data check. Use full mode to measure validation performance.", flush=True)

    train_data = ImagePatches(train, args.patch_size, training=True, degradation_prob=args.degradation_prob)
    valid_data = ImagePatches(valid, args.patch_size)
    train_loader = make_loader(train_data, args.batch_size, workers, device, shuffle=True, seed=args.seed)
    valid_loader = make_loader(valid_data, max(1, args.batch_size // len(EVAL_OFFSETS)), workers, device)
    model = TextureCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_dir = args.run_dir or PROJECT / "runs" / args.mode
    best_path = run_dir / "saved_models" / "best_model.pth"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc"]
    fields += [f"val_{kind}_acc" for kind in DEGRADATIONS]
    best_key = (-1.0, float("-inf"))
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as history:
        log = csv.DictWriter(history, fieldnames=fields)
        log.writeheader()
        for epoch in range(1, epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, scaler, device)
            val_loss, val_acc, groups = validate(model, valid_loader, device)
            scheduler.step()
            log.writerow({"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
                          "val_loss": val_loss, "val_acc": val_acc,
                          **{f"val_{kind}_acc": acc for kind, acc in groups.items()}})
            history.flush()
            by_group = "  ".join(f"{kind} {acc:.1%}" for kind, acc in groups.items())
            print(f"Epoch {epoch}/{epochs}  train loss {train_loss:.4f}  train acc {train_acc:.1%}  "
                  f"val loss {val_loss:.4f}  val acc {val_acc:.1%}  |  {by_group}", flush=True)
            key = (val_acc, -val_loss)
            if key > best_key:
                save_best(best_path, model, args.patch_size, epoch, val_acc, args.seed, args.mode)
                best_key = key
    print(f"Best checkpoint: {best_path}  (validation accuracy {best_key[0]:.1%})", flush=True)


if __name__ == "__main__":
    main()
