"""Train the HW4 detector or compare V2 settings on the same stratified split."""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from src.cnn import FEATURES, build_model
from src.experiments import STUDIES, save_comparison, selection_key
from src.image_data import (
    DEGRADATIONS, SEVERITIES, Augmentation, ImagePatches, make_loader, read_samples, split_training,
)
from src.validation import METRICS, validate, validation_loader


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
            # Learn from every scale independently. Score each image by its mean logit.
            crops = pixels.reshape(-1, *pixels.shape[-3:])
            logits = model(crops).float().view(len(labels), -1)
            targets = labels.float()[:, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach() * len(labels)
        correct += ((logits.detach().mean(dim=1) >= 0) == labels).sum()
        if step % 200 == 0:
            print(f"  training batch {step}/{len(loader)}", flush=True)
    total = len(loader.dataset)
    return loss_sum.item() / total, correct.item() / total


def save_checkpoint(path, state):
    # Keep the last complete checkpoint usable if the runtime stops during a write.
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def train(args, train_samples, valid_samples, run_dir):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v2 = args.model == "v2"
    print(f"{args.mode} | {args.model} | {device} | {len(train_samples):,} train / "
          f"{len(valid_samples):,} validation", flush=True)
    augmentation = None
    if v2:
        augmentation = Augmentation(rotations=args.rotations, grayscale_prob=args.grayscale_prob,
                                    combined_prob=args.combined_prob, severity=args.severity)
    train_data = ImagePatches(train_samples, args.patch_size, training=True,
                              context_scale=args.context_scale, augmentation=augmentation,
                              degradation_prob=args.degradation_prob)
    train_loader = make_loader(train_data, args.batch_size, args.workers, device,
                               shuffle=True, seed=args.seed)
    valid_loader = validation_loader(valid_samples, args.patch_size, args.context_scale,
                                     args.paired_per_class, args.batch_size * train_data.views,
                                     args.workers, device)
    model = build_model(args.model, args.features, args.rgb_drop).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                            eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    models = run_dir / "saved_models"
    models.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("run_dir", "data_dir")}
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    fields = ["epoch", "lr", "train_loss", "train_acc", *METRICS]
    best, best_overall = None, None
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as history:
        log = csv.DictWriter(history, fieldnames=fields)
        log.writeheader()
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            loss, acc = train_epoch(model, train_loader, optimizer, scaler, device)
            if not math.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            metrics = validate(model, valid_loader, device)
            scheduler.step()
            log.writerow({"epoch": epoch, "lr": lr, "train_loss": loss, "train_acc": acc, **metrics})
            history.flush()
            groups = "  ".join(f"{k} {metrics[key]:.1%}" for k in DEGRADATIONS
                               if (key := f"val_{k}_acc") in metrics)
            print(f"Epoch {epoch}/{args.epochs}  loss {loss:.4f}  train {acc:.1%}  "
                  f"val {metrics['val_acc']:.2%}  macro {metrics['val_macro_acc']:.2%}  |  "
                  f"{groups}", flush=True)

            row = {"epoch": epoch, **metrics}
            state = {**settings, "model_state": model.state_dict(), "epoch": epoch,
                     "val_accuracy": metrics["val_acc"], "val_macro_acc": metrics["val_macro_acc"]}
            if best is None or selection_key(row, v2) > selection_key(best, v2):
                save_checkpoint(models / "best_model.pth", state)
                best = row
            if v2 and (best_overall is None or selection_key(row, False) > selection_key(best_overall, False)):
                save_checkpoint(models / "best_overall.pth", state)
                best_overall = row
    print(f"Selected epoch {best['epoch']} in {models / 'best_model.pth'}", flush=True)
    return best


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT)
    parser.add_argument("--run-dir", type=Path, help="Output directory for one run or study")
    parser.add_argument("--mode", choices=PRESETS, default="quick",
                        help="Only smoke accepts a partial local training set")
    parser.add_argument("--model", choices=("v1", "v2"), default="v2")
    parser.add_argument("--study", choices=STUDIES, default="single",
                        help="Run one model or compare settings in separate trial folders")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Images per batch (V2: 32, V1: 64)")
    parser.add_argument("--patch-size", type=int, default=160)
    parser.add_argument("--workers", type=int, help="Data loader workers (smoke: 0, otherwise: 2)")
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--degradation-prob", type=float, default=0.45,
                        help="Chance to degrade a clean training image")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-per-class", type=int, help="Clean validation images per label for fixed checks")
    v2 = parser.add_argument_group("V2 training")
    v2.add_argument("--features", nargs="+", choices=FEATURES, default=FEATURES)
    v2.add_argument("--context-scale", type=float, default=1.5, help="1 disables the wider crop")
    v2.add_argument("--rotations", action=argparse.BooleanOptionalAction, default=True)
    v2.add_argument("--grayscale-prob", type=float, default=0.2)
    v2.add_argument("--rgb-drop", type=float, default=0.15)
    v2.add_argument("--severity", choices=SEVERITIES, default="standard")
    v2.add_argument("--combined-prob", type=float, default=0.2,
                    help="Fraction of synthetic degradations applying low resolution then JPEG")
    args = parser.parse_args()
    if args.model == "v1":
        if args.study != "single":
            parser.error("Use --model v2 for comparisons.")
        args.context_scale, args.rotations, args.features = 1.0, False, FEATURES[:3]
        args.grayscale_prob = args.rgb_drop = args.combined_prob = 0.0
        args.severity = "standard"
    if args.epochs is None:
        args.epochs = PRESETS[args.mode][1]
    if args.batch_size is None:
        args.batch_size = 32 if args.model == "v2" else 64
    if args.workers is None:
        args.workers = 0 if args.mode == "smoke" else 2
    if args.paired_per_class is None:
        args.paired_per_class = {"smoke": 2, "quick": 32, "full": 128}[args.mode]
    if min(args.epochs, args.batch_size) < 1 or args.patch_size < 32 or args.workers < 0 or args.lr <= 0:
        parser.error("Use positive epochs, batch size and learning rate, patch size >= 32 and workers >= 0.")
    if args.paired_per_class < 0 or not math.isfinite(args.context_scale) or args.context_scale < 1:
        parser.error("Use --paired-per-class >= 0 and --context-scale >= 1.")
    if not 0 < args.val_fraction < 1 or not 0 <= args.rgb_drop < 1:
        parser.error("Use --val-fraction in (0, 1) and --rgb-drop in [0, 1).")
    if not all(0 <= p <= 1 for p in (args.degradation_prob, args.combined_prob, args.grayscale_prob)):
        parser.error("Augmentation probabilities must be between 0 and 1.")
    if len(set(args.features)) != len(args.features):
        parser.error("Select each feature once.")
    return args


def main():
    args = parse_args()
    samples = read_samples(args.data_dir, "train", allow_missing=args.mode == "smoke")
    train_samples, valid = split_training(samples, args.val_fraction, args.seed, PRESETS[args.mode][0])
    if args.mode == "smoke":
        print("Partial-data check. Use full mode to measure performance.", flush=True)
    default_dir = PROJECT / "runs" / ("v2" if args.model == "v2" else "") / args.mode
    if args.study != "single":
        default_dir = default_dir / "studies" / args.study
    run_dir = args.run_dir or default_dir
    results = []
    for name, changes in STUDIES[args.study].items():
        trial = argparse.Namespace(**{**vars(args), **changes})
        if args.study != "single":
            print(f"Trial {name}  {changes}", flush=True)
        best = train(trial, train_samples, valid, run_dir / name)
        results.append({"trial": name, **best})
        save_comparison(run_dir, results)
    if args.study != "single":
        print(f"Best macro accuracy in trial {max(results, key=selection_key)['trial']}. "
              f"See {run_dir / 'comparison.csv'}.")


if __name__ == "__main__":
    main()
