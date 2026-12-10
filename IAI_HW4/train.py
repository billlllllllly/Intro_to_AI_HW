"""V5 training: test-domain cache, test-rate degradations, from-scratch CNN.

Typical use (Colab GPU):
    python train.py --data-dir /content/data --cache-dir /content/cache --run-dir runs/v5

The saved checkpoint also stores the decision threshold used by inference.py: the
logit that keeps --real-acc (92%) of the real validation PNGs classified as real.

Validation uses the 4,000 training PNGs that are already in the exact test format
(224x224, 1,200 of them degraded). With --holdout-gen adm (or sd) one generator's
fakes are removed from training and scored separately, as a proxy for the two
unseen generators in the test set.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cache import build_cache, load_meta
from common import (DEGRADATIONS, TEST_MIX, AugConfig, CacheEvalSet, CacheTrainSet, build_model,
                    predict_logits)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, default=Path("runs/v5"))
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--no-highpass", action="store_true")
    p.add_argument("--no-ws", action="store_true", help="plain convs (V5.0); unstable under fp16 AMP")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--crop", type=int, default=192, help="training crop (eval always uses the full 224)")
    p.add_argument("--degrade-prob", type=float, default=0.5)
    p.add_argument("--light-jpeg-prob", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--real-acc", type=float, default=0.92,
                   help="stored threshold keeps this share of real validation PNGs correct")
    p.add_argument("--holdout-gen", choices=["adm", "sd"], default=None)
    p.add_argument("--train-on-png", action="store_true",
                   help="also train on the 4,000 test-format PNGs (final fit; PNG validation is then optimistic)")
    p.add_argument("--subset", type=float, default=1.0, help="fraction of training images per epoch (quick runs)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args()


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.steps = 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for e, m in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def auc(scores, labels):
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    logits, labels, kinds = [], [], []
    for x, y, k in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=amp):
            out = predict_logits(model, x)
        logits.append(out.float().cpu())
        labels.append(y)
        kinds.append(k)
    s = torch.cat(logits).numpy()
    y = torch.cat(labels).numpy().astype(int)
    k = torch.cat(kinds).numpy()
    pred = (s >= 0).astype(int)
    res = {"acc": float((pred == y).mean()), "auc": auc(s, y),
           "acc_real": float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan"),
           "acc_fake": float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")}
    mix = 0.0
    for i, name in enumerate(DEGRADATIONS):
        m = k == i
        res[f"acc_{name}"] = float((pred[m] == y[m]).mean()) if m.any() else float("nan")
        mix += TEST_MIX[name] * (res[f"acc_{name}"] if m.any() else res["acc"])
    res["acc_mix"] = mix
    return res, s, y


def main():
    a = parse()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    build_cache(a.data_dir, a.cache_dir)
    meta = load_meta(a.cache_dir)
    cache_path = a.cache_dir / "train_240.npy"
    n = len(meta["id"])
    labels, native = meta["label"], meta["native"]
    degraded = meta["degradation"] != "clean"
    is_png = meta["ext"] == ".png"

    rng = np.random.default_rng(a.seed)
    train_mask = ~is_png if not a.train_on_png else np.ones(n, bool)
    holdout_idx = None
    if a.holdout_gen:
        gen_fakes = np.where(meta["gen"] == a.holdout_gen)[0]
        reals = np.where((labels == 0) & ~is_png)[0]
        held_reals = rng.choice(reals, 1500, replace=False)
        held_fakes = rng.choice(gen_fakes, 1500, replace=False)
        train_mask[gen_fakes] = False
        train_mask[held_reals] = False
        holdout_idx = np.concatenate([held_reals, held_fakes])
    train_idx = np.where(train_mask)[0]
    print(f"Device {device}. Train images {len(train_idx):,} "
          f"(real {int((labels[train_idx] == 0).sum()):,}, fake {int((labels[train_idx] == 1).sum()):,}). "
          f"PNG validation {int(is_png.sum()):,}.", flush=True)

    # Balance classes (holdout runs drop half the fakes) with a weighted sampler.
    y_tr = labels[train_idx]
    w = np.where(y_tr == 1, 0.5 / (y_tr == 1).mean(), 0.5 / (y_tr == 0).mean())
    per_epoch = int(len(train_idx) * a.subset)

    cfg = AugConfig(degrade_prob=a.degrade_prob, light_jpeg_prob=a.light_jpeg_prob)
    train_set = CacheTrainSet(cache_path, n, train_idx, labels, native, degraded, a.crop, cfg, a.seed)
    loader_kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda",
                     persistent_workers=a.workers > 0)
    val_loader = DataLoader(CacheEvalSet(cache_path, np.where(is_png)[0], labels, native,
                                         degradation=meta["degradation"]),
                            batch_size=128, **loader_kw)
    hold_loader = None
    if holdout_idx is not None:
        hold_loader = DataLoader(CacheEvalSet(cache_path, holdout_idx, labels, native, synth_degrade=True),
                                 batch_size=128, **loader_kw)

    model = build_model(vars(a) | {"highpass": not a.no_highpass, "ws": not a.no_ws}).to(device).to(memory_format=torch.channels_last)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    ema = EMA(model, a.ema)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    steps_per_epoch = math.ceil(per_epoch / a.batch_size)
    total = steps_per_epoch * a.epochs
    warm = min(steps_per_epoch, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=amp)

    a.run_dir.mkdir(parents=True, exist_ok=True)
    (a.run_dir / "saved_models").mkdir(exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    config["highpass"] = not a.no_highpass
    config["ws"] = not a.no_ws
    bn_buffers = [b for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)
                  for b in (m.running_mean, m.running_var)]
    (a.run_dir / "config.json").write_text(json.dumps(config, indent=2))
    history, best = [], -1.0

    for epoch in range(1, a.epochs + 1):
        train_set.epoch = epoch
        g = torch.Generator().manual_seed(a.seed * 100 + epoch)
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), per_epoch,
                                                         replacement=False, generator=g) \
            if a.holdout_gen else torch.utils.data.RandomSampler(train_set, num_samples=per_epoch, generator=g)
        loader = DataLoader(train_set, batch_size=a.batch_size, sampler=sampler, drop_last=True,
                            num_workers=a.workers, pin_memory=device.type == "cuda")
        model.train()
        t0, run_loss, seen, skipped = time.time(), 0.0, 0, 0
        for step, (x, y) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            target = y * (1 - a.label_smoothing) + 0.5 * a.label_smoothing
            saved_bn = [b.clone() for b in bn_buffers]
            with torch.autocast(device.type, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), target)
            if not torch.isfinite(loss):
                # Never let one overflowing batch poison the BatchNorm running statistics.
                for b, old in zip(bn_buffers, saved_bn):
                    b.copy_(old)
                skipped += 1
                if skipped > 20:
                    raise FloatingPointError("More than 20 non-finite batches in one epoch; lower --lr.")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            run_loss += loss.item() * len(y)
            seen += len(y)
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(loader)} loss {run_loss / seen:.4f} "
                      f"{seen / (time.time() - t0):.0f} img/s", flush=True)
        row = {"epoch": epoch, "train_loss": run_loss / max(1, seen), "time_s": time.time() - t0,
               "skipped_batches": skipped}
        if not all(torch.isfinite(t).all() for t in ema.model.state_dict().values() if t.is_floating_point()):
            raise FloatingPointError(f"Non-finite EMA weights after epoch {epoch}.")
        val, val_scores, val_y = evaluate(ema.model, val_loader, device, amp)
        row |= {f"val_{k}": v for k, v in val.items()}
        if hold_loader is not None:
            hold, _, _ = evaluate(ema.model, hold_loader, device, amp)
            row |= {f"hold_{k}": v for k, v in hold.items()}
        history.append(row)
        msg = (f"Epoch {epoch}: loss {row['train_loss']:.4f} | PNG val acc {val['acc']:.4f} "
               f"mix {val['acc_mix']:.4f} auc {val['auc']:.4f} real {val['acc_real']:.3f} fake {val['acc_fake']:.3f} | "
               + " ".join(f"{d} {val[f'acc_{d}']:.3f}" for d in DEGRADATIONS))
        if hold_loader is not None:
            msg += (f" | holdout-{a.holdout_gen} acc {hold['acc']:.4f} auc {hold['auc']:.4f} "
                    f"real {hold['acc_real']:.3f} fake {hold['acc_fake']:.3f}")
        print(msg + f" | {row['time_s']:.0f}s", flush=True)
        with (a.run_dir / "history.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(history[-1].keys()))
            wr.writeheader()
            wr.writerows(history)
        state = {"config": config, "epoch": epoch, "model_state": ema.model.state_dict(), "val": val,
                 # Real-image validation logits let inference pick a threshold by target real accuracy.
                 "val_real_logits": val_scores[val_y == 0].astype(np.float32),
                 # With --train-on-png the validation PNGs are trained on, so their quantile is biased.
                 "real_acc": None if a.train_on_png else a.real_acc,
                 "threshold": 0.0 if a.train_on_png else
                 float(np.quantile(val_scores[val_y == 0], a.real_acc))}
        torch.save(state, a.run_dir / "saved_models" / "last_model.pth")
        score = val["acc_mix"]
        if a.train_on_png:  # validation images are in training; keep the final (cosine-annealed) epoch
            score = epoch
        if score > best:
            best = score
            torch.save(state, a.run_dir / "saved_models" / "best_model.pth")
            print(f"  saved best_model.pth (epoch {epoch}, PNG val mix acc {val['acc_mix']:.4f})", flush=True)
    print(f"Done. Best PNG validation mix accuracy {best:.4f}. Outputs in {a.run_dir}")


if __name__ == "__main__":
    main()
