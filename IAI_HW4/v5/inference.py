"""Write submission_labels.csv (id,label) for the 10,000 test images with a V5 checkpoint.

    python inference.py --data-dir /content/data --checkpoint runs/v5/saved_models/best_model.pth \
        --output runs/v5/submission_labels.csv

Several checkpoints can be passed to average their logits (an ensemble).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import FileSet, build_model, predict_logits, read_samples


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, default=Path("submission_labels.csv"))
    p.add_argument("--threshold", type=float, default=0.0, help="logit threshold; >= threshold -> AI (1)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--save-logits", action="store_true")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = read_samples(a.data_dir, "submission")
    loader = DataLoader(FileSet(samples), batch_size=100, num_workers=a.workers)
    total = np.zeros(len(samples), dtype=np.float64)
    for ckpt in a.checkpoint:
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = build_model(saved["config"])
        model.load_state_dict(saved["model_state"])
        model.to(device).eval().to(memory_format=torch.channels_last)
        out = []
        for x, _, _ in loader:
            x = x.to(device).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out.append(predict_logits(model, x).float().cpu())
        total += torch.cat(out).numpy()
        print(f"{ckpt}: epoch {saved['epoch']}, PNG val {saved['val'].get('acc_mix', float('nan')):.4f}", flush=True)
    logits = total / len(a.checkpoint)
    labels = (logits >= a.threshold).astype(int)
    if a.output.resolve() == (a.data_dir / "submission_labels.csv").resolve():
        raise ValueError("Choose an output path different from the template.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows((s.image_id, int(l)) for s, l in zip(samples, labels))
    if a.save_logits:
        np.save(a.output.with_suffix(".logits.npy"), logits)
    print(f"Wrote {a.output} | predicted AI share {labels.mean():.3f}")


if __name__ == "__main__":
    main()
