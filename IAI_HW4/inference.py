"""Write submission_labels.csv (id,label) for the 10,000 test images.

    python inference.py --data-dir <dir with submission/ and submission_labels.csv>

Defaults: saved_models/best_model.pth and its stored decision threshold (-0.403,
chosen by train.py so that 92% of the real validation PNGs stay correct). Label 1 = AI.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import FileSet, build_model, predict_logits, read_samples

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=HERE / "saved_models" / "best_model.pth")
    p.add_argument("--output", type=Path, default=Path("submission_labels.csv"))
    p.add_argument("--threshold", type=float, default=None,
                   help="logit threshold, >= threshold -> AI. Default: the checkpoint's stored threshold")
    p.add_argument("--real-acc", type=float, default=None,
                   help="recompute the threshold so this share of real validation PNGs stays correct")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--save-logits", action="store_true")
    a = p.parse_args()

    if a.output.resolve() == (a.data_dir / "submission_labels.csv").resolve():
        raise ValueError("Choose an output path different from the Kaggle template.")
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    threshold = saved.get("threshold", 0.0) if a.threshold is None else a.threshold
    if a.real_acc is not None:
        threshold = float(np.quantile(saved["val_real_logits"], a.real_acc))
    print(f"{a.checkpoint}: epoch {saved['epoch']}, PNG validation mix accuracy "
          f"{saved['val']['acc_mix']:.4f}, threshold {threshold:.4f}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(saved["config"])
    model.load_state_dict(saved["model_state"])
    model.to(device).eval().to(memory_format=torch.channels_last)

    samples = read_samples(a.data_dir, "submission")
    loader = DataLoader(FileSet(samples), batch_size=a.batch_size, num_workers=a.workers)
    out = []
    for x, _, _ in loader:
        x = x.to(device).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(predict_logits(model, x).float().cpu())
    logits = torch.cat(out).numpy()
    labels = (logits >= threshold).astype(int)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows((s.image_id, int(l)) for s, l in zip(samples, labels))
    if a.save_logits:
        np.save(a.output.with_suffix(".logits.npy"), logits)
    print(f"Wrote {a.output} | {len(labels)} images | predicted AI share {labels.mean():.3f}")


if __name__ == "__main__":
    main()
