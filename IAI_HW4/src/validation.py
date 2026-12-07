"""Evaluate the supplied validation split and matched copies of its clean images."""

from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset

from .image_data import DEGRADATIONS, ImagePatches, make_loader


PAIRED = (*DEGRADATIONS, "gray")
METRICS = [
    "val_loss", "val_acc", "val_macro_acc",
    *(f"val_{kind}_acc" for kind in DEGRADATIONS),
    *(f"paired_{kind}_acc" for kind in PAIRED),
]


def validation_loader(valid, patch_size, context_scale, paired_per_class, crop_budget, workers, device):
    """Add controlled probes only after splitting. Every probe uses the same source IDs."""
    original = ImagePatches(valid, patch_size, context_scale=context_scale)
    parts = [original]
    clean = [sample for sample in valid if sample.degradation == "clean"]
    # split_training has already shuffled the held-out examples with a fixed seed.
    paired = []
    for label in (0, 1):
        paired.extend([s for s in clean if s.label == label][:paired_per_class])
    if paired:
        for kind in PAIRED:
            parts.append(ImagePatches(paired, patch_size, context_scale=context_scale, condition=kind))
    print(f"Validation counts {dict(Counter(s.degradation for s in valid))}, "
          f"{len(paired)} clean images per paired check", flush=True)
    return make_loader(ConcatDataset(parts), max(1, crop_budget // original.views), workers, device)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals, hits, losses = Counter(), Counter(), Counter()
    for crops, labels, conditions in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model.image_logits(crops.to(device, non_blocking=True)).cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation scores. Check the training loss.")
        loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        correct = (logits >= 0) == labels
        for kind, hit, error in zip(conditions, correct.tolist(), loss.tolist()):
            totals[kind] += 1
            hits[kind] += int(hit)
            losses[kind] += error

    # Only the original examples determine checkpoint selection. In a local smoke
    # run, some natural conditions can be absent. Leave those columns blank.
    observed = [kind for kind in DEGRADATIONS if totals[kind]]
    count = sum(totals[kind] for kind in observed)
    metrics = {
        "val_loss": sum(losses[k] for k in observed) / count,
        "val_acc": sum(hits[k] for k in observed) / count,
        "val_macro_acc": sum(hits[k] / totals[k] for k in observed) / len(observed),
    }
    for key, n in totals.items():
        column = f"val_{key}_acc" if key in DEGRADATIONS else f"{key}_acc"
        metrics[column] = hits[key] / n
    return metrics
