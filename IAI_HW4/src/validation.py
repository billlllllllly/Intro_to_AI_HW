"""Evaluate the supplied validation split and matched copies of its clean images."""

from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset

from .cnn import batch_scores
from .image_data import DEGRADATIONS, ImagePatches, make_loader


PAIRED = (*DEGRADATIONS, "gray")
METRICS = [
    "val_loss", "val_acc", "val_macro_acc",
    *(f"val_{kind}_acc" for kind in DEGRADATIONS),
    *(f"paired_{kind}_acc" for kind in PAIRED),
]


# V3 reports original validation images. The 240-pixel boundary matches the V2 diagnostic.
DETAIL_GROUPS = ("clean_small_real", "clean_small_square_real", "clean_large_real",
                 "clean_small_ai", "clean_large_ai",
                 *(f"{kind}_{label}" for kind in DEGRADATIONS[1:] for label in ("real", "ai")))
DETAIL_METRICS = [f"val_{group}_{stat}" for group in DETAIL_GROUPS for stat in ("errors", "n")]


def validation_loader(valid, patch_size, context_scale, paired_per_class, crop_budget, workers, device,
                      *, adaptive=False):
    """Add controlled probes only after splitting. Every probe uses the same source IDs."""
    original = ImagePatches(valid, patch_size, context_scale=context_scale, adaptive=adaptive)
    parts = [original]
    clean = [sample for sample in valid if sample.degradation == "clean"]
    # split_training has already shuffled the held-out examples with a fixed seed.
    paired = []
    for label in (0, 1):
        paired.extend([s for s in clean if s.label == label][:paired_per_class])
    if paired:
        for kind in PAIRED:
            parts.append(ImagePatches(paired, patch_size, context_scale=context_scale,
                                      condition=kind, adaptive=adaptive))
    print(f"Validation counts {dict(Counter(s.degradation for s in valid))}, "
          f"{len(paired)} clean images per paired check", flush=True)
    return make_loader(ConcatDataset(parts), max(1, crop_budget // original.views), workers, device,
                       adaptive=adaptive)


def count_detail_metrics(counts, conditions, labels, geometry, correct):
    short_sides, squares = geometry
    for kind, label, short, square, hit in zip(conditions, labels.tolist(), short_sides.tolist(),
                                               squares.tolist(), correct.tolist()):
        if kind not in DEGRADATIONS:
            continue
        cls = "ai" if label else "real"
        if kind == "clean":
            size = "small" if short < 240 else "large"
            groups = [f"clean_{size}_{cls}"]
            if short < 240 and square and not label:
                groups.append("clean_small_square_real")
        else:
            groups = [f"{kind}_{cls}"]
        for group in groups:
            counts[f"val_{group}_n"] += 1
            counts[f"val_{group}_errors"] += int(not hit)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals, hits, losses = Counter(), Counter(), Counter()
    details = Counter()
    for crops, labels, conditions, *geometry in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits, _ = batch_scores(model, crops, device)
            logits = logits.cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation scores. Check the training loss.")
        loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
        correct = (logits >= 0) == labels
        if geometry:
            count_detail_metrics(details, conditions, labels, geometry[0], correct)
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
    if details:
        metrics.update({name: details[name] for name in DETAIL_METRICS})
    return metrics
