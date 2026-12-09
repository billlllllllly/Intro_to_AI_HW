"""Controlled V2 comparisons. Each trial starts over with the same split and seed."""

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cnn import FEATURES
from .validation import DETAIL_METRICS, METRICS


STUDIES = {
    "single": {".": {}},
    "probability": {
        f"p{percent}": {"degradation_prob": percent / 100} for percent in (25, 45, 65)
    },
    "severity": {level: {"severity": level} for level in ("mild", "standard", "strong")},
    "combined": {
        "one-operation": {"combined_prob": 0.0},
        "include-lowres-jpeg": {"combined_prob": 0.2},
    },
    "rotations": {
        "flip-only": {"rotations": False},
        "quarter-turns": {"rotations": True},
    },
    "scales": {
        "native": {"context_scale": 1.0},
        "native-wide": {"context_scale": 1.5},
    },
    "color": {
        "original-color": {"grayscale_prob": 0.0, "rgb_drop": 0.0},
        "gray-only": {"grayscale_prob": 0.2, "rgb_drop": 0.0},
        "drop-only": {"grayscale_prob": 0.0, "rgb_drop": 0.15},
        "gray-and-drop": {"grayscale_prob": 0.2, "rgb_drop": 0.15},
    },
    # Disable color-branch dropout throughout this comparison so RGB alone is
    # evaluated with the same color path as RGB plus the other branches.
    "features": {
        name: {"features": features, "rgb_drop": 0.0}
        for name, features in {
            "rgb": ("rgb",),
            "rgb-gaussian": ("rgb", "gaussian"),
            "rgb-npr": ("rgb", "npr"),
            "rgb-detail": ("rgb", "gaussian", "npr"),
            "no-rgb": ("gaussian", "npr", "dct"),
            "all": FEATURES,
        }.items()
    },
}


def selection_key(row, balanced=True):
    overall = (row["val_acc"], -row["val_loss"])
    return (row["val_macro_acc"], *overall) if balanced else overall


def save_comparison(run_dir, results):
    """Keep a ranked table of completed trials even if a later one is interrupted."""
    ranked = sorted(results, key=selection_key, reverse=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=run_dir, delete=False)
    temp = Path(file.name)
    try:
        with file:
            details = [name for name in DETAIL_METRICS if name in ranked[0]]
            writer = csv.DictWriter(file, fieldnames=["trial", "epoch", *METRICS, *details])
            writer.writeheader()
            writer.writerows(ranked)
        temp.replace(run_dir / "comparison.csv")
    finally:
        temp.unlink(missing_ok=True)
