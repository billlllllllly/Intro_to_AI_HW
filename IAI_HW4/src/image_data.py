"""Read the HW4 manifests and make local texture crops for the CNN."""

import csv
import io
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset


DEGRADATIONS = ("clean", "jpeg", "blur", "lowres")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# Center and four corners, in fractions of the available crop offset.
EVAL_OFFSETS = ((0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1))


@dataclass(frozen=True)
class Sample:
    image_id: str
    path: Path
    label: int | None = None
    degradation: str = ""


def read_samples(root: Path, split: str, *, allow_missing: bool = False) -> list[Sample]:
    """Match extensionless CSV IDs to images and keep the original row order."""
    if split not in {"train", "submission"}:
        raise ValueError("split must be train or submission")
    directory = root / split
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected image directory {directory}")
    paths = {}
    for path in directory.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            if path.stem in paths:
                raise ValueError(f"Multiple files match image ID {path.stem} in {directory}")
            paths[path.stem] = path

    manifest = root / f"{split}_labels.csv"
    samples = []
    seen = set()
    missing = []
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        required = {"id", "label", "degradation"} if split == "train" else {"id", "label"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"{manifest} needs the columns {sorted(required)}")
        for row in rows:
            image_id = row["id"]
            key = Path(image_id).stem
            if not key or key in seen:
                raise ValueError(f"Empty or duplicate image ID in {manifest}: {image_id!r}")
            seen.add(key)
            if key not in paths:
                missing.append(image_id)
                continue
            if split == "train":
                if row["label"] not in {"0", "1"} or row["degradation"] not in DEGRADATIONS:
                    raise ValueError(f"Invalid label or degradation for {image_id}")
                samples.append(Sample(image_id, paths[key], int(row["label"]), row["degradation"]))
            else:
                # The template labels are placeholders. Only the ID is used.
                samples.append(Sample(image_id, paths[key]))

    if missing and (not allow_missing or split == "submission"):
        hint = " Use --mode smoke for a partial local training set." if split == "train" else ""
        raise FileNotFoundError(
            f"{len(missing):,} of {len(seen):,} images listed in {manifest.name} are "
            f"missing from {directory} (first: {missing[0]}).{hint}"
        )
    if not samples:
        raise ValueError(f"No images in {directory} match {manifest.name}")
    return samples


def split_training(samples, val_fraction=0.15, seed=42, limit=None):
    """Seeded split within each (class, degradation) cell before augmentation."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.label, sample.degradation].append(sample)

    train, valid = [], []
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        # Keep singleton groups in training. Take quick subsets after establishing
        # the full split so a quick training ID never appears in full validation.
        n_valid = min(len(group) - 1, max(1, round(len(group) * val_fraction)))
        held_out, fitting = group[:n_valid], group[n_valid:]
        if limit is not None and limit < len(samples):
            share = limit / len(samples)
            held_out = held_out[:max(1, round(share * len(held_out)))]
            fitting = fitting[:max(1, round(share * len(fitting)))]
        valid.extend(held_out)
        train.extend(fitting)
    if not valid or len({s.label for s in train}) != 2:
        raise ValueError("Need both classes in training and at least one held-out image. "
                         "Download more training images.")
    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def degrade_patch(patch, kind):
    """Simulate one of the three competition degradations on a training crop."""
    if kind == "jpeg":
        with io.BytesIO() as buffer:
            patch.save(buffer, format="JPEG", quality=random.randint(45, 90))
            buffer.seek(0)
            with Image.open(buffer) as encoded:
                return encoded.convert("RGB")
    if kind == "blur":
        return patch.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.5)))
    if kind == "lowres":
        edge = max(1, round(patch.width * random.uniform(0.4, 0.8)))
        small = patch.resize((edge, edge), Image.Resampling.BOX)
        return small.resize(patch.size, Image.Resampling.BICUBIC)
    raise ValueError(f"Unknown degradation: {kind}")


class ImagePatches(Dataset):
    def __init__(self, samples, patch_size, *, training=False, degradation_prob=0.45):
        self.samples = samples
        self.patch_size = patch_size
        self.training = training
        self.degradation_prob = degradation_prob

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.path) as opened:
            image = opened.convert("RGB")  # Also handles grayscale images in train/.
        size = self.patch_size
        edge = min(size, image.width, image.height)
        dx, dy = image.width - edge, image.height - edge

        def crop_at(x, y):
            patch = image.crop((x, y, x + edge, y + edge))
            if edge < size:
                patch = patch.resize((size, size), Image.Resampling.BICUBIC)
            return patch

        def tensor(patch):
            # Keep loader batches compact. The CNN normalizes pixels on its device.
            return torch.from_numpy(np.array(patch, dtype=np.uint8)).permute(2, 0, 1)

        if self.training:
            patch = crop_at(random.randint(0, dx), random.randint(0, dy))
            if random.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if sample.degradation == "clean" and random.random() < self.degradation_prob:
                patch = degrade_patch(patch, random.choice(DEGRADATIONS[1:]))
            pixels = tensor(patch)
        else:
            pixels = torch.stack([tensor(crop_at(round(x * dx), round(y * dy)))
                                  for x, y in EVAL_OFFSETS])
        if sample.label is None:
            return pixels, sample.image_id
        return pixels, sample.label, sample.degradation


def make_loader(dataset, batch_size, workers, device, *, shuffle=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=device.type == "cuda",
                      persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))
