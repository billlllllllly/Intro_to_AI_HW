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
from torch.utils.data import DataLoader, Dataset, default_collate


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


# JPEG quality, Gaussian radius, and remaining fraction of each side.
SEVERITIES = {
    "mild": {"jpeg": (65, 95), "blur": (0.3, 1.0), "lowres": (0.65, 0.9)},
    "standard": {"jpeg": (45, 90), "blur": (0.4, 1.5), "lowres": (0.4, 0.8)},
    "strong": {"jpeg": (30, 70), "blur": (0.8, 2.0), "lowres": (0.3, 0.65)},
}
# Every paired validation condition is generated from the same held-out clean images.
CHECK_STRENGTHS = {"jpeg": 60, "blur": 1.0, "lowres": 0.5}
QUARTER_TURNS = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                 Image.Transpose.ROTATE_270)


def degrade_patch(patch, kind, *, severity="standard", strength=None, rng=random):
    """Apply a random training strength or an explicit, reproducible evaluation value."""
    if strength is None:
        bounds = SEVERITIES[severity][kind]
        strength = rng.randint(*bounds) if kind == "jpeg" else rng.uniform(*bounds)
    if kind == "jpeg":
        with io.BytesIO() as buffer:
            patch.save(buffer, format="JPEG", quality=strength)
            buffer.seek(0)
            with Image.open(buffer) as encoded:
                return encoded.convert("RGB")
    if kind == "blur":
        return patch.filter(ImageFilter.GaussianBlur(strength))
    if kind == "lowres":
        size = tuple(max(1, round(side * strength)) for side in patch.size)
        small = patch.resize(size, Image.Resampling.BOX)
        return small.resize(patch.size, Image.Resampling.BICUBIC)
    raise ValueError(f"Unknown degradation: {kind}")


@dataclass(frozen=True)
class Augmentation:
    rotations: bool = True
    grayscale_prob: float = 0.2
    combined_prob: float = 0.2
    severity: str = "standard"

    def apply(self, image, clean, degradation_prob):
        # Sampling one seed per image keeps later crop locations independent of
        # the number of operations used for a particular degradation policy.
        rng = random.Random(random.getrandbits(64))
        turn = rng.choice(QUARTER_TURNS)
        if self.rotations and turn is not None:
            image = image.transpose(turn)
        # Together with quarter turns, mirroring also covers vertical flips.
        if rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rng.random() < self.grayscale_prob:
            image = image.convert("L").convert("RGB")
        if clean and rng.random() < degradation_prob:
            if rng.random() < self.combined_prob:
                image = degrade_patch(image, "lowres", severity=self.severity, rng=rng)
                kind = "jpeg"
            else:
                kind = rng.choice(DEGRADATIONS[1:])
            image = degrade_patch(image, kind, severity=self.severity, rng=rng)
        return image


def crop_box(image, size, x, y, scale):
    edge = min(round(scale * size), image.width, image.height)
    left = round(x * (image.width - edge))
    top = round(y * (image.height - edge))
    return left, top, left + edge, top + edge


def extract_crop(image, box, size):
    patch = image.crop(box)
    if patch.width != size:
        patch = patch.resize((size, size), Image.Resampling.BICUBIC)
    return patch


def crop_at(image, size, x, y, scale=1.0):
    """Take a crop at a relative location with the original V1/V2 sizing policy."""
    return extract_crop(image, crop_box(image, size, x, y, scale), size)


def to_pixels(patch):
    # Keep multi-view loader batches compact. The network normalizes on its device.
    return torch.from_numpy(np.array(patch, dtype=np.uint8)).permute(2, 0, 1)


def adaptive_crops(image, patch_size, offsets, scales):
    """Choose the native side from the source resolution, then score each box once."""
    short_side = min(image.size)
    if short_side >= round(1.5 * patch_size):
        native = patch_size
    elif short_side >= patch_size:
        native = round(0.8 * patch_size)
    else:
        native = min(short_side, round(0.6 * patch_size))
    # The minimum keeps every spatial layer usable even with one tiny crop in a batch.
    output_size = max(32, native)
    boxes = dict.fromkeys(crop_box(image, native, x, y, scale)
                          for x, y in offsets for scale in scales)
    return torch.stack([to_pixels(extract_crop(image, box, output_size)) for box in boxes])


def collate_adaptive(batch):
    """Pack equal-sized views together and retain the source image index for each view."""
    views, *fields = zip(*batch)
    by_size = defaultdict(list)
    for image_index, image_views in enumerate(views):
        by_size[image_views.shape[-1]].append((image_index, image_views))
    groups = []
    for entries in by_size.values():
        pixels = torch.cat([v for _, v in entries])
        owners = torch.cat([torch.full((len(v),), i, dtype=torch.long) for i, v in entries])
        groups.append((pixels, owners))
    counts = torch.tensor([len(v) for v in views], dtype=torch.long)
    return (groups, counts), *(default_collate(field) for field in fields)


class ImagePatches(Dataset):
    def __init__(self, samples, patch_size, *, training=False, degradation_prob=0.45,
                 augmentation=None, context_scale=1.0, condition=None, adaptive=False):
        if training and condition is not None:
            raise ValueError("Fixed validation conditions cannot be used for training.")
        self.samples = samples
        self.patch_size = patch_size
        self.training = training
        self.degradation_prob = degradation_prob
        self.augmentation = augmentation
        self.scales = (1.0, context_scale) if context_scale > 1 else (1.0,)
        self.condition = condition
        self.adaptive = adaptive
        self.views = (1 if training else len(EVAL_OFFSETS)) * len(self.scales)

    def __len__(self):
        return len(self.samples)

    def _legacy_crop(self, image, clean):
        # Reproduce the original single-crop training policy for the V1 baseline.
        size = self.patch_size
        edge = min(size, image.width, image.height)
        left = random.randint(0, image.width - edge)
        top = random.randint(0, image.height - edge)
        patch = image.crop((left, top, left + edge, top + edge))
        if edge < size:
            patch = patch.resize((size, size), Image.Resampling.BICUBIC)
        if random.random() < 0.5:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if clean and random.random() < self.degradation_prob:
            patch = degrade_patch(patch, random.choice(DEGRADATIONS[1:]))
        return to_pixels(patch)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.path) as opened:
            image = opened.convert("RGB")
        clean = sample.degradation == "clean"
        if self.training and self.augmentation is None:
            return self._legacy_crop(image, clean), sample.label, sample.degradation

        offsets = EVAL_OFFSETS
        if self.training:
            # Both scales see the same image, orientation and degradation.
            image = self.augmentation.apply(image, clean, self.degradation_prob)
            offsets = ((random.random(), random.random()),)
        elif self.condition == "gray":
            image = image.convert("L").convert("RGB")
        elif self.condition in CHECK_STRENGTHS:
            image = degrade_patch(image, self.condition, strength=CHECK_STRENGTHS[self.condition])

        if self.adaptive:
            pixels = adaptive_crops(image, self.patch_size, offsets, self.scales)
        else:
            pixels = torch.stack([
                to_pixels(crop_at(image, self.patch_size, x, y, scale))
                for x, y in offsets for scale in self.scales
            ])
        if sample.label is None:
            return pixels, sample.image_id
        group = f"paired_{self.condition}" if self.condition else sample.degradation
        if self.adaptive and not self.training:
            return pixels, sample.label, group, (min(image.size), image.width == image.height)
        return pixels, sample.label, group


def make_loader(dataset, batch_size, workers, device, *, shuffle=False, seed=42, adaptive=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=device.type == "cuda",
                      collate_fn=collate_adaptive if adaptive else None,
                      persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))
