"""Shared V5 code: test-domain preprocessing, degradations, datasets and the CNN.

Why V5 differs from V1-V3
-------------------------
Every test image is a 224x224 PNG produced by the standard ImageNet evaluation
transform: resize the shorter side to 256 px (PIL bilinear), then center-crop 224.
About 40-45% of test images are then degraded (2x bicubic down/up "lowres",
Gaussian blur sigma~1, JPEG quality~60).

Most training images are instead full-size JPEGs (real: ImageNet sizes such as
500x375; Stable Diffusion: 512x512; ADM: 256x256), and only 3% are degraded.
Training on native-resolution crops lets a model learn size/resampling cues that
do not exist in the test set. V5 maps every training image into the test domain
first and degrades training images at the test-set rate.
"""

from __future__ import annotations

import csv
import io
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter

TEST_SIZE = 224
RESIZE_SHORT = 256
CACHE_SIZE = 240          # center region of the 256-resized image kept for crop jitter
JITTER = (CACHE_SIZE - TEST_SIZE) // 2
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEGRADATIONS = ("clean", "jpeg", "blur", "lowres")
# Degradation mix estimated from the unlabeled test images' statistics
# (used only to weight validation accuracy, never to train).
TEST_MIX = {"clean": 0.55, "jpeg": 0.14, "blur": 0.12, "lowres": 0.19}


# ----------------------------------------------------------------------------
# Manifest
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    image_id: str
    path: Path
    label: int = -1
    degradation: str = "clean"


def _index_dir(directory: Path) -> dict[str, Path]:
    paths = {}
    for path in directory.iterdir():
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
            paths[path.stem] = path
    return paths


def read_samples(data_dir: Path, split: str) -> list[Sample]:
    directory = data_dir / split
    manifest = data_dir / f"{split}_labels.csv"
    paths = _index_dir(directory)
    samples = []
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = Path(row["id"]).stem
            if key not in paths:
                raise FileNotFoundError(f"{row['id']} listed in {manifest.name} is missing from {directory}")
            if split == "train":
                samples.append(Sample(row["id"], paths[key], int(row["label"]), row["degradation"]))
            else:
                samples.append(Sample(row["id"], paths[key]))
    return samples


# ----------------------------------------------------------------------------
# Test-domain transform and degradations (PIL, to match the TA's pipeline)
# ----------------------------------------------------------------------------
def resize_short(img: Image.Image, short: int = RESIZE_SHORT) -> Image.Image:
    w, h = img.size
    if w <= h:
        size = (short, int(short * h / w))
    else:
        size = (int(short * w / h), short)
    return img.resize(size, Image.Resampling.BILINEAR)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    left, top = int(round((w - size) / 2.0)), int(round((h - size) / 2.0))
    return img.crop((left, top, left + size, top + size))


def to_cache_image(img: Image.Image, prescale: float = 1.0) -> tuple[np.ndarray, bool]:
    """Return a CACHE_SIZE square uint8 array and whether it was already 224 (native).

    Images that are already 224x224 were produced by the TA's pipeline, so they are
    stored as-is (padded) and always cropped at the center.
    """
    img = img.convert("RGB")
    if img.size == (TEST_SIZE, TEST_SIZE):
        arr = np.asarray(img)
        pad = JITTER
        return np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"), True
    if prescale != 1.0:
        w, h = img.size
        img = img.resize((max(8, round(w * prescale)), max(8, round(h * prescale))),
                         Image.Resampling.BILINEAR)
    img = center_crop(resize_short(img), CACHE_SIZE)
    return np.asarray(img), False


def test_domain(img: Image.Image) -> Image.Image:
    """Exact test transform for an arbitrary image."""
    img = img.convert("RGB")
    if img.size == (TEST_SIZE, TEST_SIZE):
        return img
    return center_crop(resize_short(img), TEST_SIZE)


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    with io.BytesIO() as buf:
        img.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        with Image.open(buf) as out:
            return out.convert("RGB")


def blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(sigma))


def lowres(img: Image.Image, factor: float = 2.0) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, round(w / factor)), max(1, round(h / factor))), Image.Resampling.BICUBIC)
    return small.resize((w, h), Image.Resampling.BICUBIC)


@dataclass
class AugConfig:
    degrade_prob: float = 0.5      # test set: ~45% degraded
    combo_prob: float = 0.1        # second degradation on top of the first
    light_jpeg_prob: float = 0.3   # q 85-98 on both classes: hides the q~96 re-encoding of train JPEGs
    gray_prob: float = 0.05
    vflip: bool = True


def random_degradation(img: Image.Image, rng: random.Random, kind: str | None = None) -> tuple[Image.Image, str]:
    kind = kind or rng.choices(("jpeg", "blur", "lowres"), weights=(0.33, 0.30, 0.37))[0]
    if kind == "jpeg":
        q = int(np.clip(rng.gauss(62, 12), 30, 95))
        return jpeg(img, q), kind
    if kind == "blur":
        return blur(img, float(np.clip(rng.gauss(1.0, 0.25), 0.4, 2.0))), kind
    factor = 2.0 if rng.random() < 0.75 else rng.uniform(1.5, 3.0)
    return lowres(img, factor), kind


def augment_224(img: Image.Image, already_degraded: bool, cfg: AugConfig, rng: random.Random) -> Image.Image:
    if not already_degraded:
        if rng.random() < cfg.light_jpeg_prob:
            img = jpeg(img, rng.randint(85, 98))
        if rng.random() < cfg.degrade_prob:
            img, first = random_degradation(img, rng)
            if rng.random() < cfg.combo_prob:
                other = rng.choice([k for k in ("jpeg", "blur", "lowres") if k != first])
                img, _ = random_degradation(img, rng, other)
    if rng.random() < cfg.gray_prob:
        img = img.convert("L").convert("RGB")
    return img


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)  # uint8 CHW; normalized on device


# ----------------------------------------------------------------------------
# Cache-backed datasets
# ----------------------------------------------------------------------------
class CacheTrainSet(torch.utils.data.Dataset):
    """Random test-domain views from the uint8 cache."""

    def __init__(self, cache_path: Path, n_total: int, indices, labels, native, degraded,
                 crop: int, cfg: AugConfig, seed: int = 0):
        self.cache_path, self.n_total = str(cache_path), n_total
        self.indices = np.asarray(indices)
        self.labels, self.native, self.degraded = labels, native, degraded
        self.crop, self.cfg, self.seed = crop, cfg, seed
        self.epoch = 0
        self._arr = None

    def _array(self):
        if self._arr is None:
            self._arr = np.load(self.cache_path, mmap_mode="r")
        return self._arr

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        rng = random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + idx)
        arr = self._array()[idx]
        if self.native[idx]:
            ox = oy = JITTER
        else:
            ox, oy = rng.randint(0, 2 * JITTER), rng.randint(0, 2 * JITTER)
        img = Image.fromarray(np.ascontiguousarray(arr[oy:oy + TEST_SIZE, ox:ox + TEST_SIZE]))
        img = augment_224(img, bool(self.degraded[idx]), self.cfg, rng)
        x = to_tensor(img)
        if self.crop < TEST_SIZE:
            cx, cy = rng.randint(0, TEST_SIZE - self.crop), rng.randint(0, TEST_SIZE - self.crop)
            x = x[:, cy:cy + self.crop, cx:cx + self.crop]
        if rng.random() < 0.5:
            x = x.flip(2)
        if self.cfg.vflip and rng.random() < 0.5:
            x = x.flip(1)
        return x, torch.tensor(float(self.labels[idx]))


class CacheEvalSet(torch.utils.data.Dataset):
    """Deterministic center 224 view; optional seeded synthetic degradation."""

    def __init__(self, cache_path: Path, indices, labels, native, synth_degrade: bool = False, seed: int = 123,
                 degradation=None):
        self.cache_path = str(cache_path)
        self.degradation = degradation
        self.indices = np.asarray(indices)
        self.labels, self.native = labels, native
        self.synth, self.seed = synth_degrade, seed
        self._arr = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._arr is None:
            self._arr = np.load(self.cache_path, mmap_mode="r")
        idx = int(self.indices[i])
        arr = self._arr[idx]
        img = Image.fromarray(np.ascontiguousarray(arr[JITTER:JITTER + TEST_SIZE, JITTER:JITTER + TEST_SIZE]))
        kind = "clean" if self.degradation is None else str(self.degradation[idx])
        if self.synth:
            rng = random.Random(self.seed * 7919 + idx)
            r = rng.random()
            if r < 0.45:
                img, kind = random_degradation(img, rng)
        return to_tensor(img), torch.tensor(float(self.labels[idx])), DEGRADATIONS.index(kind)


class FileSet(torch.utils.data.Dataset):
    """Images read from disk and mapped to the test domain (submission / PNG validation)."""

    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        with Image.open(s.path) as im:
            img = test_domain(im)
        return to_tensor(img), torch.tensor(float(s.label)), DEGRADATIONS.index(s.degradation)


# ----------------------------------------------------------------------------
# Model: a from-scratch, fully convolutional artifact detector
# ----------------------------------------------------------------------------
class HighPass(nn.Module):
    """Fixed residual filters suggested by the TA: Gaussian residual and NPR-style
    neighbour differences. No learned weights; computed per RGB channel."""

    def __init__(self):
        super().__init__()
        g = torch.tensor([1.0, 2.0, 1.0])
        g = (g[:, None] * g[None, :]) / 16.0
        gauss_res = -g.clone()
        gauss_res[1, 1] += 1.0                       # x - blur3(x)
        lap = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])  # second derivative
        k = torch.stack([gauss_res, lap / 4.0])      # (2, 3, 3)
        self.register_buffer("kernel", k[:, None].repeat(3, 1, 1, 1))  # (6,1,3,3) depthwise x2
        self.out_channels = 6

    def forward(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.kernel, groups=3) * 4.0


class StdConv2d(nn.Conv2d):
    """Weight-standardized convolution. Each filter is rescaled to zero mean and
    unit L2 norm in fp32 before use, so outputs cannot grow with the weight norm.
    V5.0 lacked this: conv outputs reached variance ~3e6, overflowed float16 under
    mixed precision at epoch 12 and turned the BatchNorm running stats into NaN."""

    def forward(self, x):
        w = self.weight.float()
        w = w - w.mean((1, 2, 3), keepdim=True)
        w = w / (w.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-5)
        return F.conv2d(x, w.to(x.dtype) if not torch.is_autocast_enabled() else w, self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


def _conv(ws: bool):
    return StdConv2d if ws else nn.Conv2d


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, ws=False):
        super().__init__()
        Conv = _conv(ws)
        self.conv1 = Conv(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = Conv(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.AvgPool2d(stride) if stride > 1 else nn.Identity(),
                Conv(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + (x if self.short is None else self.short(x)), inplace=True)


class V5Net(nn.Module):
    """Full-resolution stem (no early stride, so high-frequency traces survive),
    four residual stages, and mean+std global pooling for a size-agnostic head."""

    def __init__(self, width: int = 32, highpass: bool = True, dropout: float = 0.3, ws: bool = True):
        super().__init__()
        Conv = _conv(ws)
        self.highpass = HighPass() if highpass else None
        cin = 3 + (self.highpass.out_channels if highpass else 0)
        w = width
        self.stem = nn.Sequential(
            Conv(cin, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
            Conv(w, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        self.stages = nn.Sequential(
            ResBlock(w, 2 * w, 2, ws), ResBlock(2 * w, 2 * w, 1, ws),
            ResBlock(2 * w, 4 * w, 2, ws), ResBlock(4 * w, 4 * w, 1, ws),
            ResBlock(4 * w, 8 * w, 2, ws), ResBlock(8 * w, 8 * w, 1, ws),
            ResBlock(8 * w, 8 * w, 2, ws))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(16 * w, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():
            if isinstance(m, ResBlock):
                nn.init.zeros_(m.bn2.weight)  # residual branches start as identity

    def forward(self, x_uint8_or_float):
        x = x_uint8_or_float
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        parts = [(x - 0.5) / 0.25]
        if self.highpass is not None:
            parts.append(self.highpass(x) / 0.05)
        h = self.stages(self.stem(torch.cat(parts, 1))).float()  # pool in fp32
        pooled = torch.cat([h.mean((2, 3)), h.flatten(2).std(2)], 1)
        return self.fc(self.drop(pooled)).squeeze(1)


def build_model(cfg: dict) -> V5Net:
    return V5Net(width=cfg.get("width", 32), highpass=cfg.get("highpass", True),
                 dropout=cfg.get("dropout", 0.3), ws=cfg.get("ws", False))


@torch.no_grad()
def predict_logits(model, x, tta: bool = True):
    out = model(x)
    if tta:
        out = (out + model(x.flip(3))) / 2
    return out
