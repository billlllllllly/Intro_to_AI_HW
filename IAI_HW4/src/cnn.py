"""CNNs trained from scratch for real (0) versus AI-generated (1) images."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def conv_stage(in_channels, out_channels, *, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                  padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(),
    )


class CropCNN(nn.Module):
    @staticmethod
    def texture_stats(features):
        variance, mean = torch.var_mean(features.float(), dim=(-2, -1), unbiased=False)
        return torch.cat((mean, (variance + 1e-6).sqrt()), dim=1)

    def image_logits(self, crops):
        """Use the same mean over locations and scales in validation and inference."""
        images, views = crops.shape[:2]
        return self(crops.flatten(0, 1)).float().reshape(images, views).mean(dim=1)


def batch_scores(model, crops, device, labels=None):
    """Return one logit per image and, during training, its mean-per-image BCE loss."""
    if isinstance(crops, torch.Tensor):
        pixels = crops.to(device, non_blocking=True)
        logits = model(pixels.reshape(-1, *pixels.shape[-3:])).float().view(len(pixels), -1)
        loss = None
        if labels is not None:
            targets = labels.float()[:, None].expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, targets)
        return logits.mean(dim=1), loss

    groups, counts = crops
    counts = counts.to(device, non_blocking=True)
    parts, indices = [], []
    for pixels, owners in groups:
        parts.append(model(pixels.to(device, non_blocking=True)).float())
        indices.append(owners.to(device, non_blocking=True))
    logits, owners = torch.cat(parts), torch.cat(indices)

    def image_means(values):
        return values.new_zeros(len(counts)).index_add_(0, owners, values) / counts

    loss = None
    if labels is not None:
        errors = F.binary_cross_entropy_with_logits(logits, labels[owners].float(), reduction="none")
        loss = image_means(errors).mean()
    return image_means(logits), loss


class TextureCNN(CropCNN):
    """Combine RGB context with local high-frequency evidence from the same crop."""

    def __init__(self):
        super().__init__()
        # Separable 5-tap Gaussian approximation, applied independently to R, G and B.
        taps = torch.tensor([1., 4., 6., 4., 1.]) / 16
        self.register_buffer("gaussian_kernel", torch.outer(taps, taps).expand(3, 1, 5, 5).contiguous())
        self.rgb_stem = conv_stage(3, 24, stride=2, kernel=5)
        self.detail_stem = conv_stage(6, 24, stride=2)
        self.fusion = nn.Sequential(
            conv_stage(48, 48, stride=2), conv_stage(48, 64),
            conv_stage(64, 80, stride=2), conv_stage(80, 96),
            conv_stage(96, 128, stride=2), conv_stage(128, 128),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * (24 + 128), 80), nn.SiLU(), nn.Dropout(0.25), nn.Linear(80, 1)
        )

    def residuals(self, rgb):
        """Gaussian high-pass and neighboring pixel relationships (NPR)."""
        smooth = F.conv2d(F.pad(rgb, (2, 2, 2, 2), mode="reflect"), self.gaussian_kernel, groups=3)
        # Top-left sample of each 2x2 neighborhood, reconstructed on the input grid.
        anchor = rgb[:, :, ::2, ::2]
        nearest = anchor.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        nearest = nearest[:, :, :rgb.shape[2], :rgb.shape[3]]
        return torch.cat((rgb - smooth, rgb - nearest), dim=1)

    def forward(self, pixels):
        # Dataset supplies uint8 RGB in [0, 255]. Keep small residual differences in fp32.
        rgb = pixels.float().div(127.5).sub(1)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = self.residuals(rgb)
        detail = self.detail_stem(residuals)
        fused = self.fusion(torch.cat((self.rgb_stem(rgb), detail), dim=1))
        stats = torch.cat((self.texture_stats(detail), self.texture_stats(fused)), dim=1)
        return self.classifier(stats).squeeze(1)


FEATURES = ("rgb", "gaussian", "npr", "dct")


class ResidualBlock(nn.Module):
    """Downsample both paths together whenever the spatial resolution changes."""

    def __init__(self, inputs, outputs, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            conv_stage(inputs, outputs, stride=stride),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Identity() if stride == 1 and inputs == outputs else nn.Sequential(
            nn.Conv2d(inputs, outputs, 1, stride=stride, bias=False),
            nn.BatchNorm2d(outputs),
        )

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


def dct_filters():
    """Orthonormal 8x8 DCT-II filters, excluding the block's mean brightness."""
    k = torch.arange(8, dtype=torch.float64)
    basis = torch.cos(math.pi / 8 * k[:, None] * (k + 0.5)) * math.sqrt(2 / 8)
    basis[0] /= math.sqrt(2)
    filters = torch.einsum("ai,bj->abij", basis, basis)
    return filters.reshape(64, 1, 8, 8)[1:].float()


class ForensicCNN(CropCNN):
    """V2 shares one RGB, luminance-detail and local-frequency encoder across scales."""

    def __init__(self, features=FEATURES, rgb_drop=0.15):
        super().__init__()
        if not features or not set(features).issubset(FEATURES):
            raise ValueError(f"Choose at least one feature from {FEATURES}")
        self.features = tuple(features)
        self.rgb_drop = rgb_drop if len(features) > 1 else 0.0
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        channels = 0
        if "rgb" in features:
            self.rgb = nn.Sequential(conv_stage(3, 16, stride=2, kernel=5), conv_stage(16, 16, stride=2))
            channels += 16
        if "gaussian" in features:
            # Two high-pass scales with a common center, computed in one convolution.
            small = torch.tensor([0., 0., 1., 2., 1., 0., 0.]) / 4
            large = torch.tensor([1., 6., 15., 20., 15., 6., 1.]) / 64
            kernels = torch.stack([torch.outer(t, t) for t in (small, large)])
            self.register_buffer("smoothing", kernels[:, None])
        detail_channels = 2 * sum(name in features for name in ("gaussian", "npr"))
        if detail_channels:
            self.detail = nn.Sequential(
                conv_stage(detail_channels, 24, stride=2), conv_stage(24, 32, stride=2)
            )
            channels += 32
        if "dct" in features:
            self.register_buffer("dct", dct_filters())
            self.frequency = conv_stage(63, 24, kernel=1)
            channels += 24

        self.fusion = nn.Sequential(
            conv_stage(channels, 64, kernel=1),
            ResidualBlock(64, 96, stride=2), ResidualBlock(96, 96),
            ResidualBlock(96, 144, stride=2), ResidualBlock(144, 144),
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * (channels + 144), 96), nn.SiLU(), nn.Dropout(0.25), nn.Linear(96, 1)
        )

    def residuals(self, gray):
        signals = []
        if "gaussian" in self.features:
            smooth = F.conv2d(F.pad(gray, (3, 3, 3, 3), mode="reflect"), self.smoothing)
            signals.append(gray - smooth)
        if "npr" in self.features:
            h, w = gray.shape[-2:]
            for step in (2, 4):
                anchors = gray[:, :, ::step, ::step]
                nearest = F.interpolate(anchors, scale_factor=step, mode="nearest")
                signals.append(gray - nearest[:, :, :h, :w])
        return torch.cat(signals, dim=1)

    def spectrum(self, gray):
        # Overlapping local blocks retain the spatial correspondence with both CNN stems.
        padded = F.pad(gray, (3, 4, 3, 4), mode="reflect")
        coefficients = F.conv2d(padded, self.dct, stride=4)
        return torch.log1p(10 * coefficients.abs())

    def forward(self, pixels):
        rgb = pixels.float().div(127.5).sub(1)
        branches = []
        if "rgb" in self.features:
            color = self.rgb(rgb)
            if self.training and self.rgb_drop:
                # Drop the whole color branch for a random subset of crops.
                gate = color.new_ones((len(color), 1, 1, 1))
                color = color * F.dropout(gate, p=self.rgb_drop, training=True)
            branches.append(color)
        # Preserve small differences when the learned layers run in mixed precision.
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            gray = (rgb * self.luma).sum(1, keepdim=True)
            if "gaussian" in self.features or "npr" in self.features:
                details = self.residuals(gray)
            if "dct" in self.features:
                spectrum = self.spectrum(gray)
        if "gaussian" in self.features or "npr" in self.features:
            branches.append(self.detail(details))
        if "dct" in self.features:
            branches.append(self.frequency(spectrum))
        shallow = torch.cat(branches, dim=1)
        deep = self.fusion(shallow)
        stats = torch.cat((self.texture_stats(shallow), self.texture_stats(deep)), dim=1)
        return self.classifier(stats).squeeze(1)


def build_model(version, features=FEATURES, rgb_drop=0.15):
    if version == "v1":
        return TextureCNN()
    if version in ("v2", "v3"):
        return ForensicCNN(features, rgb_drop)
    raise ValueError(f"Unsupported model version: {version}")
