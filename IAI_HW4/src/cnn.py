"""A from-scratch CNN for real (0) versus AI-generated (1) images."""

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


class TextureCNN(nn.Module):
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

    @staticmethod
    def texture_stats(features):
        variance, mean = torch.var_mean(features.float(), dim=(-2, -1), unbiased=False)
        return torch.cat((mean, (variance + 1e-6).sqrt()), dim=1)

    def forward(self, pixels):
        # Dataset supplies uint8 RGB in [0, 255]. Keep small residual differences in fp32.
        rgb = pixels.float().div(127.5).sub(1)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            residuals = self.residuals(rgb)
        detail = self.detail_stem(residuals)
        fused = self.fusion(torch.cat((self.rgb_stem(rgb), detail), dim=1))
        stats = torch.cat((self.texture_stats(detail), self.texture_stats(fused)), dim=1)
        return self.classifier(stats).squeeze(1)

    def image_logits(self, crops):
        """One score per image, averaged over the same five crops in validation and inference."""
        images, views = crops.shape[:2]
        return self(crops.flatten(0, 1)).float().reshape(images, views).mean(dim=1)
