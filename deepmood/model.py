"""A small CNN trained FROM SCRATCH for reference-guided photographic mood transfer.

Architecture: dual-branch conditional residual CNN. The reference branch encodes
both its appearance and global channel statistics. A trainable affine head and a
spatial refinement CNN modify the content. Nothing is downloaded or pretrained.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def stats(x: torch.Tensor) -> torch.Tensor:
    """Per-image RGB mean and std, shape (N,6), gradients supported."""
    mu = x.mean((2, 3))
    sd = x.std((2, 3), unbiased=False).clamp_min(1e-4)
    return torch.cat([mu, sd], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + 0.2 * self.conv2(self.activation(self.conv1(x))))


class MoodTransferNet(nn.Module):
    """Produce output RGB image given content and reference RGB images in [0,1].

    Inputs may have different spatial sizes, but must have same batch size.
    Output has same spatial dimensions as the content image.
    """
    def __init__(self, width: int = 24):
        super().__init__()
        self.width = width
        self.reference_encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(12, width, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        # Source/reference statistics (12) + trainable learned appearance (width).
        self.condition = nn.Sequential(
            nn.Linear(width + 12, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
        self.affine = nn.Linear(64, 6)
        # The local pathway learns spatially adaptive changes beyond a global filter.
        self.spatial = nn.Sequential(
            nn.Conv2d(3 + 6 + 64, width, 3, padding=1), nn.ReLU(inplace=True),
            ResidualBlock(width), ResidualBlock(width),
            nn.Conv2d(width, 3, 3, padding=1),
        )
        # Begin as the identity transformation, useful for training stability.
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def forward(self, content: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if content.ndim != 4 or reference.ndim != 4 or content.shape[1] != 3 or reference.shape[1] != 3:
            raise ValueError("Expected RGB images with shapes [batch,3,height,width].")
        if content.shape[0] != reference.shape[0]:
            raise ValueError("Content and reference batch sizes must match.")
        if min(*content.shape[-2:], *reference.shape[-2:]) < 8:
            raise ValueError("Image height and width must be at least 8 pixels.")
        features = self.reference_encoder(reference)
        content_stats = stats(content)
        reference_stats = stats(reference)
        cond = self.condition(torch.cat([features, content_stats, reference_stats], dim=1))
        affine = self.affine(cond).view(-1, 6, 1, 1)
        # Bounded per-channel gains/offsets help preserve structure.
        gains = 1.0 + 0.75 * torch.tanh(affine[:, :3])
        shifts = 0.45 * torch.tanh(affine[:, 3:])
        transformed = content * gains + shifts
        n, _, h, w = content.shape
        conditioning = torch.cat([content_stats, reference_stats], dim=1)
        conditioning = conditioning[:, :3] - conditioning[:, 6:9]  # RGB mean delta
        spread = (content_stats[:, 3:] - reference_stats[:, 3:])
        statistic_maps = torch.cat([conditioning, spread], dim=1)[:, :, None, None].expand(-1, -1, h, w)
        condition_maps = cond[:, :, None, None].expand(-1, -1, h, w)
        residual = 0.25 * torch.tanh(self.spatial(torch.cat([content, statistic_maps, condition_maps], dim=1)))
        # Clamp only at inference; training retains gradients outside [0,1].
        return transformed + residual


def model_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
