"""Frozen ImageNet backbone that turns an image into a grid of patch features (PatchCore-style)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision


class FeatureExtractor(torch.nn.Module):
    """Takes layer2 + layer3 features, locally averages them (3x3), fuses them and reduces
    the channel dimension to `out_dim` with adaptive average pooling (as in PatchCore)."""

    def __init__(self, backbone: str = "wide_resnet50_2", out_dim: int = 384, device: str = "cuda"):
        super().__init__()
        self.backbone_name, self.out_dim = backbone, out_dim
        self.device_str = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        net = getattr(torchvision.models, backbone)(weights="DEFAULT")
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
        self.pool = torch.nn.AvgPool2d(3, stride=1, padding=1)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval().to(self.device_str)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(self.device_str)

    @property
    def device(self) -> torch.device:
        return torch.device(self.device_str)

    # ---- pre-processing -------------------------------------------------
    def to_tensor(self, bgr: np.ndarray) -> torch.Tensor:
        """BGR uint8 HxWx3 -> normalised float tensor 1x3xHxW (no resizing)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        return ((t.to(self.device) - self.mean) / self.std)

    def preprocess(self, bgr: np.ndarray, long_side: int) -> torch.Tensor:
        """Resize so the long side == long_side (both dims rounded to a multiple of 32)."""
        h, w = bgr.shape[:2]
        s = long_side / max(h, w)
        nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
        return self.to_tensor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA))

    # ---- features -------------------------------------------------------
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: Bx3xHxW -> patch features BxhxwxD  (stride 8)."""
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2, f3 = self.pool(f2), self.pool(f3)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)                      # B, C, h, w
        B, C, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, C)         # (B*h*w), 1, C
        f = F.adaptive_avg_pool1d(f, self.out_dim).reshape(B, h, w, self.out_dim)
        return f
