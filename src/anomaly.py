"""Anomaly-detection models for Phase 4 (imported by 06, 07 and the ROS 2 node).

Two approaches, as promised in the proposal:

1. PatchCore (Roth et al., 2022) — memory-bank / nearest-neighbour method.
   * Run a frozen ImageNet CNN over DEFECT-FREE images, keep mid-level patch features.
   * Shrink that "memory bank" with greedy coreset sampling.
   * At test time each patch's anomaly score = distance to its nearest normal patch.
     Image score = max patch score; the patch scores also give a heat-map.

2. Deep SVDD (Ruff et al., 2018) — one-class classification.
   * Small head on top of the same frozen features, trained to map every normal image
     close to a centre c. Score = squared distance to c.

Neither needs defect labels, so they can flag defect types that are missing from the
YOLO training set — that is the point of Objective 3.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def to_tensor(imgs_bgr: list[np.ndarray], size: int) -> torch.Tensor:
    tf = T.Compose([T.ToTensor(), T.Resize((size, size), antialias=True), T.Normalize(MEAN, STD)])
    return torch.stack([tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs_bgr])


class FeatureExtractor(nn.Module):
    """Frozen backbone returning locally-aware patch features from layer2 + layer3."""

    def __init__(self, backbone: str = "wide_resnet50_2", pretrained: bool = True):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        if not pretrained:
            torch.manual_seed(0)  # so a saved model reloads the SAME random backbone (smoke tests only)
        net =getattr(torchvision.models, backbone)(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)                       # 3x3 neighbourhood aggregation
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], 1)                         # B x C x h x w


def greedy_coreset(feats: torch.Tensor, ratio: float, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """k-centre greedy selection on a random projection (as in the PatchCore paper)."""
    n = feats.shape[0]
    k = max(1, int(n * ratio))
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=g).to(feats.device)
    z = feats @ proj
    idx = [int(torch.randint(n, (1,), generator=g))]
    min_d = torch.cdist(z, z[idx[-1]:idx[-1] + 1]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(min_d))
        idx.append(i)
        min_d = torch.minimum(min_d, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return feats[idx]


class PatchCore:
    def __init__(self, backbone="wide_resnet50_2", imgsz=224, coreset_ratio=0.01, pretrained=True, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = FeatureExtractor(backbone, pretrained).to(self.device)
        self.imgsz, self.ratio, self.backbone = imgsz, coreset_ratio, backbone
        self.max_patches = 100_000 if self.device == "cpu" else 1_000_000
        self.bank: torch.Tensor | None = None
        self.threshold: float | None = None

    def _patches(self, imgs):
        f = self.fe(to_tensor(imgs, self.imgsz).to(self.device))
        B, C, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(B, h * w, C), (h, w)

    def fit(self, normal_imgs: list[np.ndarray], batch: int = 16):
        feats = []
        for i in range(0, len(normal_imgs), batch):
            p, _ = self._patches(normal_imgs[i:i + batch])
            feats.append(p.reshape(-1, p.shape[-1]).cpu())
        feats = torch.cat(feats)
        n_all = feats.shape[0]
        if n_all > self.max_patches:  # greedy coreset is O(N*k): cap N with a random pre-sample
            g = torch.Generator().manual_seed(0)
            feats = feats[torch.randperm(n_all, generator=g)[: self.max_patches]]
        k = max(1, int(n_all * self.ratio))
        print(f"PatchCore: {n_all:,} patches -> coreset of {k:,} (from {feats.shape[0]:,} candidates)")
        self.bank = greedy_coreset(feats.to(self.device), k / feats.shape[0])
        return self

    @torch.no_grad()
    def score(self, imgs: list[np.ndarray], batch: int = 16):
        """Returns (image_scores [N], anomaly_maps [N, imgsz, imgsz])."""
        scores, maps = [], []
        for i in range(0, len(imgs), batch):
            p, (h, w) = self._patches(imgs[i:i + batch])
            d = torch.cdist(p, self.bank.unsqueeze(0).expand(p.shape[0], -1, -1)).min(-1).values  # B x hw
            amap = F.interpolate(d.reshape(-1, 1, h, w), size=(self.imgsz, self.imgsz), mode="bilinear")
            amap = torchvision.transforms.functional.gaussian_blur(amap, 9, 4.0)[:, 0]
            scores.append(amap.flatten(1).max(1).values.cpu()); maps.append(amap.cpu())
        return torch.cat(scores).numpy(), torch.cat(maps).numpy()

    def save(self, path):
        torch.save(dict(kind="patchcore", bank=self.bank.cpu(), backbone=self.backbone, imgsz=self.imgsz,
                        ratio=self.ratio, threshold=self.threshold), path)


class DeepSVDD:
    def __init__(self, backbone="resnet18", imgsz=224, pretrained=True, device=None, rep_dim=128):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = FeatureExtractor(backbone, pretrained).to(self.device)
        self.backbone, self.imgsz = backbone, imgsz
        c_in = self.fe(torch.zeros(1, 3, imgsz, imgsz, device=self.device)).shape[1]
        # bias-free head (avoids the trivial "collapse to c" solution — see Ruff et al.)
        self.head = nn.Sequential(nn.Linear(c_in, 256, bias=False), nn.LeakyReLU(),
                                  nn.Linear(256, rep_dim, bias=False)).to(self.device)
        self.c: torch.Tensor | None = None
        self.threshold: float | None = None

    def _emb(self, imgs):
        f = self.fe(to_tensor(imgs, self.imgsz).to(self.device))
        return self.head(f.mean((2, 3)))

    def fit(self, normal_imgs, epochs=30, batch=32, lr=1e-4):
        with torch.no_grad():
            self.c = torch.cat([self._emb(normal_imgs[i:i + batch]) for i in range(0, len(normal_imgs), batch)]).mean(0)
            self.c[(self.c.abs() < 0.1)] = 0.1  # keep c away from 0
        opt = torch.optim.Adam(self.head.parameters(), lr=lr, weight_decay=1e-6)
        for ep in range(epochs):
            perm, tot = np.random.permutation(len(normal_imgs)), 0.0
            for i in range(0, len(perm), batch):
                z = self._emb([normal_imgs[j] for j in perm[i:i + batch]])
                loss = ((z - self.c) ** 2).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
            if ep % 5 == 0 or ep == epochs - 1:
                print(f"  DeepSVDD epoch {ep + 1}/{epochs} loss {tot:.4f}")
        return self

    @torch.no_grad()
    def score(self, imgs, batch=32):
        s = torch.cat([((self._emb(imgs[i:i + batch]) - self.c) ** 2).sum(1) for i in range(0, len(imgs), batch)])
        return s.cpu().numpy(), None

    def save(self, path):
        torch.save(dict(kind="svdd", head=self.head.state_dict(), c=self.c.cpu(), backbone=self.backbone,
                        imgsz=self.imgsz, threshold=self.threshold), path)


def load_anomaly_model(path, device=None, pretrained=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["kind"] == "patchcore":
        m = PatchCore(ck["backbone"], ck["imgsz"], ck["ratio"], pretrained, device)
        m.bank = ck["bank"].to(m.device)
    else:
        m = DeepSVDD(ck["backbone"], ck["imgsz"], pretrained, device)
        m.head.load_state_dict(ck["head"]); m.c = ck["c"].to(m.device)
    m.threshold = ck["threshold"]
    return m
