"""Two anomaly detectors that share one feature extractor (Phase 4: prototype both, keep the better):

  * PatchCore  - reconstruction/memory-bank style: distance to nearest 'normal' patch.
  * DeepSVDD   - one-class: a small MLP maps normal patches into a hypersphere; score = distance
                 from the centre.

Both output a patch-score grid -> upsampled + blurred anomaly map -> normalised to 0..1,
where 0.5 equals the calibrated threshold (99th percentile of held-out NORMAL image scores).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from .features import FeatureExtractor


@torch.no_grad()
def extract_patches(fx: FeatureExtractor, tiles: list[np.ndarray], batch: int = 16) -> torch.Tensor:
    """All patch features of a list of equally-sized BGR tiles -> (N_patches, D) on CPU."""
    out = []
    for i in range(0, len(tiles), batch):
        x = torch.cat([fx.to_tensor(t) for t in tiles[i:i + batch]])
        out.append(fx(x).reshape(-1, fx.out_dim).cpu())
    return torch.cat(out)


class AnomalyModel:
    kind = "base"

    def __init__(self, fx: FeatureExtractor):
        self.fx = fx
        self.threshold = 1.0

    # --- to implement ---------------------------------------------------
    def patch_scores(self, feats: torch.Tensor) -> torch.Tensor:  # BxhxwxD -> Bxhxw
        raise NotImplementedError

    def state(self) -> dict:
        raise NotImplementedError

    # --- shared ---------------------------------------------------------
    @torch.no_grad()
    def raw_map(self, x: torch.Tensor) -> np.ndarray:
        """x: Bx3xHxW -> raw anomaly maps BxHxW (numpy)."""
        s = self.patch_scores(self.fx(x))[:, None]
        s = F.interpolate(s, size=x.shape[-2:], mode="bilinear", align_corners=False)
        s = gaussian_blur(s, kernel_size=33, sigma=4.0)
        return s[:, 0].float().cpu().numpy()

    def normalise(self, raw: np.ndarray) -> np.ndarray:
        return np.clip(raw / (2.0 * self.threshold), 0.0, 1.0)

    def predict(self, bgr: np.ndarray, long_side: int) -> np.ndarray:
        """BGR frame -> normalised map (HxW at the network's input size)."""
        return self.normalise(self.raw_map(self.fx.preprocess(bgr, long_side)))[0]

    def image_scores(self, tiles: list[np.ndarray], batch: int = 16) -> np.ndarray:
        """Max of raw map per image (image-level anomaly score)."""
        out = []
        for i in range(0, len(tiles), batch):
            x = torch.cat([self.fx.to_tensor(t) for t in tiles[i:i + batch]])
            out.extend(self.raw_map(x).reshape(x.shape[0], -1).max(axis=1))
        return np.asarray(out)

    def calibrate(self, normal_tiles: list[np.ndarray], percentile: float = 99.0) -> float:
        scores = self.image_scores(normal_tiles)
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def save(self, path: str) -> None:
        torch.save({"kind": self.kind, "backbone": self.fx.backbone_name, "out_dim": self.fx.out_dim,
                    "threshold": self.threshold, **self.state()}, path)


class PatchCore(AnomalyModel):
    kind = "patchcore"

    def __init__(self, fx: FeatureExtractor, bank: torch.Tensor | None = None):
        super().__init__(fx)
        self.bank = bank

    @staticmethod
    def greedy_coreset(feats: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
        """k-center greedy subsampling in a random low-dim projection (fast approximation)."""
        N = feats.shape[0]
        if n >= N:
            return feats
        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = (torch.randn(feats.shape[1], proj_dim, generator=g) / proj_dim ** 0.5).to(feats.device)
        z = feats @ proj
        idx = [int(torch.randint(0, N, (1,), generator=g))]
        min_d = torch.cdist(z, z[idx[0]:idx[0] + 1]).squeeze(1)
        for _ in range(n - 1):
            i = int(torch.argmax(min_d))
            idx.append(i)
            min_d = torch.minimum(min_d, torch.cdist(z, z[i:i + 1]).squeeze(1))
        return feats[torch.tensor(idx, device=feats.device)]

    def fit(self, tiles: list[np.ndarray], coreset_ratio: float = 0.05) -> None:
        feats = extract_patches(self.fx, tiles).to(self.fx.device)
        self.bank = self.greedy_coreset(feats, max(1, int(len(feats) * coreset_ratio)))
        print(f"[patchcore] memory bank: {tuple(self.bank.shape)} (from {len(feats):,} patches)")

    @torch.no_grad()
    def patch_scores(self, feats: torch.Tensor) -> torch.Tensor:
        B, h, w, D = feats.shape
        q = feats.reshape(-1, D)
        out = torch.empty(q.shape[0], device=q.device)
        for i in range(0, q.shape[0], 4096):                  # chunk to bound GPU memory
            out[i:i + 4096] = torch.cdist(q[i:i + 4096], self.bank).min(dim=1).values
        return out.view(B, h, w)

    def state(self) -> dict:
        return {"bank": self.bank.cpu()}


class DeepSVDD(AnomalyModel):
    kind = "deepsvdd"

    def __init__(self, fx: FeatureExtractor, hidden: int = 256, out: int = 64):
        super().__init__(fx)
        D = fx.out_dim
        # bias=False is required by Deep SVDD (prevents the trivial constant-output solution)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(D, hidden, bias=False), torch.nn.LeakyReLU(0.1),
            torch.nn.Linear(hidden, out, bias=False)).to(fx.device)
        self.c: torch.Tensor | None = None

    def fit(self, tiles: list[np.ndarray], epochs: int = 30, lr: float = 1e-3,
            batch: int = 4096, max_patches: int = 500_000) -> None:
        feats = extract_patches(self.fx, tiles)
        if len(feats) > max_patches:
            feats = feats[torch.randperm(len(feats))[:max_patches]]
        feats = feats.to(self.fx.device)
        with torch.no_grad():
            c = self.net(feats[:50_000]).mean(0)
            c[(c.abs() < 0.1) & (c < 0)] = -0.1
            c[(c.abs() < 0.1) & (c >= 0)] = 0.1
        self.c = c
        opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-6)
        for ep in range(epochs):
            perm = torch.randperm(len(feats), device=feats.device)
            total = 0.0
            for i in range(0, len(feats), batch):
                z = self.net(feats[perm[i:i + batch]])
                loss = ((z - self.c) ** 2).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                total += float(loss) * z.shape[0]
            if ep % 5 == 0 or ep == epochs - 1:
                print(f"[deepsvdd] epoch {ep + 1}/{epochs} loss {total / len(feats):.4f}")

    @torch.no_grad()
    def patch_scores(self, feats: torch.Tensor) -> torch.Tensor:
        B, h, w, D = feats.shape
        z = self.net(feats.reshape(-1, D))
        return ((z - self.c) ** 2).sum(1).sqrt().view(B, h, w)

    def state(self) -> dict:
        return {"net": self.net.state_dict(), "c": self.c.cpu(), "hidden": self.net[0].out_features,
                "out": self.net[2].out_features}


def load_anomaly(path: str, device: str = "cuda") -> AnomalyModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fx = FeatureExtractor(ck["backbone"], ck["out_dim"], device)
    if ck["kind"] == "patchcore":
        m: AnomalyModel = PatchCore(fx, ck["bank"].to(fx.device))
    elif ck["kind"] == "deepsvdd":
        m = DeepSVDD(fx, ck["hidden"], ck["out"])
        m.net.load_state_dict(ck["net"])
        m.c = ck["c"].to(fx.device)
    else:
        raise ValueError(f"unknown anomaly model kind: {ck['kind']}")
    m.threshold = ck["threshold"]
    return m
