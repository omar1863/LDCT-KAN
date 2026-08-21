"""Baseline reconstructors selected from the attached systematic review.

Selection rationale (every entry is traceable to the review, none was chosen freely):

===============  ==========================================================================
Model            Why it is in the comparison
===============  ==========================================================================
``fbp``          The analytic reference every reviewed study reports against.
``sart_tv``      Classical iterative/model-based arm (PWLS-TV, SART+TV in the review);
                 the non-learned physics control.
``dncnn``        The residual-CNN denoiser used for ultra-low-dose CT and transfer
                 learning across dose levels in the review.
``redcnn``       The single most frequently reproduced LDCT baseline in the review and
                 the reference point for "competitive PSNR/SSIM/RMSE".
``unet``         Encoder-decoder family; the review's second most common architecture.
``edcnn``        Edge-enhanced dense CNN -- the strongest *detail-preservation-oriented*
                 pure CNN in the reviewed set.
``ctformer``     Hybrid convolution + windowed self-attention (the review's
                 "HybridFormer"/CNN-Transformer class), i.e. the strongest recent
                 non-physics architecture.
``wganvgg``      Adversarial arm (WGAN-VGG / DU-GAN); the review credits GANs with
                 perceptual/texture fidelity that pixel losses miss.
``unrolled_cnn`` PIKAN-Net with a CNN proximal operator -- the *matched-physics* control
                 that isolates the KAN contribution.
``unrolled_mlp`` PIKAN-Net with an MLP proximal operator -- the third arm of the
                 review's recommended KAN/MLP/CNN operator comparison.
===============  ==========================================================================

Every learned baseline is trained with the identical split, preprocessing, resolution,
augmentation, schedule and early-stopping rule as the proposed model
(:mod:`ldctkan.pipeline`), so no baseline is deliberately weakened.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GeometryConfig, ModelConfig, NoiseConfig
from ..physics.radon import CTProjector


# --------------------------------------------------------------------------------------
# Common interface
# --------------------------------------------------------------------------------------
class ImageDomainWrapper(nn.Module):
    """Adapt an image-domain denoiser to the projection-domain model interface.

    The wrapper performs the FBP itself when no warm start is supplied, so image-domain
    baselines receive exactly the same input as the proposed model's stage 0.
    """

    def __init__(
        self,
        denoiser: nn.Module,
        projector: CTProjector,
        noise_cfg: NoiseConfig,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.projector = projector
        self.residual = residual
        a = noise_cfg.mu_water * (noise_cfg.hu_max - noise_cfg.hu_min) / 1000.0
        b = noise_cfg.mu_water * (1.0 + noise_cfg.hu_min / 1000.0)
        self.register_buffer("hu_a", torch.tensor(float(a)), persistent=False)
        self.register_buffer("hu_b", torch.tensor(float(b)), persistent=False)

    def initial_image(self, sino_low: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mu = self.projector.fbp(sino_low)
        return ((mu - self.hu_b) / self.hu_a).clamp(-0.5, 1.5)

    def forward(
        self,
        sino_low: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
        x_init: Optional[torch.Tensor] = None,
        return_stages: bool = True,
    ) -> Dict[str, object]:  # noqa: D102
        x = self.initial_image(sino_low) if x_init is None else x_init
        out = self.denoiser(x)
        y = x + out if self.residual else out
        return {"output": y, "stages": [y], "log_var": None, "sino_refined": sino_low}


# --------------------------------------------------------------------------------------
# RED-CNN  (Chen et al., 2017)
# --------------------------------------------------------------------------------------
class REDCNN(nn.Module):
    """Residual Encoder-Decoder CNN: 5 conv + 5 deconv with symmetric shortcuts."""

    def __init__(self, channels: int = 96, kernel: int = 5) -> None:
        super().__init__()
        k = kernel
        self.c1 = nn.Conv2d(1, channels, k)
        self.c2 = nn.Conv2d(channels, channels, k)
        self.c3 = nn.Conv2d(channels, channels, k)
        self.c4 = nn.Conv2d(channels, channels, k)
        self.c5 = nn.Conv2d(channels, channels, k)
        self.d1 = nn.ConvTranspose2d(channels, channels, k)
        self.d2 = nn.ConvTranspose2d(channels, channels, k)
        self.d3 = nn.ConvTranspose2d(channels, channels, k)
        self.d4 = nn.ConvTranspose2d(channels, channels, k)
        self.d5 = nn.ConvTranspose2d(channels, 1, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        h1 = F.relu(self.c1(x))
        h2 = F.relu(self.c2(h1))
        r2 = h2
        h3 = F.relu(self.c3(h2))
        h4 = F.relu(self.c4(h3))
        r4 = h4
        h5 = F.relu(self.c5(h4))
        y = self.d1(h5) + r4
        y = self.d2(F.relu(y))
        y = self.d3(F.relu(y)) + r2
        y = self.d4(F.relu(y))
        return self.d5(F.relu(y))   # global residual is added by ImageDomainWrapper


# --------------------------------------------------------------------------------------
# DnCNN  (residual denoiser used for ultra-low-dose CT in the review)
# --------------------------------------------------------------------------------------
class DnCNN(nn.Module):
    """17-layer residual denoiser (Conv-BN-ReLU stack) predicting the noise."""

    def __init__(self, depth: int = 17, channels: int = 64) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            ]
        layers += [nn.Conv2d(channels, 1, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return -self.body(x)      # body predicts the noise; wrapper adds x


# --------------------------------------------------------------------------------------
# U-Net
# --------------------------------------------------------------------------------------
def _double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.InstanceNorm2d(cout, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.InstanceNorm2d(cout, affine=True),
        nn.LeakyReLU(0.2, inplace=True),
    )


class UNet(nn.Module):
    """Four-level encoder-decoder with skip connections."""

    def __init__(self, base: int = 48, depth: int = 4) -> None:
        super().__init__()
        self.depth = depth
        chans = [base * (2 ** i) for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        cin = 1
        for i in range(depth):
            self.encoders.append(_double_conv(cin, chans[i]))
            cin = chans[i]
        self.bottleneck = _double_conv(cin, chans[depth])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in reversed(range(depth)):
            self.ups.append(nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2))
            self.decoders.append(_double_conv(chans[i] * 2, chans[i]))
        self.head = nn.Conv2d(chans[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        skips: List[torch.Tensor] = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.bottleneck(h)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = dec(torch.cat([h, skip], dim=1))
        return self.head(h)


# --------------------------------------------------------------------------------------
# EDCNN  (edge-enhanced dense CNN)
# --------------------------------------------------------------------------------------
class TrainableSobel(nn.Module):
    """Sobel bank with a learnable magnitude, as in the edge-enhancement module."""

    def __init__(self) -> None:
        super().__init__()
        base = torch.tensor(
            [
                [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]],
                [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]],
                [[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -2.0]],
                [[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]],
            ]
        ).unsqueeze(1)
        self.register_buffer("kernels", base, persistent=False)
        self.gain = nn.Parameter(torch.ones(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        k = self.kernels * self.gain.view(-1, 1, 1, 1)
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k)


class EDCNN(nn.Module):
    """Edge-enhanced densely connected CNN."""

    def __init__(self, channels: int = 32, depth: int = 8) -> None:
        super().__init__()
        self.sobel = TrainableSobel()
        self.stem = nn.Conv2d(5, channels, 3, padding=1)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(channels + 5, channels, 1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels, channels, 3, padding=1),
                    nn.ReLU(inplace=True),
                )
            )
        self.head = nn.Sequential(
            nn.Conv2d(channels + 5, channels, 1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        edges = torch.cat([x, self.sobel(x)], dim=1)          # (B,5,H,W)
        h = F.relu(self.stem(edges))
        for blk in self.blocks:
            h = h + blk(torch.cat([h, edges], dim=1))
        return self.head(torch.cat([h, edges], dim=1))


# --------------------------------------------------------------------------------------
# CTformer-style hybrid convolution + windowed self-attention
# --------------------------------------------------------------------------------------
class WindowAttention(nn.Module):
    """Non-overlapping windowed multi-head self-attention with relative position bias."""

    def __init__(self, dim: int, heads: int = 4, window: int = 8) -> None:
        super().__init__()
        self.dim, self.heads, self.window = dim, heads, window
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(torch.zeros(heads, window * window, window * window))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: ``(B, C, H, W)`` with ``H, W`` divisible by ``window`` (padded here)."""
        b, c, h, w = x.shape
        win = self.window
        ph, pw = (-h) % win, (-w) % win
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        hp, wp = x.shape[-2:]
        x = x.view(b, c, hp // win, win, wp // win, win)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, win * win, c)

        qkv = self.qkv(x).reshape(x.shape[0], win * win, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale + self.rel_bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(x.shape[0], win * win, c)
        out = self.proj(out)

        out = out.view(b, hp // win, wp // win, win, win, c)
        out = out.permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
        return out[..., :h, :w]


class HybridBlock(nn.Module):
    """Residual convolution + windowed attention + MLP (the CNN-Transformer hybrid)."""

    def __init__(self, dim: int, heads: int = 4, window: int = 8, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
        )
        self.n1 = nn.GroupNorm(1, dim)
        self.attn = WindowAttention(dim, heads, window)
        self.n2 = nn.GroupNorm(1, dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim * mlp_ratio, 1), nn.GELU(), nn.Conv2d(dim * mlp_ratio, dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = x + self.local(x)
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class CTFormer(nn.Module):
    """Convolution + Swin-style transformer denoiser (the review's hybrid class)."""

    def __init__(self, dim: int = 48, depth: int = 6, heads: int = 4, window: int = 8) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, dim, 3, padding=1)
        self.body = nn.Sequential(*[HybridBlock(dim, heads, window) for _ in range(depth)])
        self.head = nn.Conv2d(dim, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.head(self.body(self.stem(x)))


# --------------------------------------------------------------------------------------
# WGAN-VGG generator + critic
# --------------------------------------------------------------------------------------
class WGANGenerator(nn.Module):
    """Eight-layer fully convolutional generator (the WGAN-VGG topology)."""

    def __init__(self, channels: int = 32, depth: int = 8) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(channels, 1, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.body(x)


class PatchCritic(nn.Module):
    """Convolutional critic; ``dual=True`` reproduces the DU-GAN image+gradient pair."""

    def __init__(self, channels: int = 64, depth: int = 4, dual: bool = True) -> None:
        super().__init__()
        self.dual = dual

        def branch() -> nn.Sequential:
            layers: List[nn.Module] = []
            cin = 1
            c = channels
            for i in range(depth):
                layers += [
                    nn.Conv2d(cin, c, 4, stride=2, padding=1),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
                cin, c = c, min(c * 2, 256)
            layers += [nn.Conv2d(cin, 1, 3, padding=1)]
            return nn.Sequential(*layers)

        self.image_branch = branch()
        self.grad_branch = branch() if dual else None

    @staticmethod
    def _grad(x: torch.Tensor) -> torch.Tensor:
        gx = x[..., :, 1:] - x[..., :, :-1]
        gy = x[..., 1:, :] - x[..., :-1, :]
        return (
            F.pad(gx.abs(), (0, 1, 0, 0)) + F.pad(gy.abs(), (0, 0, 0, 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        score = self.image_branch(x).flatten(1).mean(dim=1)
        if self.grad_branch is not None:
            score = score + self.grad_branch(self._grad(x)).flatten(1).mean(dim=1)
        return score


# --------------------------------------------------------------------------------------
# Classical iterative reconstruction: SART + total variation
# --------------------------------------------------------------------------------------
class SARTTV(nn.Module):
    """Simultaneous algebraic reconstruction with TV regularisation (non-learned).

    Implements ``n_iter`` SART sweeps, each followed by ``tv_steps`` gradient-descent
    steps on the isotropic TV semi-norm.  It is the classical model-based arm of the
    comparison and requires no training, so it is evaluated directly on the test set.

    Complexity: :math:`O(N_{iter}(ASN_t + \\tau n^2))` -- one projection/back-projection
    pair per sweep, which is why it is the slowest method in the latency table.
    """

    def __init__(
        self,
        projector: CTProjector,
        noise_cfg: NoiseConfig,
        n_iter: int = 30,
        relax: float = 0.5,
        tv_weight: float = 0.002,
        tv_steps: int = 3,
    ) -> None:
        super().__init__()
        self.projector = projector
        self.n_iter = int(n_iter)
        self.relax = float(relax)
        self.tv_weight = float(tv_weight)
        self.tv_steps = int(tv_steps)
        a = noise_cfg.mu_water * (noise_cfg.hu_max - noise_cfg.hu_min) / 1000.0
        b = noise_cfg.mu_water * (1.0 + noise_cfg.hu_min / 1000.0)
        self.register_buffer("hu_a", torch.tensor(float(a)), persistent=False)
        self.register_buffer("hu_b", torch.tensor(float(b)), persistent=False)

    @staticmethod
    def _tv_grad(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        dx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
        dy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        mag = (dx * dx + dy * dy + eps).sqrt()
        nx, ny = dx / mag, dy / mag
        div = (nx - F.pad(nx[..., :, :-1], (1, 0, 0, 0))) + (
            ny - F.pad(ny[..., :-1, :], (0, 0, 1, 0))
        )
        return -div

    @torch.no_grad()
    def forward(
        self,
        sino_low: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
        x_init: Optional[torch.Tensor] = None,
        return_stages: bool = False,
    ) -> Dict[str, object]:  # noqa: D102
        h = w = self.projector.image_size
        ones_img = torch.ones_like(sino_low[:, :, :1, :1]).new_ones((1, 1, h, w))
        row_sum = self.projector.project(ones_img).clamp_min(1e-6)     # A 1
        col_sum = self.projector.backproject(
            torch.ones_like(sino_low[:1]), h, w
        ).clamp_min(1e-6)                                              # A^T 1

        mu = self.projector.fbp(sino_low) if x_init is None else self.hu_a * x_init + self.hu_b
        for _ in range(self.n_iter):
            residual = (sino_low - self.projector.project(mu)) / row_sum
            mu = mu + self.relax * self.projector.backproject(residual, h, w) / col_sum
            for _ in range(self.tv_steps):
                mu = mu - self.tv_weight * self._tv_grad(mu)
            mu = mu.clamp_min(0.0)
        x = (mu - self.hu_b) / self.hu_a
        return {"output": x, "stages": [x], "log_var": None, "sino_refined": sino_low}


class FBPBaseline(nn.Module):
    """Analytic filtered back-projection -- the untrained reference."""

    def __init__(self, projector: CTProjector, noise_cfg: NoiseConfig) -> None:
        super().__init__()
        self.projector = projector
        a = noise_cfg.mu_water * (noise_cfg.hu_max - noise_cfg.hu_min) / 1000.0
        b = noise_cfg.mu_water * (1.0 + noise_cfg.hu_min / 1000.0)
        self.register_buffer("hu_a", torch.tensor(float(a)), persistent=False)
        self.register_buffer("hu_b", torch.tensor(float(b)), persistent=False)

    @torch.no_grad()
    def forward(
        self,
        sino_low: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
        x_init: Optional[torch.Tensor] = None,
        return_stages: bool = False,
    ) -> Dict[str, object]:  # noqa: D102
        x = (self.projector.fbp(sino_low) - self.hu_b) / self.hu_a
        return {"output": x, "stages": [x], "log_var": None, "sino_refined": sino_low}
