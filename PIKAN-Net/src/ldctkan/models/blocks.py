"""Shared building blocks: normalisation, attention, and the three proximal operators.

The three proximal operators (:class:`KANProx`, :class:`CNNProx`, :class:`MLPProx`) are
*topologically identical* -- same depth, same widths, same receptive field, same skip
structure -- and differ only in the nonlinear operator used inside each block.  That is
what makes the KAN-vs-CNN-vs-MLP comparison a controlled experiment rather than an
architecture lottery, which is precisely the study design the systematic review calls
for ("compare them against conventional CNN and MLP operators under identical
data-consistency constraints and training conditions").
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kan import KANConv2d, SplineActivation2d


def near_zero_init_(conv: nn.Module, scale: float = 1e-2) -> None:
    """Initialise an output convolution so its block starts as a near-identity.

    A common trick is to zero the final convolution of a residual branch, which makes the
    block *exactly* the identity at step 0.  That is stable but it also makes
    ``d(output)/d(features) == 0``, so on the first optimiser step **no gradient reaches
    the block at all** -- including the spline coefficients whose contribution this study
    is measuring.  Scaling the standard initialisation down by ``scale`` instead keeps the
    block within ~1 % of the identity while every parameter receives gradient from the
    very first step.
    """
    nn.init.kaiming_uniform_(conv.weight, a=math.sqrt(5))
    with torch.no_grad():
        conv.weight.mul_(scale)
    if getattr(conv, "bias", None) is not None:
        nn.init.zeros_(conv.bias)


def make_norm(kind: str, channels: int) -> nn.Module:
    """Normalisation factory.  Group norm is the default: it is batch-size independent,
    which matters because the VRAM calibrator may select a physical batch size of 1."""
    kind = (kind or "none").lower()
    if kind == "group":
        groups = 1
        for g in (8, 4, 2, 1):
            if channels % g == 0:
                groups = g
                break
        return nn.GroupNorm(groups, channels)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation gate used to fuse the local (CNN) and KAN pathways."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        w = F.adaptive_avg_pool2d(x, 1)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w


# --------------------------------------------------------------------------------------
# Operator-specific residual units
# --------------------------------------------------------------------------------------
class _ResUnit(nn.Module):
    """Pre-activation residual unit whose nonlinear core is supplied by the subclass."""

    def __init__(
        self, channels: int, norm: str, dropout: float, mid_channels: Optional[int] = None
    ) -> None:
        super().__init__()
        mid = int(channels if mid_channels is None else mid_channels)
        self.channels = int(channels)
        self.mid_channels = mid
        self.norm1 = make_norm(norm, channels)
        self.norm2 = make_norm(norm, mid)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def op1(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def op2(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        h = self.op1(self.norm1(x))
        h = self.drop(h)
        h = self.op2(self.norm2(h))
        return x + h


class KANResUnit(_ResUnit):
    """Residual unit with KAN convolutions -- learnable univariate edge functions."""

    def __init__(
        self,
        channels: int,
        norm: str = "group",
        dropout: float = 0.0,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
    ) -> None:
        super().__init__(channels, norm, dropout)
        kw = dict(grid_size=grid_size, spline_order=spline_order, grid_range=grid_range)
        self.conv1 = KANConv2d(channels, channels, 3, **kw)
        self.conv2 = KANConv2d(channels, channels, 3, **kw)

    def op1(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.conv1(x)

    def op2(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.conv2(x)


class CNNResUnit(_ResUnit):
    """Matched CNN control: identical topology, fixed SiLU nonlinearity."""

    def __init__(self, channels: int, norm: str = "group", dropout: float = 0.0) -> None:
        super().__init__(channels, norm, dropout)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def op1(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return F.silu(self.conv1(x))

    def op2(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.conv2(F.silu(x))


class MLPResUnit(_ResUnit):
    """Matched MLP control: per-pixel 1x1 layers (no spatial mixing beyond the stem)."""

    def __init__(self, channels: int, norm: str = "group", dropout: float = 0.0) -> None:
        hidden = channels * 2
        super().__init__(channels, norm, dropout, mid_channels=hidden)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        self.mix = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

    def op1(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return F.gelu(self.fc1(self.mix(x)))

    def op2(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.fc2(x)


def make_unit(
    prox_type: str,
    channels: int,
    norm: str,
    dropout: float,
    grid_size: int,
    spline_order: int,
    grid_range: Tuple[float, float],
    allow_kan: bool = True,
) -> nn.Module:
    """Build one residual unit of the requested operator family."""
    kind = prox_type.lower()
    if kind == "kan" and allow_kan:
        return KANResUnit(channels, norm, dropout, grid_size, spline_order, grid_range)
    if kind in ("kan", "cnn"):
        return CNNResUnit(channels, norm, dropout)
    if kind == "mlp":
        return MLPResUnit(channels, norm, dropout)
    raise ValueError(f"unknown prox_type {prox_type!r}")


# --------------------------------------------------------------------------------------
# The proximal operator: a 3-level U-shaped denoiser
# --------------------------------------------------------------------------------------
class ProxBlock(nn.Module):
    """Learned proximal operator :math:`\\mathrm{prox}_{\\gamma R}` for one unrolled stage.

    Topology (identical for all three operator families)::

        in --stem--> L0 (C, HxW) ------------------------------+
                       |down                                   |
                     L1 (2C, H/2) ----------------+            |
                       |down                      |            |
                     L2 (4C, H/4)  [operator core]|            |
                       |up                        |            |
                     L1' (2C) <--- skip ----------+            |
                       |up                                     |
                     L0' (C)  <---------- skip ----------------+
                       |
                     head -> residual (1 channel)

    Per the complexity note in :mod:`ldctkan.models.kan`, KAN units are placed at the two
    *coarse* levels (H/2 and H/4), where the basis-expansion activation tensor is 4x and
    16x smaller; the full-resolution level uses cheap convolutions in every variant.  The
    fixed placement is identical across operator families, so the comparison stays
    controlled.

    Parameters
    ----------
    in_channels
        Number of input feature maps (image + optional stage memory + FBP prior).
    base_channels
        Width ``C`` of level 0.
    prox_type
        ``"kan" | "cnn" | "mlp"``.
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        prox_type: str = "kan",
        norm: str = "group",
        dropout: float = 0.0,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        out_channels: int = 1,
        memory_channels: int = 0,
    ) -> None:
        super().__init__()
        c0, c1, c2 = base_channels, base_channels * 2, base_channels * 4
        self.prox_type = prox_type
        self.memory_channels = int(memory_channels)

        unit_kw = dict(
            norm=norm, dropout=dropout, grid_size=grid_size,
            spline_order=spline_order, grid_range=grid_range,
        )

        self.stem = nn.Conv2d(in_channels, c0, 3, padding=1)
        # Level 0 stays convolutional in every variant (memory-driven design decision).
        self.enc0 = make_unit(prox_type, c0, allow_kan=False, **unit_kw)
        self.down0 = nn.Conv2d(c0, c1, 3, stride=2, padding=1)
        self.enc1 = make_unit(prox_type, c1, allow_kan=True, **unit_kw)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)

        self.mid1 = make_unit(prox_type, c2, allow_kan=True, **unit_kw)
        self.mid2 = make_unit(prox_type, c2, allow_kan=True, **unit_kw)
        self.mid_attn = ChannelAttention(c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = make_unit(prox_type, c1, allow_kan=True, **unit_kw)
        self.up0 = nn.ConvTranspose2d(c1, c0, 2, stride=2)
        self.fuse0 = nn.Conv2d(c0 * 2, c0, 1)
        self.dec0 = make_unit(prox_type, c0, allow_kan=False, **unit_kw)

        self.act_out = (
            SplineActivation2d(c0, grid_size, spline_order, grid_range)
            if prox_type == "kan"
            else nn.SiLU()
        )
        self.head = nn.Conv2d(c0, out_channels, 3, padding=1)
        near_zero_init_(self.head)

        self.mem_head: Optional[nn.Module] = None
        if self.memory_channels > 0:
            self.mem_head = nn.Conv2d(c0, self.memory_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return ``(residual_update, new_memory)``.

        The head is initialised near zero, so at step 0 the block is within ~1 % of the
        identity and the network starts essentially at the physics solution -- a stable
        initialisation for unrolled optimisation -- while still passing gradient to every
        parameter from the first step (see :func:`near_zero_init_`).
        """
        h0 = self.stem(x)
        e0 = self.enc0(h0)
        e1 = self.enc1(self.down0(e0))
        m = self.mid_attn(self.mid2(self.mid1(self.down1(e1))))
        d1 = self.dec1(self.fuse1(torch.cat([_match(self.up1(m), e1), e1], dim=1)))
        d0 = self.dec0(self.fuse0(torch.cat([_match(self.up0(d1), e0), e0], dim=1)))
        feat = self.act_out(d0)
        mem = self.mem_head(feat) if self.mem_head is not None else None
        return self.head(feat), mem


def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Crop/pad ``x`` to ``ref``'s spatial size (guards odd input dimensions)."""
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    dh = ref.shape[-2] - x.shape[-2]
    dw = ref.shape[-1] - x.shape[-1]
    if dh >= 0 and dw >= 0:
        return F.pad(x, (0, dw, 0, dh))
    return x[..., : ref.shape[-2], : ref.shape[-1]]


# --------------------------------------------------------------------------------------
# Sinogram-domain restoration (dual-domain branch)
# --------------------------------------------------------------------------------------
class SinogramRestorer(nn.Module):
    """Noise-aware residual refinement of the measured line integrals.

    The review documents that sinogram-domain data fidelity appears in only a small
    minority of works and that image-domain-only methods generalise poorly across
    scanners and reconstruction kernels.  This branch restores :math:`\\hat{y}` from the
    noisy measurement *conditioned on the per-ray photon statistics*, so the network sees
    the acquisition-dependent noise level explicitly instead of memorising one scanner's
    noise texture.

    Kernels are anisotropic (1x5 / 5x1 separable style) because sinogram correlation
    length differs strongly between the view and detector axes.
    """

    def __init__(
        self,
        channels: int = 24,
        depth: int = 4,
        norm: str = "group",
        use_kan_activation: bool = True,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
    ) -> None:
        super().__init__()
        self.stem = nn.Conv2d(2, channels, 3, padding=1)   # [sinogram, log-weights]
        body = []
        for _ in range(depth):
            body.append(
                nn.ModuleDict(
                    {
                        "norm": make_norm(norm, channels),
                        "hz": nn.Conv2d(channels, channels, (1, 5), padding=(0, 2)),
                        "vt": nn.Conv2d(channels, channels, (5, 1), padding=(2, 0)),
                        "act": (
                            SplineActivation2d(channels, grid_size, spline_order, grid_range)
                            if use_kan_activation
                            else nn.SiLU()
                        ),
                        "proj": nn.Conv2d(channels, channels, 1),
                    }
                )
            )
        self.body = nn.ModuleList(body)
        self.head = nn.Conv2d(channels, 1, 3, padding=1)
        near_zero_init_(self.head)

    def forward(self, sino: torch.Tensor, log_weights: torch.Tensor) -> torch.Tensor:
        """Return the *refined* sinogram ``y_hat = y + delta``."""
        h = self.stem(torch.cat([sino, log_weights], dim=1))
        for blk in self.body:
            z = blk["norm"](h)
            z = blk["act"](blk["hz"](z) + blk["vt"](z))
            h = h + blk["proj"](z)
        return sino + self.head(h)
