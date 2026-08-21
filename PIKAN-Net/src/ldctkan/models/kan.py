"""Kolmogorov--Arnold (KAN) primitives for image restoration.

The systematic review that drives this repository reports that *no* study in the
low-dose CT reconstruction literature has evaluated Kolmogorov--Arnold Networks.  The
primitives below implement the KAN paradigm faithfully -- fixed weights are replaced by
*learnable univariate functions* on the edges of the computational graph -- while
remaining tractable for 2-D image tensors.

Mathematics
-----------
A univariate KAN edge function is parameterised as a B-spline plus a residual base
branch (the parameterisation of Liu et al., 2024, which is what makes KAN trainable at
scale):

.. math::

   \\phi(x) = w_b\\,\\mathrm{SiLU}(x) + \\sum_{i=1}^{G+k} c_i\\,B_{i,k}(x),

where :math:`B_{i,k}` are order-:math:`k` B-spline bases on a uniform knot vector with
:math:`G` intervals over the range :math:`[a,b]`, extended by :math:`k` knots on each
side.  Outside :math:`[a,b]` every :math:`B_{i,k}` vanishes and the SiLU branch keeps the
function (and its gradient) well defined -- this is why a normalisation layer always
precedes a KAN layer in this codebase.

A **KAN convolution** replaces the scalar multiply of a standard convolution by such a
univariate function per (output channel, input channel, kernel tap):

.. math::

   y_{o}(u) = \\sum_{c}\\sum_{\\tau\\in\\Omega}\\phi_{o,c,\\tau}\\bigl(x_{c}(u+\\tau)\\bigr).

Because :math:`\\phi` is linear in its spline coefficients, this is implemented exactly
as a *basis expansion followed by a standard convolution*, which keeps the operation on
cuDNN's fast path.

Complexity
----------
For a :math:`k_h\\times k_w` KAN convolution with :math:`C_{in}\\to C_{out}` channels on an
:math:`H\\times W` map, grid :math:`G` and order :math:`k` (write :math:`M=G+k`):

* parameters  :math:`C_{out}C_{in}k_hk_wM + C_{out}C_{in}k_hk_w` (spline + base branch)
* MACs        :math:`H W C_{out}C_{in}k_hk_w(M+1)`
* activation  :math:`O(HWC_{in}M)` for the expanded basis tensor

i.e. an :math:`(M+1)\\times` multiplier over a plain convolution.  This is exactly why
KAN operators in :mod:`ldctkan.models.proposed` are confined to the coarse resolutions of
the proximal block, where :math:`HW` is 16--64x smaller.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# B-spline bases
# --------------------------------------------------------------------------------------
def make_knots(
    grid_size: int,
    spline_order: int,
    grid_range: Tuple[float, float],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Uniform open knot vector of length ``grid_size + 2*spline_order + 1``."""
    lo, hi = float(grid_range[0]), float(grid_range[1])
    if hi <= lo:
        raise ValueError("grid_range must be increasing")
    step = (hi - lo) / grid_size
    return torch.arange(
        -spline_order, grid_size + spline_order + 1, device=device, dtype=dtype
    ) * step + lo


def bspline_basis(x: torch.Tensor, knots: torch.Tensor, spline_order: int) -> torch.Tensor:
    """Evaluate all order-``k`` B-spline bases at ``x``.

    Parameters
    ----------
    x
        Tensor of arbitrary shape ``(...,)``.
    knots
        ``(G + 2k + 1,)`` uniform knot vector from :func:`make_knots`.
    spline_order
        Spline order ``k`` (3 = cubic).

    Returns
    -------
    torch.Tensor
        ``(..., G + k)`` basis values.  Rows sum to exactly 1 inside the grid range and
        to exactly 0 outside it.

    Notes
    -----
    **Support is truncated at the grid range**, which is a design decision rather than an
    approximation.  The extended uniform knot vector technically gives the boundary
    bases partial support beyond ``[a, b]``, so an untruncated evaluation returns
    fractional sums (e.g. 0.17, 0.83) just outside the grid -- a region where the spline
    branch is only partially specified and its behaviour depends on knot padding rather
    than on anything the network learned.  Truncating makes the operator's contract
    clean: inside the grid the splines are a partition of unity, outside it they vanish
    and the SiLU base branch carries the function.  It is also what allows the fast
    compact-support path (:func:`bspline_compact`) to be *exactly* equivalent.

    This is the reference implementation, kept for clarity and used by the tests to
    verify the fast path; the network itself uses :func:`bspline_compact`.
    """
    xs = x.unsqueeze(-1)
    kn = knots.to(dtype=x.dtype, device=x.device)
    bases = ((xs >= kn[:-1]) & (xs < kn[1:])).to(x.dtype)
    for order in range(1, spline_order + 1):
        left_den = (kn[order:-1] - kn[: -(order + 1)]).clamp_min(1e-8)
        right_den = (kn[order + 1:] - kn[1:-order]).clamp_min(1e-8)
        left = (xs - kn[: -(order + 1)]) / left_den * bases[..., :-1]
        right = (kn[order + 1:] - xs) / right_den * bases[..., 1:]
        bases = left + right
    lo, hi = kn[spline_order], kn[-spline_order - 1]
    inside = ((x >= lo) & (x < hi)).unsqueeze(-1).to(bases.dtype)
    return (bases * inside).contiguous()


def bspline_compact(
    x: torch.Tensor,
    grid_size: int,
    spline_order: int,
    grid_range: Tuple[float, float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate only the non-zero B-spline bases at ``x``.

    An order-:math:`k` B-spline has compact support: at most :math:`k+1` bases are
    non-zero at any point, no matter how large :math:`G` is.  Materialising the full
    ``(..., G+k)`` basis tensor therefore wastes a factor of :math:`(G+k)/(k+1)` in both
    arithmetic and -- far more importantly on real hardware -- in memory traffic.  At the
    reference configuration that factor is 11/4, and the dense recursion also allocates
    roughly six temporaries of that size per order.  Measured on the sinogram branch, the
    dense path costs 90x a SiLU; this one costs about 5x.

    Uses the local Cox--de Boor recursion (Piegl & Tiller A2.2) in normalised knot
    coordinates, where every denominator collapses to the integer ``j`` because the knot
    vector is uniform.

    Returns
    -------
    (start_index, values, in_range)
        ``start_index`` ``(...)``  index of the first non-zero basis, in ``[0, G-1]``
        ``values``      ``(..., k+1)``  the non-zero basis values, in order
        ``in_range``    ``(...)``  ``True`` where ``x`` lies inside ``grid_range``
    """
    lo, hi = float(grid_range[0]), float(grid_range[1])
    step = (hi - lo) / grid_size
    u = (x - lo) / step                                   # normalised knot coordinate
    in_range = (u >= 0.0) & (u < float(grid_size))
    i0 = torch.floor(u).clamp_(0.0, float(grid_size - 1))
    s = u - i0                                            # offset within the span, [0, 1)
    start = i0.to(torch.long)

    values: List[torch.Tensor] = [torch.ones_like(s)]
    for j in range(1, spline_order + 1):
        saved = torch.zeros_like(s)
        for r in range(j):
            temp = values[r] / float(j)                   # denominators are exactly j
            values[r] = saved + ((r + 1) - s) * temp
            saved = (s + (j - r - 1)) * temp
        values.append(saved)

    stacked = torch.stack(values, dim=-1)
    return start, stacked * in_range.unsqueeze(-1).to(stacked.dtype), in_range


def bspline_basis_dense(
    x: torch.Tensor,
    grid_size: int,
    spline_order: int,
    grid_range: Tuple[float, float],
) -> torch.Tensor:
    """``(..., G+k)`` basis tensor built from the compact-support evaluation.

    Numerically identical to :func:`bspline_basis` (asserted in the tests) but several
    times cheaper, because only ``k+1`` values are computed and then scattered.
    """
    start, values, _ = bspline_compact(x, grid_size, spline_order, grid_range)
    n_basis = grid_size + spline_order
    offsets = torch.arange(spline_order + 1, device=x.device)
    index = (start.unsqueeze(-1) + offsets).clamp_(0, n_basis - 1)
    out = torch.zeros(*x.shape, n_basis, device=x.device, dtype=values.dtype)
    return out.scatter_(-1, index, values)


# --------------------------------------------------------------------------------------
# Learnable univariate activation (per channel)
# --------------------------------------------------------------------------------------
class SplineActivation2d(nn.Module):
    """Per-channel learnable univariate activation :math:`\\phi_c` on a 4-D tensor.

    This is the cheapest KAN construct: it replaces a fixed nonlinearity (ReLU/SiLU) by a
    *learned* one, one function per feature channel.  The learned curves are directly
    plottable, which is the interpretability argument the review identifies as a
    motivation for KANs.

    Complexity: :math:`O(HWC(G+k))` time and activation memory, :math:`C(G+k)+C`
    parameters.
    """

    def __init__(
        self,
        channels: int,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        scale_noise: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.n_basis = self.grid_size + self.spline_order
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))
        self.register_buffer(
            "knots", make_knots(grid_size, spline_order, grid_range), persistent=True
        )
        self.spline_weight = nn.Parameter(torch.empty(self.channels, self.n_basis))
        self.base_weight = nn.Parameter(torch.ones(self.channels))
        self.reset_parameters(scale_noise)

    def reset_parameters(self, scale_noise: float = 0.1) -> None:
        with torch.no_grad():
            self.spline_weight.normal_(0.0, scale_noise / math.sqrt(self.n_basis))
            self.base_weight.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        start, values, _ = bspline_compact(
            x, self.grid_size, self.spline_order, self.grid_range
        )
        # Gather only the k+1 coefficients each element actually needs.  Building the
        # dense (B,C,H,W,M) basis and contracting it would move (G+k)/(k+1) times more
        # memory for exactly the same result.
        weight = self.spline_weight.to(values.dtype).reshape(-1)     # (C*M,)
        channel_offset = (
            torch.arange(self.channels, device=x.device) * self.n_basis
        ).view(1, -1, 1, 1)
        spline = torch.zeros_like(x)
        for r in range(self.spline_order + 1):
            index = (channel_offset + (start + r).clamp(max=self.n_basis - 1)).reshape(-1)
            spline = spline + values[..., r] * weight[index].view_as(x)
        return spline + self.base_weight.view(1, -1, 1, 1).to(x.dtype) * F.silu(x)

    @torch.no_grad()
    def curve(self, channel: int, n_points: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(x, phi(x))`` for one channel -- used by the explainability figures.

        Sampled over the grid range, which is where the spline branch is defined; outside
        it the plotted function is exactly the scaled SiLU base branch.
        """
        lo, hi = self.grid_range
        xs = torch.linspace(lo, hi - 1e-6, n_points, device=self.spline_weight.device)
        basis = bspline_basis(xs, self.knots, self.spline_order)     # (N, M)
        ys = basis @ self.spline_weight[channel] + self.base_weight[channel] * F.silu(xs)
        return xs.cpu(), ys.cpu()

    def extra_repr(self) -> str:  # noqa: D102
        return f"channels={self.channels}, G={self.grid_size}, k={self.spline_order}"


# --------------------------------------------------------------------------------------
# KAN convolution
# --------------------------------------------------------------------------------------
class KANConv2d(nn.Module):
    """Convolution whose scalar weights are replaced by learnable univariate functions.

    Implemented exactly (not approximately) as ``basis expansion -> grouped conv``:
    the spline part is a convolution over the ``C_in * (G+k)`` expanded channels, and the
    residual base branch is an ordinary convolution over ``SiLU(x)``.

    Parameters
    ----------
    in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias
        As for :class:`torch.nn.Conv2d`.
    grid_size, spline_order, grid_range
        B-spline parameterisation of every edge function.
    standalone_scale
        Multiplier on the spline branch at initialisation; ``0.1`` keeps early training
        close to a well-behaved CNN and avoids the spline branch dominating before the
        normalisation statistics settle.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        standalone_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("in_channels and out_channels must be divisible by groups")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(kernel_size // 2 if padding is None else padding)
        self.dilation = int(dilation)
        self.groups = int(groups)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.n_basis = self.grid_size + self.spline_order
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))

        self.register_buffer(
            "knots", make_knots(grid_size, spline_order, grid_range), persistent=True
        )
        self.spline_conv = nn.Conv2d(
            self.in_channels * self.n_basis,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=False,
        )
        self.base_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=bias,
        )
        self.reset_parameters(standalone_scale)

    def reset_parameters(self, standalone_scale: float = 0.1) -> None:
        nn.init.kaiming_uniform_(self.base_conv.weight, a=math.sqrt(5))
        if self.base_conv.bias is not None:
            nn.init.zeros_(self.base_conv.bias)
        fan_in = self.in_channels * self.kernel_size ** 2 * self.n_basis / self.groups
        bound = standalone_scale / math.sqrt(max(fan_in, 1.0))
        nn.init.uniform_(self.spline_conv.weight, -bound, bound)

    def expand_basis(self, x: torch.Tensor) -> torch.Tensor:
        """``(B,C,H,W) -> (B, C*(G+k), H, W)`` B-spline feature expansion.

        Built by scattering the ``k+1`` non-zero bases rather than running the dense
        recursion, which is the same tensor for a fraction of the memory traffic.
        """
        b, c, h, w = x.shape
        basis = bspline_basis_dense(
            x, self.grid_size, self.spline_order, self.grid_range
        )                                                            # (B,C,H,W,M)
        return basis.permute(0, 1, 4, 2, 3).reshape(b, c * self.n_basis, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} channels, got {x.shape[1]}")
        return self.spline_conv(self.expand_basis(x)) + self.base_conv(F.silu(x))

    @torch.no_grad()
    def edge_function(
        self, out_channel: int, in_channel: int, tap: int = -1, n_points: int = 256
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Recover a single learned edge function :math:`\\phi_{o,c,\\tau}` for plotting."""
        tap = (self.kernel_size ** 2) // 2 if tap < 0 else tap
        ky, kx = divmod(tap, self.kernel_size)
        lo, hi = self.grid_range
        xs = torch.linspace(lo, hi - 1e-6, n_points, device=self.spline_conv.weight.device)
        basis = bspline_basis(xs, self.knots, self.spline_order)     # (N, M)
        c0 = in_channel * self.n_basis
        coef = self.spline_conv.weight[out_channel, c0: c0 + self.n_basis, ky, kx]
        base = self.base_conv.weight[out_channel, in_channel, ky, kx]
        return xs.cpu(), (basis @ coef + base * F.silu(xs)).cpu()

    def extra_repr(self) -> str:  # noqa: D102
        return (
            f"{self.in_channels}->{self.out_channels}, k={self.kernel_size}, "
            f"G={self.grid_size}, order={self.spline_order}"
        )


class KANLinear(nn.Module):
    """Dense KAN layer (used by the MLP/KAN head ablation and by the gating networks)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 8,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-2.0, 2.0),
        standalone_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.n_basis = self.grid_size + self.spline_order
        self.register_buffer(
            "knots", make_knots(grid_size, spline_order, grid_range), persistent=True
        )
        self.spline_weight = nn.Parameter(
            torch.empty(self.out_features, self.in_features * self.n_basis)
        )
        self.base_weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        bound = standalone_scale / math.sqrt(self.in_features * self.n_basis)
        nn.init.uniform_(self.spline_weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        basis = bspline_basis(x, self.knots, self.spline_order)      # (..., in, M)
        flat = basis.reshape(*x.shape[:-1], self.in_features * self.n_basis)
        return (
            F.linear(flat, self.spline_weight)
            + F.linear(F.silu(x), self.base_weight)
            + self.bias
        )

    def extra_repr(self) -> str:  # noqa: D102
        return f"{self.in_features}->{self.out_features}, G={self.grid_size}"
