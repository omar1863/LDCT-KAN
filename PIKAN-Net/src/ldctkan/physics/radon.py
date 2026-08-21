"""Differentiable 2-D CT projector, exact adjoint and filtered back-projection.

Design notes
------------
* ``project`` implements a ray-driven line integral through a bilinear image model.
* ``backproject`` implements the **exact adjoint** of that operator (it is the
  transposed bilinear scatter, obtained from the analytic backward of
  ``grid_sample``).  Matched adjoints are what make the unrolled data-consistency
  gradient step :math:`A^{\\top}W(Ax-y)` a true descent direction; mismatched
  projector/back-projector pairs are a classical source of drift in unrolled networks.
* ``fbp`` implements the standard pixel-driven weighted filtered back-projection
  (parallel beam, and equidistant flat-detector fan beam following Kak & Slaney).
  FBP is *analysis*, the adjoint is *algebra*: they are deliberately separate.
* All physics runs in ``float32`` regardless of the surrounding autocast context,
  because ``grid_sample`` and the FFT-based ramp filter are numerically brittle in
  ``bfloat16``.

Complexity (per image, ``A`` views, ``S`` detector bins, ``N_t`` samples/ray,
``H=W=n`` reconstruction grid)

===================  ==========================  ===================================
Operator             Time                        Memory (peak, chunked)
===================  ==========================  ===================================
``project``          :math:`O(A\\,S\\,N_t)`        :math:`O(A_c S N_t)`
``backproject``      :math:`O(A\\,S\\,N_t)`        :math:`O(A_c S N_t)`
``fbp``              :math:`O(A S\\log S + A n^2)` :math:`O(A_c n^2)`
===================  ==========================  ===================================

with :math:`A_c` the angle chunk size (``GeometryConfig.angle_chunk``).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import GeometryConfig
from .geometry import RayGeometry, build_ray_geometry

_GRID_KW = dict(mode="bilinear", padding_mode="zeros", align_corners=True)


# --------------------------------------------------------------------------------------
# Bilinear sampling and its exact transpose
# --------------------------------------------------------------------------------------
def _sample(image: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear read: ``image`` ``(B,C,H,W)``, ``grid`` ``(B,P,Q,2)`` -> ``(B,C,P,Q)``."""
    return F.grid_sample(image, grid, **_GRID_KW)


def _sample_transpose(
    values: torch.Tensor, grid: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Exact transpose of :func:`_sample` (bilinear scatter-add).

    Implemented as the vector-Jacobian product of ``grid_sample`` with respect to the
    image, which *is* the transposed sampling matrix (the operator is linear in the
    image, so the VJP equals :math:`M^{\\top}v` exactly).
    """
    b, c = values.shape[0], values.shape[1]
    with torch.enable_grad():
        probe = torch.zeros(
            (b, c, height, width), device=values.device, dtype=values.dtype, requires_grad=True
        )
        out = F.grid_sample(probe, grid, **_GRID_KW)
        (grad,) = torch.autograd.grad(
            outputs=out, inputs=probe, grad_outputs=values, create_graph=False, retain_graph=False
        )
    return grad.detach()


# --------------------------------------------------------------------------------------
# Ramp filter
# --------------------------------------------------------------------------------------
def ramp_filter_kernel(
    n_fft: int,
    spacing: float,
    name: str = "hann",
    cutoff: float = 1.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    r"""Frequency response of an apodised ramp filter on ``rfft`` frequencies.

    The ramp is built from the **exact discrete Ram-Lak kernel** in the spatial domain,

    .. math::

       h[0]=\tfrac14,\qquad h[2m]=0,\qquad h[2m+1]=-\frac{1}{\pi^2(2m+1)^2},

    and then transformed, rather than by sampling :math:`|\nu|` directly in frequency.
    Frequency sampling of :math:`|\nu|` aliases the kernel's slowly decaying tail and
    leaves a DC offset of one to two percent in the reconstruction -- a bias that barely
    moves PSNR on normalised data but shifts absolute HU values, which is unacceptable
    for a quantitative CT pipeline.

    The result is scaled by :math:`1/(2\Delta u)` so the multiplier equals :math:`|\nu|`
    in cycles per unit length, matching the ``1/n`` convention of
    :func:`torch.fft.irfft`.
    """
    du = float(spacing)
    idx = torch.arange(n_fft, device=device, dtype=torch.float32)
    kernel = torch.zeros(n_fft, device=device, dtype=torch.float32)
    kernel[0] = 0.25
    # signed distance to the periodic origin, so the kernel wraps correctly
    dist = torch.where(idx <= n_fft // 2, idx, n_fft - idx)
    odd = (dist % 2 == 1)
    kernel[odd] = -1.0 / (math.pi * dist[odd]) ** 2
    ramp = 2.0 * torch.fft.rfft(kernel).real / (2.0 * du)
    # NOTE: the DC bin is intentionally left as the transform produces it.  The infinite
    # Ram-Lak series sums to zero at DC, but the *truncated* kernel's small residual
    # (~2e-4 relative to the Nyquist response) is what compensates for the finite kernel
    # support: forcing it to zero shifts reconstructed attenuation by ~1.6 %, which
    # `test_fbp_recovers_attenuation` catches immediately.  Correctness is asserted on
    # the reconstruction, not on the filter's DC bin.

    freqs = torch.fft.rfftfreq(n_fft, d=du, device=device, dtype=torch.float32)
    nyquist = 0.5 / du
    limit = nyquist * max(cutoff, 1e-6)
    norm = torch.clamp(freqs / limit, max=1.0)

    key = name.lower()
    if key in ("ramlak", "ram-lak", "ramp", "none"):
        window = torch.ones_like(norm)
    elif key in ("shepp", "shepp-logan"):
        window = torch.sinc(0.5 * norm)
    elif key == "cosine":
        window = torch.cos(0.5 * math.pi * norm)
    elif key == "hann":
        window = 0.5 * (1.0 + torch.cos(math.pi * norm))
    elif key == "hamming":
        window = 0.54 + 0.46 * torch.cos(math.pi * norm)
    else:
        raise ValueError(f"unknown ramp apodisation {name!r}")

    window = torch.where(freqs <= limit, window, torch.zeros_like(window))
    return (ramp.clamp_min(0.0) * window).to(dtype)


# --------------------------------------------------------------------------------------
# Autograd wrappers: A and A^T with hand-written, matched gradients
# --------------------------------------------------------------------------------------
class _ProjectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image: torch.Tensor, projector: "CTProjector") -> torch.Tensor:  # noqa: D102
        ctx.projector = projector
        ctx.image_shape = image.shape
        return projector._project_impl(image)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # noqa: D102
        b, c, h, w = ctx.image_shape
        grad_in = ctx.projector._backproject_impl(grad_out.contiguous(), h, w)
        return grad_in, None


class _BackprojectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sino: torch.Tensor, projector: "CTProjector", h: int, w: int):  # noqa: D102
        ctx.projector = projector
        ctx.sino_shape = sino.shape
        return projector._backproject_impl(sino, h, w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # noqa: D102
        grad_in = ctx.projector._project_impl(grad_out.contiguous())
        return grad_in, None, None, None


# --------------------------------------------------------------------------------------
# Projector module
# --------------------------------------------------------------------------------------
class CTProjector(nn.Module):
    """Differentiable CT forward/adjoint operator pair plus FBP.

    Parameters
    ----------
    cfg
        Geometry description.
    device
        Device on which the (buffer-resident) geometry tensors live.

    Notes
    -----
    The module owns no learnable parameters; geometry tensors are registered as
    buffers so that ``model.to(device)`` moves them with the network.
    """

    def __init__(self, cfg: GeometryConfig, device: torch.device | str = "cpu") -> None:
        super().__init__()
        if cfg.mode == "parallel" and cfg.angle_range > 180.0 + 1e-6:
            cfg = GeometryConfig(**{**cfg.__dict__, "angle_range": 180.0})
        self.cfg = cfg
        geo = build_ray_geometry(cfg)
        self.register_buffer("origins", geo.origins, persistent=False)
        self.register_buffer("directions", geo.directions, persistent=False)
        self.register_buffer("t_values", geo.t_values, persistent=False)
        self.register_buffer("angles", geo.angles, persistent=False)
        self.register_buffer("det_positions", geo.det_positions, persistent=False)
        self.register_buffer("fan_weights", geo.fan_weights, persistent=False)
        self.dt = geo.dt
        self.mode = geo.mode
        self.image_size = geo.image_size
        self.n_angles = geo.n_angles
        self.n_detectors = geo.n_detectors
        self.n_samples = geo.n_samples
        self.angle_chunk = max(1, int(cfg.angle_chunk))
        self._n_fft = 1 << int(math.ceil(math.log2(max(2 * self.n_detectors, 64))))
        self.to(device)

    # -- geometry helpers --------------------------------------------------------------
    @property
    def sino_shape(self) -> Tuple[int, int]:
        return self.n_angles, self.n_detectors

    def _norm_grid(self, points: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Map physical (x, y) offsets from the image centre to ``grid_sample`` coords."""
        gx = 2.0 * points[..., 0] / max(width - 1, 1)
        gy = 2.0 * points[..., 1] / max(height - 1, 1)
        return torch.stack((gx, gy), dim=-1)

    # -- core implementations (no autograd graph inside) --------------------------------
    def _project_impl(self, image: torch.Tensor) -> torch.Tensor:
        b, c, h, w = image.shape
        out = image.new_empty((b, c, self.n_angles, self.n_detectors))
        t = self.t_values.view(1, 1, -1, 1)
        for a0 in range(0, self.n_angles, self.angle_chunk):
            a1 = min(a0 + self.angle_chunk, self.n_angles)
            org = self.origins[a0:a1].unsqueeze(2)            # (Ac, S, 1, 2)
            dirv = self.directions[a0:a1].unsqueeze(2)        # (Ac, S, 1, 2)
            pts = org + t * dirv                              # (Ac, S, Nt, 2)
            grid = self._norm_grid(pts, h, w).reshape(1, -1, self.n_samples, 2)
            grid = grid.expand(b, -1, -1, -1)
            sampled = _sample(image, grid)                    # (B, C, Ac*S, Nt)
            out[:, :, a0:a1, :] = (
                sampled.sum(dim=-1).reshape(b, c, a1 - a0, self.n_detectors) * self.dt
            )
        return out

    def _backproject_impl(self, sino: torch.Tensor, height: int, width: int) -> torch.Tensor:
        b, c = sino.shape[0], sino.shape[1]
        out = sino.new_zeros((b, c, height, width))
        t = self.t_values.view(1, 1, -1, 1)
        for a0 in range(0, self.n_angles, self.angle_chunk):
            a1 = min(a0 + self.angle_chunk, self.n_angles)
            org = self.origins[a0:a1].unsqueeze(2)
            dirv = self.directions[a0:a1].unsqueeze(2)
            pts = org + t * dirv
            grid = self._norm_grid(pts, height, width).reshape(1, -1, self.n_samples, 2)
            grid = grid.expand(b, -1, -1, -1)
            vals = sino[:, :, a0:a1, :].reshape(b, c, -1, 1) * self.dt
            vals = vals.expand(b, c, (a1 - a0) * self.n_detectors, self.n_samples)
            out = out + _sample_transpose(vals.contiguous(), grid, height, width)
        return out

    # -- public API --------------------------------------------------------------------
    def project(self, image: torch.Tensor) -> torch.Tensor:
        """Forward projection ``A x``.  ``(B,C,H,W) -> (B,C,A,S)``."""
        self._check_image(image)
        with torch.autocast(device_type=image.device.type, enabled=False):
            return _ProjectFn.apply(image.float(), self)

    def backproject(
        self, sino: torch.Tensor, height: Optional[int] = None, width: Optional[int] = None
    ) -> torch.Tensor:
        """Exact adjoint ``A^T y``.  ``(B,C,A,S) -> (B,C,H,W)``."""
        h = int(height or self.image_size)
        w = int(width or self.image_size)
        self._check_sino(sino)
        with torch.autocast(device_type=sino.device.type, enabled=False):
            return _BackprojectFn.apply(sino.float(), self, h, w)

    def filter_sinogram(self, sino: torch.Tensor) -> torch.Tensor:
        """Apply geometry weighting + apodised ramp filtering along the detector axis."""
        self._check_sino(sino)
        sino = sino.float()
        if self.mode == "fan":
            spacing = self.cfg.det_spacing * self.cfg.dso / self.cfg.dsd
            u_virtual = self.det_positions * (self.cfg.dso / self.cfg.dsd)
            w1 = self.cfg.dso / torch.sqrt(self.cfg.dso ** 2 + u_virtual ** 2)
            sino = sino * w1.view(1, 1, 1, -1)
        else:
            spacing = self.cfg.det_spacing

        kernel = ramp_filter_kernel(
            self._n_fft,
            spacing,
            self.cfg.filter_name,
            self.cfg.filter_cutoff,
            device=sino.device,
            dtype=torch.float32,
        )
        pad = self._n_fft - self.n_detectors
        padded = F.pad(sino, (0, pad))
        spectrum = torch.fft.rfft(padded, dim=-1)
        filtered = torch.fft.irfft(spectrum * kernel.view(1, 1, 1, -1), n=self._n_fft, dim=-1)
        return filtered[..., : self.n_detectors].contiguous()

    def fbp(
        self, sino: torch.Tensor, height: Optional[int] = None, width: Optional[int] = None
    ) -> torch.Tensor:
        """Filtered back-projection reconstruction (pixel-driven, weighted)."""
        h = int(height or self.image_size)
        w = int(width or self.image_size)
        with torch.autocast(device_type=sino.device.type, enabled=False):
            q = self.filter_sinogram(sino)
            return self._weighted_backprojection(q, h, w)

    # -- pixel-driven weighted back-projection used by FBP ------------------------------
    def _weighted_backprojection(self, q: torch.Tensor, height: int, width: int) -> torch.Tensor:
        b, c = q.shape[0], q.shape[1]
        device, dtype = q.device, q.dtype
        ys = (torch.arange(height, device=device, dtype=dtype) - 0.5 * (height - 1))
        xs = (torch.arange(width, device=device, dtype=dtype) - 0.5 * (width - 1))
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")            # (H, W)

        if self.mode == "fan":
            spacing = self.cfg.det_spacing * self.cfg.dso / self.cfg.dsd
            d_beta = 2.0 * math.pi / self.n_angles
            global_scale = 0.5 * d_beta
        else:
            spacing = self.cfg.det_spacing
            d_beta = math.pi / self.n_angles
            global_scale = d_beta

        half = 0.5 * (self.n_detectors - 1)
        out = torch.zeros((b, c, height, width), device=device, dtype=dtype)

        for a0 in range(0, self.n_angles, self.angle_chunk):
            a1 = min(a0 + self.angle_chunk, self.n_angles)
            ang = self.angles[a0:a1].to(dtype).view(-1, 1, 1)      # (Ac,1,1)
            cos_b, sin_b = torch.cos(ang), torch.sin(ang)
            lateral = -xx.unsqueeze(0) * sin_b + yy.unsqueeze(0) * cos_b   # (Ac,H,W)
            axial = xx.unsqueeze(0) * cos_b + yy.unsqueeze(0) * sin_b

            if self.mode == "fan":
                L = self.cfg.dso + axial
                L = torch.where(L.abs() < 1e-3, torch.full_like(L, 1e-3), L)
                u_virtual = lateral * (self.cfg.dso / L)
                weight = (self.cfg.dso / L) ** 2
            else:
                u_virtual = lateral
                weight = torch.ones_like(lateral)

            idx = u_virtual / spacing + half                        # (Ac,H,W) in [0, S-1]
            gx = 2.0 * idx / max(self.n_detectors - 1, 1) - 1.0
            grid = torch.stack((gx, torch.zeros_like(gx)), dim=-1)  # (Ac,H,W,2)

            rows = q[:, :, a0:a1, :].permute(0, 2, 1, 3).reshape(b * (a1 - a0), c, 1, -1)
            grid_b = grid.unsqueeze(0).expand(b, -1, -1, -1, -1).reshape(
                b * (a1 - a0), height, width, 2
            )
            sampled = F.grid_sample(rows, grid_b, **_GRID_KW)       # (B*Ac, C, H, W)
            sampled = sampled.reshape(b, a1 - a0, c, height, width)
            out = out + (sampled * weight.unsqueeze(0).unsqueeze(2)).sum(dim=1)

        return out * global_scale

    # -- validation --------------------------------------------------------------------
    def _check_image(self, image: torch.Tensor) -> None:
        if image.dim() != 4:
            raise ValueError(f"expected image of shape (B,C,H,W), got {tuple(image.shape)}")

    def _check_sino(self, sino: torch.Tensor) -> None:
        if sino.dim() != 4:
            raise ValueError(f"expected sinogram of shape (B,C,A,S), got {tuple(sino.shape)}")
        if sino.shape[-2:] != (self.n_angles, self.n_detectors):
            raise ValueError(
                f"sinogram shape {tuple(sino.shape[-2:])} does not match geometry "
                f"{(self.n_angles, self.n_detectors)}"
            )

    # -- diagnostics -------------------------------------------------------------------
    @torch.no_grad()
    def adjoint_error(self, seed: int = 0, size: Optional[int] = None) -> float:
        """Relative dot-product test ``|<Ax,y> - <x,A^T y>| / |<Ax,y>|``.

        A value below ~1e-5 confirms the operator pair is numerically matched; the
        unrolled data-consistency step depends on it.
        """
        n = int(size or self.image_size)
        dev = self.origins.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.rand((1, 1, n, n), generator=g).to(dev)
        y = torch.rand((1, 1, self.n_angles, self.n_detectors), generator=g).to(dev)
        ax = self._project_impl(x)
        aty = self._backproject_impl(y, n, n)
        lhs = float((ax * y).sum())
        rhs = float((x * aty).sum())
        return abs(lhs - rhs) / max(abs(lhs), 1e-12)

    @torch.no_grad()
    def power_method_lipschitz(self, n_iter: int = 30, seed: int = 0) -> float:
        """Largest singular value of ``A`` (i.e. ``||A^T A||``\\ :sup:`1/2`).

        Used to set a provably stable data-consistency step size
        :math:`\\lambda \\le 1/\\sigma_{\\max}^2`.
        """
        dev = self.origins.device
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.rand((1, 1, self.image_size, self.image_size), generator=g).to(dev)
        v = v / v.norm()
        sigma = 0.0
        for _ in range(n_iter):
            w = self._backproject_impl(self._project_impl(v), self.image_size, self.image_size)
            norm = float(w.norm())
            if norm < 1e-20:
                break
            v = w / norm
            sigma = math.sqrt(norm)
        return sigma
