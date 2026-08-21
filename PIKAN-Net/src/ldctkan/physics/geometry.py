"""Ray parameterisation for 2-D fan-beam and parallel-beam CT geometries.

Both geometries are reduced to a single ray-driven representation

.. math:: \\mathbf{p}(a, s, t) = \\mathbf{o}_{a,s} + t\\,\\mathbf{d}_{a,s},

so that one bilinear sampler implements the forward projector for either mode.
All lengths are in *pixel units* of the reconstruction grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch

from ..config import GeometryConfig


@dataclass
class RayGeometry:
    """Pre-computed ray origins / directions and per-ray sampling metadata.

    Attributes
    ----------
    origins : torch.Tensor
        ``(A, S, 2)`` entry point of each ray in image coordinates (x, y).
    directions : torch.Tensor
        ``(A, S, 2)`` unit direction of each ray.
    t_values : torch.Tensor
        ``(N_t,)`` sampling positions along every ray (shared, uniform).
    dt : float
        Spacing between consecutive samples; the line-integral quadrature weight.
    angles : torch.Tensor
        ``(A,)`` gantry angles in radians.
    det_positions : torch.Tensor
        ``(S,)`` signed detector-bin offsets from the detector centre.
    fan_weights : torch.Tensor
        ``(1, 1, A, S)`` cosine weights used by fan-beam FBP (all ones for parallel beam).
    mode : str
    image_size : int
    """

    origins: torch.Tensor
    directions: torch.Tensor
    t_values: torch.Tensor
    dt: float
    angles: torch.Tensor
    det_positions: torch.Tensor
    fan_weights: torch.Tensor
    mode: str
    image_size: int

    @property
    def n_angles(self) -> int:
        return int(self.origins.shape[0])

    @property
    def n_detectors(self) -> int:
        return int(self.origins.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.t_values.shape[0])

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "RayGeometry":
        dtype = dtype or self.origins.dtype
        return RayGeometry(
            origins=self.origins.to(device=device, dtype=dtype),
            directions=self.directions.to(device=device, dtype=dtype),
            t_values=self.t_values.to(device=device, dtype=dtype),
            dt=self.dt,
            angles=self.angles.to(device=device, dtype=dtype),
            det_positions=self.det_positions.to(device=device, dtype=dtype),
            fan_weights=self.fan_weights.to(device=device, dtype=dtype),
            mode=self.mode,
            image_size=self.image_size,
        )


def build_ray_geometry(cfg: GeometryConfig, dtype: torch.dtype = torch.float32) -> RayGeometry:
    """Materialise :class:`RayGeometry` from a :class:`~ldctkan.config.GeometryConfig`."""
    if cfg.mode not in ("fan", "parallel"):
        raise ValueError(f"unsupported geometry mode {cfg.mode!r}; use 'fan' or 'parallel'")
    if cfg.mode == "fan" and cfg.dsd <= cfg.dso:
        raise ValueError("fan-beam geometry requires dsd > dso")

    angles = torch.linspace(
        0.0, math.radians(cfg.angle_range), cfg.n_angles + 1, dtype=torch.float64
    )[:-1]
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    # Beam axis (source -> detector centre) and in-plane detector direction.
    axis = torch.stack([cos_a, sin_a], dim=-1)              # (A, 2)
    det_dir = torch.stack([-sin_a, cos_a], dim=-1)          # (A, 2)

    s_idx = torch.arange(cfg.n_detectors, dtype=torch.float64)
    det_positions = (s_idx - 0.5 * (cfg.n_detectors - 1)) * cfg.det_spacing  # (S,)

    radius = float(cfg.resolved_fov_radius())
    n_t = int(cfg.resolved_samples_per_ray())

    if cfg.mode == "parallel":
        # Rays enter the FOV at -radius along the beam axis, offset by the detector position.
        origins = (
            det_positions[None, :, None] * det_dir[:, None, :]
            - radius * axis[:, None, :]
        )                                                    # (A, S, 2)
        directions = axis[:, None, :].expand(cfg.n_angles, cfg.n_detectors, 2).clone()
        t_span = 2.0 * radius
        fan_weights = torch.ones(1, 1, cfg.n_angles, cfg.n_detectors, dtype=torch.float64)
    else:
        source = -cfg.dso * axis                             # (A, 2)
        det_centre = (cfg.dsd - cfg.dso) * axis              # (A, 2)
        det_points = det_centre[:, None, :] + det_positions[None, :, None] * det_dir[:, None, :]
        rays = det_points - source[:, None, :]               # (A, S, 2)
        directions = rays / rays.norm(dim=-1, keepdim=True)
        # Enter/exit the FOV sphere of `radius` centred at the iso-centre.
        origins = source[:, None, :] + (cfg.dso - radius) * directions
        t_span = 2.0 * radius
        # cos(gamma) weight for a flat detector (equidistant fan-beam FBP).
        gamma_w = cfg.dsd / torch.sqrt(cfg.dsd ** 2 + det_positions ** 2)
        fan_weights = gamma_w[None, None, None, :].expand(
            1, 1, cfg.n_angles, cfg.n_detectors
        ).clone()

    dt = t_span / float(n_t - 1)
    t_values = torch.linspace(0.0, t_span, n_t, dtype=torch.float64)

    return RayGeometry(
        origins=origins.to(dtype),
        directions=directions.to(dtype),
        t_values=t_values.to(dtype),
        dt=float(dt),
        angles=angles.to(dtype),
        det_positions=det_positions.to(dtype),
        fan_weights=fan_weights.to(dtype),
        mode=cfg.mode,
        image_size=int(cfg.image_size),
    )


def geometry_summary(geo: RayGeometry) -> Tuple[str, ...]:
    """Human-readable one-line description used by the notebook/EDA report."""
    return (
        f"mode={geo.mode}",
        f"grid={geo.image_size}x{geo.image_size}",
        f"views={geo.n_angles}",
        f"detectors={geo.n_detectors}",
        f"samples/ray={geo.n_samples}",
        f"dt={geo.dt:.4f}px",
    )
