"""Differentiable CT acquisition physics (forward model, FBP, low-dose simulation)."""

from .geometry import RayGeometry, build_ray_geometry
from .radon import CTProjector, ramp_filter_kernel
from .noise import LowDoseSimulator, hu_to_mu, mu_to_hu

__all__ = [
    "RayGeometry",
    "build_ray_geometry",
    "CTProjector",
    "ramp_filter_kernel",
    "LowDoseSimulator",
    "hu_to_mu",
    "mu_to_hu",
]
