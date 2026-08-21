"""Robustness and domain-generalisation stress tests.

The perturbations here are not a generic corruption benchmark; each one corresponds to a
failure mode the systematic review documents for LDCT reconstruction networks:

======================  ==================================================================
Perturbation            Evidence from the review
======================  ==================================================================
Dose sweep              Transfer across dose levels degrades ("excessive smoothing at
                        moderate doses"); the recommended protocol asks for 10 %, 25 %
                        and 50 % dose.
Reconstruction kernel   Image-domain CNNs "generalise poorly across reconstruction
                        kernels" -- the single clearest generalisation finding.
Scanner / site shift    Cross-scanner validation is largely absent; leave-one-site-out.
Detector gain drift     Systematic acquisition variation that a physics-informed model
                        should absorb and an image-domain model should not.
Sparse views            Streak-artefact regime; tests whether the data-consistency layer
                        still helps when the measurement is under-sampled.
Added image noise/blur  Generic acquisition variability, reported as a sanity control.
======================  ==================================================================

Every perturbation is applied at **inference only**, to a model trained on the nominal
condition -- the point is generalisation without fine-tuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import GeometryConfig, NoiseConfig
from .physics.radon import CTProjector


# --------------------------------------------------------------------------------------
# image-domain perturbations
# --------------------------------------------------------------------------------------
def add_gaussian_noise(
    x: torch.Tensor, sigma_hu: float, hu_range: float = 4095.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise of ``sigma_hu`` Hounsfield units."""
    if sigma_hu <= 0:
        return x
    scale = sigma_hu / hu_range
    noise = (
        torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        if generator is not None else torch.randn_like(x)
    )
    return x + scale * noise


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur; ``sigma`` in pixels (resolution degradation)."""
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, k.numel())
    ky = k.view(1, 1, -1, 1).expand(c, 1, k.numel(), 1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), ky, groups=c)


def contrast_shift(x: torch.Tensor, gain: float = 1.0, offset_hu: float = 0.0,
                   hu_range: float = 4095.0) -> torch.Tensor:
    """Linear HU miscalibration: ``x -> gain * x + offset``."""
    return x * gain + offset_hu / hu_range


# --------------------------------------------------------------------------------------
# acquisition-domain perturbations
# --------------------------------------------------------------------------------------
#: Vendor-style reconstruction kernels expressed the way a scanner actually implements
#: them -- as the apodisation of the ramp filter, not as an image post-process.
#: ``(filter_name, cutoff)`` pairs spanning smooth-body to sharp-bone reconstructions.
KERNEL_PRESETS: Dict[str, Tuple[str, float]] = {
    "very_smooth": ("hann", 0.45),
    "smooth": ("hann", 0.70),
    "standard": ("hann", 1.00),
    "sharp": ("shepp", 1.00),
    "very_sharp": ("ramlak", 1.00),
}


def kernel_variant_geometry(geom: GeometryConfig, kernel: str) -> GeometryConfig:
    """Return a copy of ``geom`` reconstructed with a different vendor kernel.

    A reconstruction kernel *is* the apodisation applied to the ramp filter, so changing
    it here -- rather than filtering the sinogram or blurring the image -- reproduces the
    real cross-kernel domain shift, including its effect on both spatial resolution and
    noise texture (the two move together on a real scanner, which is exactly what makes
    the shift hard for image-domain denoisers trained on one kernel).
    """
    if kernel not in KERNEL_PRESETS:
        raise KeyError(f"unknown kernel {kernel!r}; available: {sorted(KERNEL_PRESETS)}")
    name, cutoff = KERNEL_PRESETS[kernel]
    return GeometryConfig(**{**geom.__dict__, "filter_name": name, "filter_cutoff": cutoff})


def detector_response_shift(
    sino: torch.Tensor, sharpness: float, projector: Optional[CTProjector] = None
) -> torch.Tensor:
    """Frequency reweighting of the detector response along the channel axis.

    Distinct from a kernel change: this models a detector whose point-spread function
    differs from the one the model was trained on (different pixel pitch or scintillator),
    which perturbs the *measurement* rather than the reconstruction filter.
    """
    if abs(sharpness - 1.0) < 1e-6:
        return sino
    n = sino.shape[-1]
    n_fft = 1 << int(math.ceil(math.log2(max(2 * n, 64))))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0, device=sino.device, dtype=torch.float32)
    response = (1.0 + freqs / 0.5).clamp(min=1e-6) ** (2.0 * (sharpness - 1.0))
    padded = F.pad(sino.float(), (0, n_fft - n))
    spectrum = torch.fft.rfft(padded, dim=-1) * response.view(1, 1, 1, -1)
    return torch.fft.irfft(spectrum, n=n_fft, dim=-1)[..., :n].contiguous()


def detector_gain_drift(
    sino: torch.Tensor, amplitude: float = 0.02, period: int = 37
) -> torch.Tensor:
    """Slowly varying multiplicative gain error across detector channels."""
    if amplitude <= 0:
        return sino
    s = torch.arange(sino.shape[-1], device=sino.device, dtype=sino.dtype)
    gain = 1.0 + amplitude * torch.sin(2 * math.pi * s / max(period, 1))
    return sino * gain.view(1, 1, 1, -1)


def subsample_views(sino: torch.Tensor, factor: int) -> torch.Tensor:
    """Sparse-view acquisition: keep every ``factor``-th view, interpolate the rest.

    The sinogram keeps its original shape so the geometry and the projector are
    unchanged; only the *information content* is reduced, which isolates the effect of
    angular under-sampling from any change in the forward model.
    """
    if factor <= 1:
        return sino
    kept = sino[:, :, ::factor, :]
    return F.interpolate(
        kept, size=(sino.shape[-2], sino.shape[-1]), mode="bilinear", align_corners=False
    )


# --------------------------------------------------------------------------------------
# phantoms for physical image-quality metrics
# --------------------------------------------------------------------------------------
def edge_phantom(size: int, contrast_hu: float = 500.0, hu_min: float = -1024.0,
                 hu_max: float = 3071.0, device: torch.device | str = "cpu") -> torch.Tensor:
    """Half-plane edge phantom in normalised HU, for the MTF measurement."""
    img = torch.zeros((1, 1, size, size), device=device)
    img[..., size // 2:] = contrast_hu
    return (img.clamp(hu_min, hu_max) - hu_min) / (hu_max - hu_min)


def uniform_phantom(size: int, value_hu: float = 0.0, radius_frac: float = 0.4,
                    hu_min: float = -1024.0, hu_max: float = 3071.0,
                    device: torch.device | str = "cpu") -> torch.Tensor:
    """Uniform water disc in normalised HU, for the NPS measurement."""
    coords = torch.arange(size, device=device, dtype=torch.float32) - 0.5 * (size - 1)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    disc = ((xx ** 2 + yy ** 2).sqrt() <= radius_frac * size).float()
    img = disc * value_hu + (1 - disc) * hu_min
    return ((img.clamp(hu_min, hu_max) - hu_min) / (hu_max - hu_min)).view(1, 1, size, size)


def insert_lesions(
    image: torch.Tensor,
    contrasts_hu: Sequence[float],
    radii: Sequence[int],
    hu_range: float = 4095.0,
    ring_radius_frac: float = 0.22,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Insert low-contrast discs of known contrast and size for the :math:`d'` endpoint.

    Inserts are placed on a ring inside the object so that every one sits on comparable
    background, which is what makes the CNR and detectability values comparable across
    sizes and contrasts.
    """
    b, _, h, w = image.shape
    out = image.clone()
    specs: List[Dict[str, Any]] = []
    coords_y = torch.arange(h, device=image.device, dtype=torch.float32) - 0.5 * (h - 1)
    coords_x = torch.arange(w, device=image.device, dtype=torch.float32) - 0.5 * (w - 1)
    yy, xx = torch.meshgrid(coords_y, coords_x, indexing="ij")

    n = len(contrasts_hu) * len(radii)
    k = 0
    ring = ring_radius_frac * min(h, w)
    for contrast in contrasts_hu:
        for radius in radii:
            angle = 2 * math.pi * k / max(n, 1)
            cy, cx = ring * math.sin(angle), ring * math.cos(angle)
            r = ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt()
            mask = torch.clamp(radius + 0.5 - r, 0.0, 1.0)
            out = out + (contrast / hu_range) * mask.view(1, 1, h, w)
            specs.append(
                {
                    "contrast_hu": float(contrast), "radius_px": int(radius),
                    "cy": float(cy), "cx": float(cx),
                    "mask": mask.view(1, 1, h, w),
                    "background": (
                        (r > radius * 2.5) & (r < radius * 2.5 + 12)
                    ).view(1, 1, h, w),
                }
            )
            k += 1
    return out, specs


# --------------------------------------------------------------------------------------
# perturbation registry
# --------------------------------------------------------------------------------------
@dataclass
class Perturbation:
    """One named stress condition applied at inference time."""

    name: str
    kind: str            # {"dose", "sinogram", "image"}
    apply: Callable[..., Any]
    params: Dict[str, Any]
    rationale: str


def default_perturbations(
    noise_cfg: NoiseConfig,
    sigmas: Sequence[float] = (5.0, 10.0, 20.0),
    blurs: Sequence[float] = (0.5, 1.0),
) -> List[Perturbation]:
    """The stress battery derived from the review's documented failure modes."""
    items: List[Perturbation] = [
        Perturbation("nominal", "dose", lambda s, **k: s,
                     {"dose_fraction": noise_cfg.primary_dose_fraction},
                     "Training condition; the reference point for every other row."),
    ]
    for dose in noise_cfg.dose_fractions:
        if abs(dose - noise_cfg.primary_dose_fraction) < 1e-9:
            continue
        items.append(
            Perturbation(
                f"dose_{int(dose * 100)}pct", "dose", lambda s, **k: s,
                {"dose_fraction": float(dose)},
                "Dose transfer; the review reports degradation away from the trained dose.",
            )
        )
    for kernel in ("smooth", "sharp", "very_sharp"):
        items.append(
            Perturbation(
                f"kernel_{kernel}", "kernel", kernel_variant_geometry, {"kernel": kernel},
                "Reconstruction-kernel shift -- the clearest documented generalisation "
                "failure of image-domain CNNs.",
            )
        )
    for sharp in (0.8, 1.25):
        items.append(
            Perturbation(
                f"detector_response_{sharp:g}", "sinogram", detector_response_shift,
                {"sharpness": sharp},
                "Detector point-spread mismatch (different pixel pitch/scintillator).",
            )
        )
    items.append(
        Perturbation("detector_gain_2pct", "sinogram", detector_gain_drift,
                     {"amplitude": 0.02, "period": 37},
                     "Systematic detector gain error; a physics-informed model should "
                     "absorb it through data consistency.")
    )
    for factor in (2, 4):
        items.append(
            Perturbation(f"sparse_views_{factor}x", "sinogram", subsample_views,
                         {"factor": factor},
                         "Angular under-sampling (streak regime).")
        )
    for sigma in sigmas:
        items.append(
            Perturbation(f"image_noise_{sigma:g}HU", "image", add_gaussian_noise,
                         {"sigma_hu": float(sigma)},
                         "Generic additive noise control.")
        )
    for blur in blurs:
        items.append(
            Perturbation(f"blur_{blur:g}px", "image", gaussian_blur, {"sigma": float(blur)},
                         "Resolution degradation control.")
        )
    return items
