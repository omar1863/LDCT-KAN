"""Physics-based low-dose CT simulation and HU/attenuation conversions.

The simulator follows the standard transmission-tomography measurement model used by
the AAPM Low-Dose CT Grand Challenge community: a monoenergetic beam, Poisson photon
statistics and additive Gaussian electronic read-out noise,

.. math::

   \\tilde{I}_{a,s} \\sim \\mathrm{Poisson}\\!\\left(I_0 e^{-p_{a,s}}\\right)
                        + \\mathcal{N}(0,\\sigma_e^2), \\qquad
   \\tilde{p}_{a,s} = -\\log\\!\\frac{\\max(\\tilde{I}_{a,s}, I_{\\min})}{I_0}.

The dose level is controlled through the blank scan intensity :math:`I_0`; a dose
fraction :math:`\\delta` corresponds to :math:`I_0 \\leftarrow \\delta I_0`.  This yields
the statistical weights :math:`w_{a,s}=\\tilde{I}_{a,s}` required by the
penalised-weighted-least-squares (PWLS) data-fidelity term used in the loss and in the
unrolled data-consistency layer.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..config import NoiseConfig
from .radon import CTProjector


def hu_to_mu(hu: torch.Tensor, mu_water: float) -> torch.Tensor:
    """Hounsfield units -> linear attenuation coefficient."""
    return mu_water * (1.0 + hu / 1000.0)


def mu_to_hu(mu: torch.Tensor, mu_water: float) -> torch.Tensor:
    """Linear attenuation coefficient -> Hounsfield units."""
    return 1000.0 * (mu / mu_water - 1.0)


class LowDoseSimulator(nn.Module):
    """Generate physically consistent low-dose sinograms from full-dose images.

    Parameters
    ----------
    projector
        The differentiable forward operator defining the acquisition geometry.
    cfg
        Noise / dose configuration.

    Notes
    -----
    * Simulation is done in *attenuation* units; the network operates on normalised HU.
    * Poisson sampling uses ``torch.poisson`` (exact for the counts encountered here)
      and falls back to a Gaussian approximation above ``1e7`` expected counts, where the
      relative error of the approximation is below 0.03 %.
    """

    def __init__(self, projector: CTProjector, cfg: NoiseConfig) -> None:
        super().__init__()
        self.projector = projector
        self.cfg = cfg

    # -- normalisation ------------------------------------------------------------------
    def normalize_hu(self, hu: torch.Tensor) -> torch.Tensor:
        """Map HU to ``[0, 1]`` using the configured clipping range."""
        lo, hi = self.cfg.hu_min, self.cfg.hu_max
        return (hu.clamp(lo, hi) - lo) / (hi - lo)

    def denormalize_hu(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`normalize_hu` (no clipping, so gradients stay alive)."""
        lo, hi = self.cfg.hu_min, self.cfg.hu_max
        return x * (hi - lo) + lo

    def normalized_to_mu(self, x: torch.Tensor) -> torch.Tensor:
        return hu_to_mu(self.denormalize_hu(x), self.cfg.mu_water)

    def mu_to_normalized(self, mu: torch.Tensor) -> torch.Tensor:
        return self.normalize_hu(mu_to_hu(mu, self.cfg.mu_water))

    # -- acquisition --------------------------------------------------------------------
    @torch.no_grad()
    def simulate(
        self,
        image_norm: torch.Tensor,
        dose_fraction: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Simulate one low-dose acquisition.

        Parameters
        ----------
        image_norm
            ``(B,1,H,W)`` full-dose reference image in normalised HU (``[0,1]``).
        dose_fraction
            Fraction of the routine dose; defaults to ``cfg.primary_dose_fraction``.
        generator
            Optional RNG for reproducible noise realisations.

        Returns
        -------
        dict with keys
            ``sino_clean``  noiseless line integrals ``(B,1,A,S)``
            ``sino_low``    noisy line integrals ``(B,1,A,S)``
            ``counts``      post-detection photon counts, i.e. the PWLS weights
            ``fbp_low``     FBP reconstruction of ``sino_low`` in normalised HU
            ``fbp_full``    FBP reconstruction of ``sino_clean`` in normalised HU
        """
        delta = float(self.cfg.primary_dose_fraction if dose_fraction is None else dose_fraction)
        if not 0.0 < delta <= 1.0:
            raise ValueError(f"dose_fraction must lie in (0, 1], got {delta}")

        mu = self.normalized_to_mu(image_norm).clamp_min(0.0)
        sino_clean = self.projector.project(mu)

        i0 = self.cfg.blank_photons_full * delta
        expected = i0 * torch.exp(-sino_clean.clamp(min=0.0, max=30.0))

        if expected.max() > 1e7:
            noisy = expected + torch.sqrt(expected.clamp_min(1.0)) * _randn_like(
                expected, generator
            )
        else:
            noisy = _poisson(expected, generator)
        if self.cfg.electronic_sigma > 0:
            noisy = noisy + self.cfg.electronic_sigma * _randn_like(noisy, generator)

        counts = noisy.clamp_min(self.cfg.min_counts)
        sino_low = -torch.log(counts / i0)

        return {
            "sino_clean": sino_clean,
            "sino_low": sino_low,
            "counts": counts,
            "fbp_low": self.mu_to_normalized(self.projector.fbp(sino_low)),
            "fbp_full": self.mu_to_normalized(self.projector.fbp(sino_clean)),
            "dose_fraction": torch.tensor(delta, device=image_norm.device),
        }

    # -- PWLS weights -------------------------------------------------------------------
    @staticmethod
    def pwls_weights(counts: torch.Tensor) -> torch.Tensor:
        """Statistical weights ``w = I`` normalised to unit mean.

        For transmission tomography the variance of the log-transformed measurement is
        :math:`\\sigma^2_{p}\\approx 1/I`, so the maximum-likelihood weighting is
        :math:`w \\propto I`.  Normalising by the mean makes the weighted residual
        scale-free, which keeps the data-consistency step size interpretable.
        """
        w = counts.clamp_min(1.0)
        return w / w.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)


def _poisson(rate: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    if generator is None:
        return torch.poisson(rate)
    return torch.poisson(rate, generator=generator)


def _randn_like(x: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    if generator is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
