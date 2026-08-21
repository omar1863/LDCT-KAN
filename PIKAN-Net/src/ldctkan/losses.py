r"""Composite objective for physics-informed LDCT reconstruction.

The loss is *derived from the task*, not chosen by preference.  Each term answers a
specific finding of the systematic review:

.. math::

   \mathcal{L}
   = \underbrace{\sum_{t=1}^{T}\gamma^{\,T-t}\,\mathcal{L}_{\mathrm{char}}(x^{(t)},x^{\star})}
     _{\text{deep supervision of the unrolled stages}}
   + \lambda_{s}\bigl(1-\mathrm{SSIM}\bigr)
   + \lambda_{g}\lVert\nabla\hat{x}-\nabla x^{\star}\rVert_{1}
   + \lambda_{p}\,\mathcal{L}_{\mathrm{PWLS}}
   + \lambda_{u}\,\mathcal{L}_{\mathrm{NLL}}.

* **Charbonnier** rather than plain :math:`L_2`.  Pure MSE is the documented cause of the
  over-smoothing that "causes slight emphysema underestimation" and "excessive smoothing
  at moderate doses" in the reviewed CNN denoisers; the Charbonnier penalty is
  :math:`L_1`-like for large residuals and keeps edge contrast.
* **SSIM** targets the review's structural-fidelity endpoint directly.
* **Gradient L1** is the anatomical-detail-preservation term: the review's second
  primary endpoint is explicitly detail preservation, which pixel losses under-weight.
* **PWLS** is the *statistically correct* measurement-consistency term
  :math:`\tfrac12\lVert A\mu(\hat{x})-y\rVert^2_{W}` with :math:`W=\mathrm{diag}(I)`.  It
  keeps the reconstruction faithful to the physics rather than only to the training
  target, which is the mechanism behind the cross-scanner robustness the review
  attributes to physics-informed methods.
* **Gaussian NLL** trains the heteroscedastic head, giving calibrated aleatoric
  uncertainty -- present in 1 of 135 reviewed studies.

Adversarial and perceptual terms are provided for the GAN baseline only; they are *not*
part of the proposed model's objective, because the review's evidence for GAN losses is
about perceptual appearance, not about the noise-suppression/detail endpoints under test.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LossConfig, NoiseConfig
from .metrics import gradient_magnitude, ssim as ssim_metric


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    r"""Charbonnier (pseudo-Huber) penalty :math:`\sqrt{(x-y)^2+\epsilon^2}`."""
    return torch.sqrt((pred - target) ** 2 + eps * eps).mean()


def gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 distance between Sobel gradient fields (edge / texture preservation)."""
    return F.l1_loss(gradient_magnitude(pred), gradient_magnitude(target))


def gaussian_nll(
    pred: torch.Tensor, target: torch.Tensor, log_var: torch.Tensor
) -> torch.Tensor:
    r"""Heteroscedastic negative log-likelihood
    :math:`\tfrac12\bigl(e^{-s}(x-y)^2+s\bigr)` with :math:`s=\log\sigma^2`."""
    return 0.5 * (torch.exp(-log_var) * (pred - target) ** 2 + log_var).mean()


class PWLSConsistency(nn.Module):
    r"""Statistically weighted measurement-consistency penalty.

    :math:`\tfrac{1}{2}\lVert A\mu(\hat x) - y\rVert^2_{W}` with :math:`W` the
    photon-count weights, normalised by the number of measurements so the term is
    dimensionless and its weight transfers across geometries.
    """

    def __init__(self, projector, noise_cfg: NoiseConfig) -> None:
        super().__init__()
        self.projector = projector
        a = noise_cfg.mu_water * (noise_cfg.hu_max - noise_cfg.hu_min) / 1000.0
        b = noise_cfg.mu_water * (1.0 + noise_cfg.hu_min / 1000.0)
        self.register_buffer("hu_a", torch.tensor(float(a)), persistent=False)
        self.register_buffer("hu_b", torch.tensor(float(b)), persistent=False)

    def forward(
        self, pred: torch.Tensor, sino: torch.Tensor, weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:  # noqa: D102
        mu = self.hu_a * pred + self.hu_b
        residual = self.projector.project(mu) - sino
        if weights is None:
            weights = torch.ones_like(residual)
        return 0.5 * (weights * residual.pow(2)).mean()


class ReconstructionLoss(nn.Module):
    """The full composite objective, returning both the scalar and its breakdown."""

    def __init__(
        self,
        cfg: LossConfig,
        projector=None,
        noise_cfg: Optional[NoiseConfig] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.pwls: Optional[PWLSConsistency] = None
        if cfg.w_pwls > 0 and projector is not None and noise_cfg is not None:
            self.pwls = PWLSConsistency(projector, noise_cfg)

    def forward(
        self,
        outputs: Dict[str, object],
        target: torch.Tensor,
        sino: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate the objective.

        Parameters
        ----------
        outputs
            Model output dict (must contain ``output``; may contain ``stages`` and
            ``log_var``).
        target
            Full-dose reference in normalised HU.
        sino, weights
            Low-dose sinogram and PWLS weights; required only when ``w_pwls > 0``.
        """
        pred = outputs["output"]  # type: ignore[index]
        cfg = self.cfg
        parts: Dict[str, torch.Tensor] = {}

        stages: Sequence[torch.Tensor] = outputs.get("stages") or [pred]  # type: ignore[assignment]
        n = len(stages)
        recon = pred.new_zeros(())
        norm = 0.0
        for i, stage in enumerate(stages):
            w = cfg.deep_supervision_gamma ** (n - 1 - i)
            recon = recon + w * charbonnier(stage, target, cfg.charbonnier_eps)
            norm += w
        recon = recon / max(norm, 1e-8)
        parts["charbonnier"] = recon
        total = cfg.w_charbonnier * recon

        if cfg.w_ssim > 0:
            l_ssim = 1.0 - ssim_metric(pred, target).mean()
            parts["ssim"] = l_ssim
            total = total + cfg.w_ssim * l_ssim

        if cfg.w_gradient > 0:
            l_grad = gradient_l1(pred, target)
            parts["gradient"] = l_grad
            total = total + cfg.w_gradient * l_grad

        if self.pwls is not None and sino is not None:
            l_pwls = self.pwls(pred, sino, weights)
            parts["pwls"] = l_pwls
            total = total + cfg.w_pwls * l_pwls

        log_var = outputs.get("log_var")  # type: ignore[assignment]
        if cfg.w_nll > 0 and isinstance(log_var, torch.Tensor):
            l_nll = gaussian_nll(pred, target, log_var)
            parts["nll"] = l_nll
            total = total + cfg.w_nll * l_nll

        parts["total"] = total
        return parts


# --------------------------------------------------------------------------------------
# GAN baseline losses (used only by the WGAN-VGG / DU-GAN reproduction)
# --------------------------------------------------------------------------------------
class GradientPenalty(nn.Module):
    """WGAN-GP gradient penalty on interpolates between real and fake samples."""

    def __init__(self, weight: float = 10.0) -> None:
        super().__init__()
        self.weight = float(weight)

    def forward(
        self, critic: nn.Module, real: torch.Tensor, fake: torch.Tensor
    ) -> torch.Tensor:  # noqa: D102
        alpha = torch.rand(real.size(0), 1, 1, 1, device=real.device, dtype=real.dtype)
        interp = (alpha * real + (1 - alpha) * fake.detach()).requires_grad_(True)
        score = critic(interp)
        grads = torch.autograd.grad(
            outputs=score.sum(), inputs=interp, create_graph=True, retain_graph=True
        )[0]
        norm = grads.flatten(1).norm(dim=1)
        return self.weight * ((norm - 1.0) ** 2).mean()


class SelfSupervisedPerceptual(nn.Module):
    """Feature-space perceptual loss without an ImageNet backbone.

    The reviewed GAN papers use a VGG feature loss.  Downloading ImageNet weights is not
    reproducible inside an air-gapped single-GPU environment and VGG features transfer
    poorly to CT anyway, so the reproduction uses a *fixed random* multi-scale
    convolutional projection, which is a standard, seed-reproducible stand-in that
    preserves the character of the term (penalising differences in filtered feature
    statistics) without an external dependency.  The substitution is recorded in the
    baseline table.
    """

    def __init__(self, channels: int = 32, scales: int = 3, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        blocks: List[nn.Module] = []
        in_c = 1
        for _ in range(scales):
            conv = nn.Conv2d(in_c, channels, 3, stride=2, padding=1, bias=False)
            with torch.no_grad():
                conv.weight.copy_(
                    torch.randn(conv.weight.shape, generator=gen)
                    / (in_c * 9) ** 0.5
                )
            conv.weight.requires_grad_(False)
            blocks.append(conv)
            in_c = channels
        self.blocks = nn.ModuleList(blocks)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # noqa: D102
        a, b, loss = pred, target, pred.new_zeros(())
        for blk in self.blocks:
            a, b = F.gelu(blk(a)), F.gelu(blk(b))
            loss = loss + F.l1_loss(a, b)
        return loss / len(self.blocks)
