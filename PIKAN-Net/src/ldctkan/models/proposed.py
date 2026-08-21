r"""PIKAN-Net -- Physics-Informed Kolmogorov--Arnold Unrolled Network for LDCT.

Formulation
-----------
Low-dose CT reconstruction is the ill-posed inverse problem

.. math::

   \\hat{x} = \\arg\\min_{x}\; \\tfrac12\\lVert Ax-y\\rVert^2_{W} + \\gamma R(x),

with :math:`A` the CT forward operator, :math:`y` the measured line integrals and
:math:`W=\\mathrm{diag}(I)` the photon-statistics weights.  Proximal gradient descent
alternates a *physics* step and a *regularisation* step,

.. math::

   x^{(t+\\frac12)} &= x^{(t)} - \\lambda_t\\,\\alpha\\,A^{\\top}W\\bigl(A\\mu(x^{(t)})-\\hat{y}\\bigr), \\\\
   x^{(t+1)}        &= \\mathrm{prox}_{\\lambda_t\\gamma R}\\bigl(x^{(t+\\frac12)}\\bigr),

and *unrolling* :math:`T` such iterations into a network makes the proximal operator
learnable.  PIKAN-Net instantiates that scheme with three document-driven choices:

1. **the proximal operator is a KAN** -- learnable univariate spline functions replace
   fixed activations, the exact comparison the review identifies as never having been
   run in the LDCT literature;
2. **the data-consistency layer is a true matched-adjoint physics step** with a
   learnable, Lipschitz-normalised step size, not a loss-level penalty;
3. **a sinogram-domain restoration branch** conditions on the photon statistics, giving
   the dual-domain design the review recommends for cross-scanner generalisation.

A heteroscedastic head emits :math:`\\log\\sigma^2` per pixel, which -- combined with
MC-dropout over the proximal blocks -- yields the calibrated aleatoric/epistemic
decomposition that the review found present in only one of 135 studies.

Every one of these components can be switched off from the configuration, which defines
the ablation grid in :mod:`ldctkan.pipeline`.

Complexity
----------
For :math:`T` stages, image :math:`n\\times n`, :math:`A` views, :math:`S` bins,
:math:`N_t` ray samples, prox width :math:`C`, spline size :math:`M=G+k`:

* physics per stage  :math:`O(A S N_t)` time, :math:`O(A_c S N_t)` memory
* prox per stage     :math:`\\approx O(n^2 C^2)` MACs, of which the KAN levels contribute
  an :math:`(M+1)\\times` factor on :math:`\\tfrac14 n^2` and :math:`\\tfrac1{16}n^2` maps
* total              :math:`O\\!\\bigl(T(ASN_t + n^2C^2)\\bigr)`

With activation checkpointing enabled the stage activations cost :math:`O(1)` in
:math:`T` rather than :math:`O(T)`, at the price of one extra forward per stage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..config import GeometryConfig, ModelConfig, NoiseConfig
from ..physics.radon import CTProjector
from .blocks import ProxBlock, SinogramRestorer, near_zero_init_


class PIKANNet(nn.Module):
    """The proposed reconstruction network.

    Parameters
    ----------
    model_cfg, geom_cfg, noise_cfg
        Configuration blocks.
    projector
        Optionally share an already-built projector (saves geometry memory when several
        models are benchmarked in the same process).

    Forward inputs
    --------------
    ``sino_low`` ``(B,1,A,S)``  measured low-dose line integrals
    ``counts``   ``(B,1,A,S)``  post-detection photon counts (PWLS weights)
    ``x_init``   ``(B,1,H,W)``  optional warm start; defaults to FBP of ``sino_low``

    Forward output
    --------------
    ``dict`` with ``output`` ``(B,1,H,W)`` normalised-HU reconstruction, the list of
    per-stage outputs ``stages`` (deep supervision), ``log_var`` (or ``None``),
    ``sino_refined`` and the learned step sizes ``lambdas``.
    """

    def __init__(
        self,
        model_cfg: ModelConfig,
        geom_cfg: GeometryConfig,
        noise_cfg: NoiseConfig,
        projector: Optional[CTProjector] = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg
        self.geom_cfg = geom_cfg
        self.noise_cfg = noise_cfg
        self.projector = projector if projector is not None else CTProjector(geom_cfg)

        # Affine map normalised-HU -> linear attenuation:  mu = a * x + b
        a = noise_cfg.mu_water * (noise_cfg.hu_max - noise_cfg.hu_min) / 1000.0
        b = noise_cfg.mu_water * (1.0 + noise_cfg.hu_min / 1000.0)
        self.register_buffer("hu_a", torch.tensor(float(a)), persistent=False)
        self.register_buffer("hu_b", torch.tensor(float(b)), persistent=False)
        self.register_buffer("lipschitz", torch.tensor(0.0), persistent=True)

        T = int(model_cfg.n_stages)
        self.n_stages = T
        self.memory_channels = max(4, model_cfg.base_channels // 4)

        # ---- sinogram branch ---------------------------------------------------------
        self.sino_net: Optional[SinogramRestorer] = None
        if model_cfg.use_sinogram_branch:
            self.sino_net = SinogramRestorer(
                channels=max(16, model_cfg.base_channels // 2),
                depth=4,
                norm=model_cfg.norm,
                use_kan_activation=(model_cfg.prox_type == "kan"),
                grid_size=model_cfg.kan_grid_size,
                spline_order=model_cfg.kan_spline_order,
                grid_range=tuple(model_cfg.kan_grid_range),
            )
            self.sino_gate = nn.Parameter(torch.tensor(0.0))  # sigmoid -> 0.5 mix at init

        # ---- unrolled stages ---------------------------------------------------------
        # prox input = [current image, FBP prior, stage memory]
        in_ch = 2 + self.memory_channels
        prox_kwargs = dict(
            in_channels=in_ch,
            base_channels=model_cfg.base_channels,
            prox_type=model_cfg.prox_type,
            norm=model_cfg.norm,
            dropout=model_cfg.dropout,
            grid_size=model_cfg.kan_grid_size,
            spline_order=model_cfg.kan_spline_order,
            grid_range=tuple(model_cfg.kan_grid_range),
            out_channels=1,
            memory_channels=self.memory_channels,
        )
        if model_cfg.share_stage_weights:
            shared = ProxBlock(**prox_kwargs)
            self.prox_blocks = nn.ModuleList([shared] * T)
            self._shared_prox = shared
        else:
            self.prox_blocks = nn.ModuleList([ProxBlock(**prox_kwargs) for _ in range(T)])
            self._shared_prox = None

        # softplus(raw) == 1 at raw = log(e-1); a stable, well-scaled starting step
        self.step_raw = nn.Parameter(torch.full((T,), math.log(math.e - 1.0)))
        self.stage_gate = nn.Parameter(torch.zeros(T))

        # ---- uncertainty head --------------------------------------------------------
        self.unc_head: Optional[nn.Module] = None
        if model_cfg.use_uncertainty:
            c = model_cfg.base_channels
            self.unc_head = nn.Sequential(
                nn.Conv2d(2 + self.memory_channels, c, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(c, c, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(c, 1, 3, padding=1),
            )
            near_zero_init_(self.unc_head[-1])
            nn.init.constant_(self.unc_head[-1].bias, -6.0)  # sigma ~ 0.05 at init

    # ---------------------------------------------------------------------------------
    # physics helpers
    # ---------------------------------------------------------------------------------
    def _ensure_lipschitz(self, device: torch.device) -> float:
        """Estimate and cache :math:`\\sigma_{\\max}(A)` (power iteration, one-time)."""
        if float(self.lipschitz) <= 0.0:
            with torch.no_grad():
                sigma = self.projector.power_method_lipschitz(n_iter=12)
            self.lipschitz.fill_(max(sigma, 1e-6))
        return float(self.lipschitz)

    def data_consistency(
        self,
        x: torch.Tensor,
        sino: torch.Tensor,
        weights: torch.Tensor,
        step: torch.Tensor,
    ) -> torch.Tensor:
        """One Lipschitz-normalised weighted-least-squares gradient step.

        :math:`x \\leftarrow x - \\lambda\\,\\dfrac{\\alpha\\,A^{\\top}W(A(\\alpha x+\\beta)-y)}
        {\\alpha^2\\sigma_{\\max}^2}` -- normalising by :math:`\\alpha^2\\sigma_{\\max}^2`
        makes ``softplus(step) <= 1`` a *provably* non-expansive step for the quadratic
        term, so the unrolled iteration cannot diverge for any learned step size in the
        stable range.
        """
        sigma = self._ensure_lipschitz(x.device)
        mu = self.hu_a * x + self.hu_b
        residual = self.projector.project(mu) - sino
        grad = self.projector.backproject(weights * residual, x.shape[-2], x.shape[-1])
        scale = (self.hu_a ** 2) * (sigma ** 2) + 1e-12
        return x - step.view(-1, 1, 1, 1) * (self.hu_a * grad) / scale

    # ---------------------------------------------------------------------------------
    def forward(
        self,
        sino_low: torch.Tensor,
        counts: Optional[torch.Tensor] = None,
        x_init: Optional[torch.Tensor] = None,
        return_stages: bool = True,
    ) -> Dict[str, object]:
        """Run the unrolled reconstruction."""
        b = sino_low.shape[0]
        device = sino_low.device
        if counts is None:
            counts = torch.ones_like(sino_low)
        weights = counts.clamp_min(1.0)
        weights = weights / weights.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)

        # ---- dual-domain sinogram restoration ---------------------------------------
        if self.sino_net is not None:
            log_w = torch.log(counts.clamp_min(1.0)) / 10.0
            refined = self.sino_net(sino_low, log_w)
            gate = torch.sigmoid(self.sino_gate)
            sino_used = gate * refined + (1.0 - gate) * sino_low
        else:
            refined = sino_low
            sino_used = sino_low

        # ---- initialisation ----------------------------------------------------------
        if x_init is None:
            with torch.no_grad():
                mu0 = self.projector.fbp(sino_used.detach(), *self._img_hw())
            x = ((mu0 - self.hu_b) / self.hu_a).clamp(-0.5, 1.5)
        else:
            x = x_init
        prior = x.detach()

        mem = x.new_zeros((b, self.memory_channels, x.shape[-2], x.shape[-1]))
        steps = F.softplus(self.step_raw)
        gates = torch.sigmoid(self.stage_gate)

        stages: List[torch.Tensor] = []
        for t in range(self.n_stages):
            if self.cfg.use_data_consistency:
                step_t = steps[t].expand(b)
                x = self.data_consistency(x, sino_used, weights, step_t)

            block = self.prox_blocks[t]
            inp = torch.cat([x, prior, mem], dim=1)
            if self.cfg.checkpoint_stages and self.training and torch.is_grad_enabled():
                res, new_mem = checkpoint(block, inp, use_reentrant=False)
            else:
                res, new_mem = block(inp)
            x = x + gates[t] * res
            if new_mem is not None:
                mem = new_mem
            if return_stages:
                stages.append(x)

        log_var = None
        if self.unc_head is not None:
            log_var = self.unc_head(torch.cat([x, prior, mem], dim=1)).clamp(-12.0, 4.0)

        return {
            "output": x,
            "stages": stages if return_stages else [x],
            "log_var": log_var,
            "sino_refined": refined,
            "sino_used": sino_used,
            "lambdas": steps.detach(),
            "gates": gates.detach(),
        }

    # ---------------------------------------------------------------------------------
    def _img_hw(self) -> Tuple[int, int]:
        n = int(self.geom_cfg.image_size)
        return n, n

    @torch.no_grad()
    def enable_mc_dropout(self) -> None:
        """Keep dropout stochastic while everything else stays in eval mode."""
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()

    def spline_curves(self, max_curves: int = 8) -> List[Dict[str, object]]:
        """Collect learned univariate functions for the interpretability figure."""
        from .kan import KANConv2d, SplineActivation2d  # local import avoids a cycle

        curves: List[Dict[str, object]] = []
        for name, module in self.named_modules():
            if len(curves) >= max_curves:
                break
            if isinstance(module, SplineActivation2d):
                xs, ys = module.curve(0)
                curves.append({"name": name, "kind": "activation", "x": xs, "y": ys})
            elif isinstance(module, KANConv2d):
                xs, ys = module.edge_function(0, 0)
                curves.append({"name": name, "kind": "edge", "x": xs, "y": ys})
        return curves
