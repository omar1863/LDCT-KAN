r"""Interpretability for a reconstruction network.

Saliency methods designed for classifiers (Grad-CAM over a class logit) do not transfer
to dense reconstruction: there is no logit, and the "decision" is 65 536 simultaneous
regressions.  The methods here are the ones that answer meaningful questions about *this*
architecture:

1. **Learned univariate functions.**  A KAN's edge functions are its parameters, so they
   can simply be plotted.  This is the interpretability property the review names as a
   motivation for KANs, and it is the only claim in this study that a competing CNN
   cannot make at all.
2. **Stage decomposition.**  An unrolled network is an optimisation trajectory, so the
   contribution of the physics step and of the learned prior can be separated *per
   stage*: how much of the final image came from data consistency and how much from the
   regulariser.  A model whose prior does all the work is a denoiser wearing a physics
   costume, and this measurement exposes that.
3. **Measurement saliency.**  The gradient of a region of interest with respect to the
   *sinogram* shows which detector readings the reconstruction of that ROI depends on --
   the reconstruction-domain analogue of an attribution map, and physically checkable
   against the ray geometry.
4. **Occlusion sensitivity** in both domains, as a gradient-free cross-check.

Case selection follows the protocol's requirement that unfavourable cases be shown: the
regression analogue of the TP/TN/FP/FN quadrants is (best, worst, high-confidence error,
low-confidence success), and :func:`select_cases` returns all four.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# 1. learned univariate functions
# --------------------------------------------------------------------------------------
@torch.no_grad()
def collect_spline_curves(
    model: nn.Module, max_modules: int = 6, curves_per_module: int = 4
) -> List[Dict[str, Any]]:
    """Sample the learned edge/activation functions across the network's depth.

    Returns one record per curve with the module path, the sampled ``x``/``phi(x)`` and a
    *nonlinearity index*: the RMS deviation of ``phi`` from the straight line fitted to
    it, normalised by ``phi``'s own RMS.  Near 0 means the KAN learned an essentially
    affine edge (i.e. the spline capacity was not used there); large values mark the
    layers where the learnable activation actually did something.
    """
    from .models.kan import KANConv2d, SplineActivation2d

    records: List[Dict[str, Any]] = []
    modules = [
        (name, m) for name, m in model.named_modules()
        if isinstance(m, (KANConv2d, SplineActivation2d))
    ]
    if not modules:
        return records
    stride = max(1, len(modules) // max(max_modules, 1))

    for name, module in modules[::stride][:max_modules]:
        if isinstance(module, SplineActivation2d):
            n = min(curves_per_module, module.channels)
            for ch in range(n):
                xs, ys = module.curve(ch)
                records.append(
                    {
                        "module": name, "kind": "activation", "channel": ch,
                        "x": xs.tolist(), "y": ys.tolist(),
                        "nonlinearity": nonlinearity_index(xs, ys),
                    }
                )
        else:
            n = min(curves_per_module, module.out_channels)
            for oc in range(n):
                xs, ys = module.edge_function(oc, 0)
                records.append(
                    {
                        "module": name, "kind": "edge", "out_channel": oc, "in_channel": 0,
                        "x": xs.tolist(), "y": ys.tolist(),
                        "nonlinearity": nonlinearity_index(xs, ys),
                    }
                )
    return records


def nonlinearity_index(x: torch.Tensor, y: torch.Tensor) -> float:
    """RMS residual from the best-fit line, normalised by the RMS of ``y``."""
    x = x.flatten().double()
    y = y.flatten().double()
    n = x.numel()
    if n < 3:
        return 0.0
    xm, ym = x.mean(), y.mean()
    denom = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / denom if float(denom) > 1e-12 else torch.tensor(0.0)
    residual = y - (ym + slope * (x - xm))
    scale = y.std(unbiased=False).clamp_min(1e-12)
    return float((residual.pow(2).mean().sqrt() / scale))


# --------------------------------------------------------------------------------------
# 2. stage decomposition
# --------------------------------------------------------------------------------------
@dataclass
class StageDecomposition:
    """Per-stage contribution of the physics step and the learned prior."""

    stage_outputs: List[torch.Tensor]
    dc_updates: List[torch.Tensor]
    prox_updates: List[torch.Tensor]
    dc_norms: List[float]
    prox_norms: List[float]
    step_sizes: List[float]
    gates: List[float]

    def physics_share(self) -> List[float]:
        """Fraction of each stage's update that came from data consistency."""
        return [
            d / max(d + p, 1e-12) for d, p in zip(self.dc_norms, self.prox_norms)
        ]


@torch.no_grad()
def decompose_stages(
    model: nn.Module, sino: torch.Tensor, counts: torch.Tensor
) -> Optional[StageDecomposition]:
    """Re-run an unrolled model stage by stage, recording both update terms.

    Returns ``None`` for models that are not unrolled (image-domain baselines), so
    callers can skip them without special-casing every architecture.
    """
    if not hasattr(model, "prox_blocks") or not hasattr(model, "data_consistency"):
        return None

    model.eval()
    weights = counts.clamp_min(1.0)
    weights = weights / weights.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)

    if getattr(model, "sino_net", None) is not None:
        log_w = torch.log(counts.clamp_min(1.0)) / 10.0
        refined = model.sino_net(sino, log_w)
        gate = torch.sigmoid(model.sino_gate)
        sino_used = gate * refined + (1.0 - gate) * sino
    else:
        sino_used = sino

    n = int(model.geom_cfg.image_size)
    mu0 = model.projector.fbp(sino_used, n, n)
    x = ((mu0 - model.hu_b) / model.hu_a).clamp(-0.5, 1.5)
    prior = x.clone()
    mem = x.new_zeros((x.shape[0], model.memory_channels, x.shape[-2], x.shape[-1]))

    steps = F.softplus(model.step_raw)
    gates = torch.sigmoid(model.stage_gate)
    outs, dcs, proxes, dnorms, pnorms = [], [], [], [], []

    for t in range(model.n_stages):
        before = x
        if model.cfg.use_data_consistency:
            x = model.data_consistency(x, sino_used, weights, steps[t].expand(x.shape[0]))
        dc_update = x - before
        res, new_mem = model.prox_blocks[t](torch.cat([x, prior, mem], dim=1))
        prox_update = gates[t] * res
        x = x + prox_update
        if new_mem is not None:
            mem = new_mem

        outs.append(x.clone())
        dcs.append(dc_update)
        proxes.append(prox_update)
        dnorms.append(float(dc_update.abs().mean()))
        pnorms.append(float(prox_update.abs().mean()))

    return StageDecomposition(
        stage_outputs=outs, dc_updates=dcs, prox_updates=proxes,
        dc_norms=dnorms, prox_norms=pnorms,
        step_sizes=steps.detach().cpu().tolist(),
        gates=gates.detach().cpu().tolist(),
    )


# --------------------------------------------------------------------------------------
# 3. measurement saliency
# --------------------------------------------------------------------------------------
def sinogram_saliency(
    model: nn.Module,
    sino: torch.Tensor,
    counts: torch.Tensor,
    roi_mask: torch.Tensor,
) -> torch.Tensor:
    r"""``|d mean(x_hat[ROI]) / d y|`` -- which measurements drive a region's reconstruction.

    Physically checkable: for a linear reconstruction the saliency must concentrate on the
    sinusoidal trace :math:`u=\;` (the ROI's position projected through the geometry), so
    a saliency map that ignores the trace indicates the network has stopped using the
    measurement for that region.
    """
    model.eval()
    sino = sino.detach().clone().requires_grad_(True)
    out = model(sino, counts)
    mask = roi_mask.to(out["output"].dtype)
    score = (out["output"] * mask).sum() / mask.sum().clamp_min(1.0)
    (grad,) = torch.autograd.grad(score, sino)
    return grad.abs().detach()


@torch.no_grad()
def occlusion_sensitivity(
    model: nn.Module,
    sino: torch.Tensor,
    counts: torch.Tensor,
    reference: torch.Tensor,
    patch_views: int = 32,
    patch_bins: int = 32,
    fill: str = "mean",
) -> torch.Tensor:
    """Gradient-free sensitivity: blank sinogram tiles and measure the output change.

    Returns a coarse ``(n_view_tiles, n_bin_tiles)`` map of mean absolute reconstruction
    change.  ``fill="mean"`` replaces a tile by its own mean, which removes the local
    information without introducing an impulse that the ramp filter would smear across
    the whole image.
    """
    model.eval()
    base = model(sino, counts)["output"].float()
    a, s = sino.shape[-2], sino.shape[-1]
    n_v = max(1, a // patch_views)
    n_b = max(1, s // patch_bins)
    out = torch.zeros(n_v, n_b, device=sino.device)

    for i in range(n_v):
        for j in range(n_b):
            v0, v1 = i * patch_views, min((i + 1) * patch_views, a)
            b0, b1 = j * patch_bins, min((j + 1) * patch_bins, s)
            perturbed = sino.clone()
            tile = perturbed[:, :, v0:v1, b0:b1]
            perturbed[:, :, v0:v1, b0:b1] = (
                tile.mean() if fill == "mean" else torch.zeros_like(tile)
            )
            pred = model(perturbed, counts)["output"].float()
            out[i, j] = (pred - base).abs().mean()
    return out


# --------------------------------------------------------------------------------------
# 4. case selection
# --------------------------------------------------------------------------------------
@dataclass
class CaseSelection:
    """Indices of the cases to display, covering favourable *and* unfavourable ones."""

    best: List[int] = field(default_factory=list)
    worst: List[int] = field(default_factory=list)
    confident_errors: List[int] = field(default_factory=list)
    uncertain_successes: List[int] = field(default_factory=list)
    median: List[int] = field(default_factory=list)

    def all_indices(self) -> List[int]:
        seen: List[int] = []
        for group in (self.best, self.median, self.worst,
                      self.confident_errors, self.uncertain_successes):
            for i in group:
                if i not in seen:
                    seen.append(i)
        return seen


def select_cases(
    quality: Sequence[float],
    uncertainty: Optional[Sequence[float]] = None,
    k: int = 3,
    higher_is_better: bool = True,
) -> CaseSelection:
    """Pick display cases spanning the full performance range.

    ``confident_errors`` (low predicted uncertainty, poor quality) is the clinically
    dangerous quadrant and the reason this function exists: a figure showing only the
    best cases would hide exactly the failures a reader needs to see.
    """
    q = torch.tensor([float(v) for v in quality], dtype=torch.float64)
    if q.numel() == 0:
        return CaseSelection()
    order = q.argsort(descending=higher_is_better)
    k = max(1, min(k, q.numel()))
    mid = q.numel() // 2
    sel = CaseSelection(
        best=order[:k].tolist(),
        worst=order[-k:].tolist(),
        median=order[max(mid - k // 2, 0): max(mid - k // 2, 0) + k].tolist(),
    )

    if uncertainty is not None and len(uncertainty) == q.numel():
        u = torch.tensor([float(v) for v in uncertainty], dtype=torch.float64)
        qz = _zscore(q if higher_is_better else -q)
        uz = _zscore(u)
        # low uncertainty but poor quality -> over-confident failure
        sel.confident_errors = (-qz - uz).argsort(descending=True)[:k].tolist()
        # high uncertainty but good quality -> unnecessarily hedged success
        sel.uncertain_successes = (qz + uz).argsort(descending=True)[:k].tolist()
    return sel


def _zscore(x: torch.Tensor) -> torch.Tensor:
    sd = x.std(unbiased=False).clamp_min(1e-12)
    return (x - x.mean()) / sd
