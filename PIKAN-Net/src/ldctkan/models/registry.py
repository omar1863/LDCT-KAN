"""Model factory: one entry point that builds any model in the comparison.

The registry is what guarantees *fair comparison*: every model is constructed from the
same :class:`~ldctkan.config.ExperimentConfig`, receives the same projector instance and
the same HU normalisation, and exposes the identical forward signature

    ``model(sino_low, counts, x_init) -> {"output", "stages", "log_var", ...}``

so the training engine, the evaluator and the complexity profiler treat them
interchangeably and no method can accidentally receive privileged inputs.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from ..config import ExperimentConfig, ModelConfig
from ..physics.radon import CTProjector
from .baselines import (
    CTFormer,
    DnCNN,
    EDCNN,
    FBPBaseline,
    ImageDomainWrapper,
    PatchCritic,
    REDCNN,
    SARTTV,
    UNet,
    WGANGenerator,
)
from .proposed import PIKANNet

#: Registry names that pin a proximal operator regardless of the configuration.
#: ``pikan`` is deliberately absent: it takes its operator from ``model.prox_type`` so the
#: ablation grid can switch it.
PROX_BY_NAME: Dict[str, str] = {
    "unrolled_cnn": "cnn",
    "unrolled_cnn_matched": "cnn",
    "unrolled_mlp": "mlp",
}

#: Models that need no gradient-based training.
UNTRAINED_MODELS = ("fbp", "sart_tv")

#: Models trained with an adversarial objective.
ADVERSARIAL_MODELS = ("wganvgg",)

#: Human-readable names used in every publication table/figure.
DISPLAY_NAMES: Dict[str, str] = {
    "fbp": "FBP",
    "sart_tv": "SART-TV",
    "dncnn": "DnCNN",
    "redcnn": "RED-CNN",
    "unet": "U-Net",
    "edcnn": "EDCNN",
    "ctformer": "CTformer (hybrid)",
    "wganvgg": "WGAN-VGG (dual critic)",
    "unrolled_mlp": "Unrolled-MLP (matched physics)",
    "unrolled_cnn": "Unrolled-CNN (matched physics)",
    "unrolled_cnn_matched": "Unrolled-CNN (parameter-matched)",
    "pikan": "PIKAN-Net (proposed)",
}

#: Provenance of every baseline in the attached systematic review.
BASELINE_PROVENANCE: Dict[str, str] = {
    "fbp": "Analytic reference reported by every reviewed study",
    "sart_tv": "Classical iterative arm (PWLS-TV / SART+TV in the review)",
    "dncnn": "Residual CNN denoiser for ultra-low-dose CT and cross-dose transfer",
    "redcnn": "Most frequently reproduced LDCT baseline in the review",
    "unet": "Second most common architecture family in the review",
    "edcnn": "Edge-enhanced dense CNN; detail-preservation-oriented CNN",
    "ctformer": "CNN-Transformer hybrid class (HybridFormer/CTformer)",
    "wganvgg": "Adversarial arm (WGAN-VGG / DU-GAN)",
    "unrolled_mlp": "Operator control: MLP proximal operator, identical physics",
    "unrolled_cnn": "Operator control: CNN proximal operator, identical physics",
    "unrolled_cnn_matched": (
        "Operator control at an equal parameter budget: the CNN prox is widened until "
        "its parameter count matches PIKAN-Net, so a win cannot be attributed to capacity"
    ),
    "pikan": "Proposed: KAN proximal operator inside the unrolled physics model",
}


def build_model(
    name: str,
    cfg: ExperimentConfig,
    projector: Optional[CTProjector] = None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate one model by registry name.

    Parameters
    ----------
    name
        Key of :data:`DISPLAY_NAMES`.
    cfg
        Full experiment configuration (geometry, noise and model blocks are used).
    projector
        Shared forward operator; built on demand when omitted.
    device
        Target device.
    """
    key = name.lower()
    proj = projector if projector is not None else CTProjector(cfg.geometry, device)
    nz = cfg.noise

    if key == "fbp":
        model: nn.Module = FBPBaseline(proj, nz)
    elif key == "sart_tv":
        model = SARTTV(proj, nz, n_iter=30, relax=0.5, tv_weight=0.002, tv_steps=3)
    elif key == "dncnn":
        model = ImageDomainWrapper(DnCNN(depth=17, channels=64), proj, nz, residual=True)
    elif key == "redcnn":
        model = ImageDomainWrapper(REDCNN(channels=96, kernel=5), proj, nz, residual=True)
    elif key == "unet":
        model = ImageDomainWrapper(UNet(base=48, depth=4), proj, nz, residual=True)
    elif key == "edcnn":
        model = ImageDomainWrapper(EDCNN(channels=32, depth=8), proj, nz, residual=True)
    elif key == "ctformer":
        model = ImageDomainWrapper(
            CTFormer(dim=48, depth=6, heads=4, window=8), proj, nz, residual=True
        )
    elif key == "wganvgg":
        model = ImageDomainWrapper(
            WGANGenerator(channels=32, depth=8), proj, nz, residual=True
        )
    elif key in ("pikan", "unrolled_cnn", "unrolled_mlp", "unrolled_cnn_matched"):
        # The `unrolled_*` names exist precisely to pin a proximal operator, so they
        # override the configuration.  `pikan` must do the opposite and *respect* it:
        # the ablation grid switches the operator through `model.prox_type`, and forcing
        # "kan" here would make A1_prox_cnn and A2_prox_mlp silently rebuild the proposed
        # model -- an ablation that reports the proposed model's own numbers as its
        # control.
        prox = PROX_BY_NAME.get(key) or (cfg.model.prox_type or "kan")
        base = cfg.model.base_channels
        if key == "unrolled_cnn_matched":
            base = matched_base_channels(cfg, "cnn", reference_prox="kan")
        mcfg = ModelConfig(
            **{**cfg.model.__dict__, "name": key, "prox_type": prox, "base_channels": base}
        )
        model = PIKANNet(mcfg, cfg.geometry, nz, projector=proj)
    else:
        raise KeyError(
            f"unknown model {name!r}; available: {sorted(DISPLAY_NAMES)}"
        )

    return model.to(device)


def matched_base_channels(
    cfg: ExperimentConfig, prox_type: str, step: int = 2, max_width: int = 512,
    reference_prox: Optional[str] = None,
) -> int:
    """Width at which ``prox_type`` best matches PIKAN-Net's total parameter count.

    A KAN edge carries ``G + k`` spline coefficients where a convolution carries one, so
    a same-width CNN control is also a *smaller* model.  Reporting only that control
    would leave the obvious reviewer objection -- "the KAN simply has more parameters" --
    unanswered.  This helper widens the control until the total budgets match as closely
    as the width grid allows, so the ablation reports both an equal-topology and an
    equal-parameter comparison.

    The scan builds parameter tensors only (no forward pass, no projector rebuild), so it
    costs a few hundred milliseconds and no GPU memory.  ``reference_prox`` pins what is
    being matched *against* -- "kan" for the parameter-matched control -- so the target
    does not drift when the caller's config carries an ablation override.
    """
    reference = reference_prox or cfg.model.prox_type
    target = _model_parameter_count(cfg, reference, cfg.model.base_channels)
    best, best_gap = cfg.model.base_channels, float("inf")
    width = max(4, int(cfg.model.base_channels))
    while width <= max_width:
        count = _model_parameter_count(cfg, prox_type, width)
        gap = abs(count - target) / max(target, 1)
        if gap < best_gap:
            best, best_gap = width, gap
        if count >= target:
            break
        width += step
    return best


def _model_parameter_count(cfg: ExperimentConfig, prox_type: str, width: int) -> int:
    """Total parameters of a PIKAN-Net body with the given prox operator and width."""
    mcfg = ModelConfig(
        **{**cfg.model.__dict__, "prox_type": prox_type, "base_channels": int(width)}
    )
    stub = _GeometryStub(cfg.geometry)
    model = PIKANNet(mcfg, cfg.geometry, cfg.noise, projector=stub)  # type: ignore[arg-type]
    n = sum(p.numel() for p in model.parameters())
    del model
    return n


class _GeometryStub(nn.Module):
    """Projector stand-in used only for parameter counting (allocates no ray tables)."""

    def __init__(self, geom) -> None:
        super().__init__()
        self.image_size = int(geom.image_size)
        self.n_angles = int(geom.n_angles)
        self.n_detectors = int(geom.n_detectors)


def build_critic(cfg: ExperimentConfig, device: torch.device | str = "cpu") -> nn.Module:
    """Critic for the adversarial baseline (dual image/gradient branches, DU-GAN style)."""
    return PatchCritic(channels=64, depth=4, dual=True).to(device)


def build_ablation_variant(
    variant: str, cfg: ExperimentConfig, projector: Optional[CTProjector] = None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build one row of the ablation grid defined in :mod:`ldctkan.pipeline`."""
    from ..pipeline import ABLATION_GRID  # local import avoids a circular dependency

    if variant not in ABLATION_GRID:
        raise KeyError(f"unknown ablation variant {variant!r}")
    overrides = ABLATION_GRID[variant]["overrides"]
    mcfg = ModelConfig(**{**cfg.model.__dict__, **overrides, "name": variant})
    proj = projector if projector is not None else CTProjector(cfg.geometry, device)
    return PIKANNet(mcfg, cfg.geometry, cfg.noise, projector=proj).to(device)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Total (or trainable) parameter count."""
    return sum(
        p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only)
    )
