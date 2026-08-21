r"""Uncertainty estimation and calibration for dense reconstruction.

The review found predictive uncertainty in exactly one of 135 studies and *calibration*
of that uncertainty in none.  This module supplies the decomposition and the calibration
assessment that gap requires.

Decomposition
-------------
For a per-pixel Gaussian predictive model the total variance splits as

.. math::

   \underbrace{\operatorname{Var}[\hat{x}]}_{\text{total}}
   = \underbrace{\mathbb{E}_{\theta}\bigl[\sigma^2_{\theta}(u)\bigr]}_{\text{aleatoric}}
   + \underbrace{\operatorname{Var}_{\theta}\bigl[\mu_{\theta}(u)\bigr]}_{\text{epistemic}},

where the aleatoric part comes from the heteroscedastic head (measurement noise, which
at a fixed dose is irreducible) and the epistemic part from variation over models
:math:`\theta` -- MC dropout, a sequentially trained deep ensemble, or test-time
augmentation.  The split is clinically meaningful: aleatoric uncertainty says *acquire
more dose*, epistemic uncertainty says *this anatomy is unlike the training data*.

Calibration
-----------
Classification calibration tools (Brier, reliability diagrams) do not apply to a
regression output, so this module uses the regression analogues: interval coverage
(PICP) against nominal level, interval width (MPIW), a quantile-calibration curve and
its area (the regression ECE), Gaussian NLL, and the sparsification error / AUSE, which
measures whether ranking pixels by predicted uncertainty actually removes error faster
than a random ranking.  Recalibration is a single variance-scaling factor fitted **on
the validation set only** -- the regression counterpart of temperature scaling.

Single-GPU constraint: ensemble members are trained and evaluated **sequentially**, one
resident on the device at a time (see :func:`sequential_ensemble_predict`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .data.transforms import TTA_OPS, tta_forward, tta_inverse


# --------------------------------------------------------------------------------------
@dataclass
class UncertaintyResult:
    """Mean prediction plus the variance decomposition, all ``(B,1,H,W)``."""

    mean: torch.Tensor
    aleatoric_var: torch.Tensor
    epistemic_var: torch.Tensor
    method: str

    @property
    def total_var(self) -> torch.Tensor:
        return self.aleatoric_var + self.epistemic_var

    @property
    def sigma(self) -> torch.Tensor:
        return self.total_var.clamp_min(1e-12).sqrt()


# --------------------------------------------------------------------------------------
# predictive distributions
# --------------------------------------------------------------------------------------
@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    sino: torch.Tensor,
    counts: torch.Tensor,
    n_samples: int = 16,
    seed: int = 0,
) -> UncertaintyResult:
    """Monte-Carlo dropout: keep dropout stochastic at inference, average the samples.

    Only ``Dropout`` layers are re-enabled; normalisation layers stay in eval mode, so
    the running statistics that the network was validated with are preserved.
    """
    was_training = model.training
    model.eval()
    enable = getattr(model, "enable_mc_dropout", None)
    if callable(enable):
        enable()
    else:
        for module in model.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                module.train()

    torch.manual_seed(int(seed))
    means: List[torch.Tensor] = []
    alea: List[torch.Tensor] = []
    for _ in range(max(1, int(n_samples))):
        out = model(sino, counts)
        means.append(out["output"].float())
        log_var = out.get("log_var")
        alea.append(
            torch.exp(log_var.float()) if isinstance(log_var, torch.Tensor)
            else torch.zeros_like(means[-1])
        )

    stack = torch.stack(means)
    model.train(was_training)
    if not was_training:
        model.eval()
    return UncertaintyResult(
        mean=stack.mean(dim=0),
        aleatoric_var=torch.stack(alea).mean(dim=0),
        epistemic_var=stack.var(dim=0, unbiased=False),
        method=f"mc_dropout_{n_samples}",
    )


@torch.no_grad()
def tta_predict(
    model: nn.Module,
    sino: torch.Tensor,
    counts: torch.Tensor,
    ops: Sequence[str] = TTA_OPS,
) -> UncertaintyResult:
    """Test-time augmentation in the *image* domain.

    The transforms are applied to the reconstruction, not to the sinogram: rotating a
    sinogram is not a rotation of the object under a fan-beam geometry, so image-domain
    TTA is the only variant that stays physically meaningful here.
    """
    model.eval()
    base = model(sino, counts)
    x0 = base["output"].float()
    log_var = base.get("log_var")
    alea = (
        torch.exp(log_var.float()) if isinstance(log_var, torch.Tensor)
        else torch.zeros_like(x0)
    )

    variants = [x0]
    for op in ops:
        if op == "identity":
            continue
        variants.append(tta_inverse(tta_forward(x0, op), op))
    stack = torch.stack(variants)
    return UncertaintyResult(
        mean=stack.mean(dim=0),
        aleatoric_var=alea,
        epistemic_var=stack.var(dim=0, unbiased=False),
        method=f"tta_{len(variants)}",
    )


@torch.no_grad()
def sequential_ensemble_predict(
    build_and_load: Callable[[int], nn.Module],
    sino: torch.Tensor,
    counts: torch.Tensor,
    n_members: int,
    release_fn: Optional[Callable[[nn.Module], None]] = None,
) -> UncertaintyResult:
    """Deep-ensemble prediction with **one member resident at a time**.

    ``build_and_load(i)`` must construct member *i* and load its weights.  Each member is
    evaluated and then released before the next is built, so peak VRAM is that of a
    single model regardless of ensemble size -- the single-GPU requirement.
    """
    means: List[torch.Tensor] = []
    alea: List[torch.Tensor] = []
    for i in range(max(1, int(n_members))):
        member = build_and_load(i)
        member.eval()
        out = member(sino, counts)
        means.append(out["output"].float().cpu())
        log_var = out.get("log_var")
        alea.append(
            torch.exp(log_var.float()).cpu() if isinstance(log_var, torch.Tensor)
            else torch.zeros_like(means[-1])
        )
        if release_fn is not None:
            release_fn(member)
        else:
            del member
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    stack = torch.stack(means)
    return UncertaintyResult(
        mean=stack.mean(dim=0).to(sino.device),
        aleatoric_var=torch.stack(alea).mean(dim=0).to(sino.device),
        epistemic_var=stack.var(dim=0, unbiased=False).to(sino.device),
        method=f"deep_ensemble_{n_members}",
    )


# --------------------------------------------------------------------------------------
# calibration metrics
# --------------------------------------------------------------------------------------
def gaussian_nll(error: torch.Tensor, sigma: torch.Tensor) -> float:
    """Mean Gaussian negative log-likelihood in nats per pixel."""
    var = sigma.clamp_min(1e-12) ** 2
    return float((0.5 * (torch.log(2 * math.pi * var) + error ** 2 / var)).mean())


def interval_coverage(
    error: torch.Tensor, sigma: torch.Tensor, nominal: float
) -> Tuple[float, float]:
    """``(empirical coverage, mean interval width)`` for a central Gaussian interval."""
    z = _norm_ppf(0.5 + nominal / 2.0)
    half = z * sigma
    covered = (error.abs() <= half).to(torch.float32).mean()
    return float(covered), float((2 * half).mean())


def calibration_curve(
    error: torch.Tensor,
    sigma: torch.Tensor,
    levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
) -> Dict[str, List[float]]:
    """Empirical vs nominal coverage across confidence levels (the reliability diagram)."""
    nominal, empirical, widths = [], [], []
    for level in levels:
        cov, width = interval_coverage(error, sigma, level)
        nominal.append(float(level))
        empirical.append(cov)
        widths.append(width)
    return {"nominal": nominal, "empirical": empirical, "width": widths}


def regression_ece(curve: Dict[str, List[float]]) -> float:
    """Mean absolute deviation between empirical and nominal coverage.

    The regression counterpart of the expected calibration error; 0 is perfect.
    """
    pairs = zip(curve["nominal"], curve["empirical"])
    diffs = [abs(e - n) for n, e in pairs]
    return float(sum(diffs) / max(len(diffs), 1))


def uncertainty_error_correlation(error: torch.Tensor, sigma: torch.Tensor) -> float:
    """Spearman correlation between predicted sigma and realised absolute error.

    A calibrated *ranking* is what makes uncertainty clinically usable ("flag the slices
    the model is least sure about"), and it is a weaker, more robust requirement than
    exact interval calibration.
    """
    a = _rank(error.abs().flatten().float())
    b = _rank(sigma.flatten().float())
    a = a - a.mean()
    b = b - b.mean()
    den = (a.norm() * b.norm()).clamp_min(1e-12)
    return float((a * b).sum() / den)


def sparsification_error(
    error: torch.Tensor, sigma: torch.Tensor, n_steps: int = 20
) -> Dict[str, Any]:
    """Sparsification curves and AUSE.

    Removing pixels in order of *predicted* uncertainty should reduce the remaining error
    as fast as removing them in order of *true* error (the oracle).  The area between the
    two curves (AUSE) is the standard scalar summary; smaller is better and 0 is oracle.
    """
    err = error.abs().flatten().float()
    unc = sigma.flatten().float()
    n = err.numel()
    if n == 0:
        return {"fractions": [], "predicted": [], "oracle": [], "random": [], "ause": float("nan")}

    order_unc = unc.argsort(descending=True)
    order_err = err.argsort(descending=True)
    err_by_unc = err[order_unc]
    err_by_err = err[order_err]
    base = max(float(err.mean()), 1e-12)

    fractions, pred_curve, oracle_curve = [], [], []
    for i in range(n_steps + 1):
        frac = i / n_steps
        keep = max(1, int(round((1.0 - frac) * n)))
        fractions.append(frac)
        pred_curve.append(float(err_by_unc[-keep:].mean()) / base)
        oracle_curve.append(float(err_by_err[-keep:].mean()) / base)

    ause = sum(p - o for p, o in zip(pred_curve, oracle_curve)) / max(len(fractions), 1)
    return {
        "fractions": fractions,
        "predicted": pred_curve,
        "oracle": oracle_curve,
        "random": [1.0] * len(fractions),
        "ause": float(ause),
    }


# --------------------------------------------------------------------------------------
# recalibration
# --------------------------------------------------------------------------------------
@dataclass
class VarianceScaler:
    """Single-parameter variance recalibration (temperature scaling for regression).

    Fits :math:`s` minimising the Gaussian NLL of :math:`\\mathcal{N}(\\mu, (s\\sigma)^2)`.
    The closed-form minimiser is :math:`s^2=\\mathbb{E}[e^2/\\sigma^2]`, so no iterative
    optimisation is needed and the fit cannot fail to converge.

    **Fitted on validation data only.**  Fitting it on test data would be circular and is
    exactly the kind of subtle leak the protocol forbids.
    """

    scale: float = 1.0
    fitted_on: str = "unfitted"

    def fit(self, error: torch.Tensor, sigma: torch.Tensor, tag: str = "val") -> "VarianceScaler":
        var = sigma.clamp_min(1e-12) ** 2
        self.scale = float(torch.sqrt((error ** 2 / var).mean()).clamp(1e-3, 1e3))
        self.fitted_on = tag
        return self

    def apply(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma * self.scale

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_calibration(
    error: torch.Tensor,
    sigma: torch.Tensor,
    scaler: Optional[VarianceScaler] = None,
    levels: Sequence[float] = (0.5, 0.8, 0.9, 0.95, 0.99),
) -> Dict[str, Any]:
    """Full calibration report for one model, before and after variance scaling."""
    raw_curve = calibration_curve(error, sigma)
    report: Dict[str, Any] = {
        "nll": gaussian_nll(error, sigma),
        "ece": regression_ece(raw_curve),
        "spearman_sigma_error": uncertainty_error_correlation(error, sigma),
        "ause": sparsification_error(error, sigma)["ause"],
        "curve": raw_curve,
        "coverage": {},
    }
    for level in levels:
        cov, width = interval_coverage(error, sigma, level)
        report["coverage"][f"picp@{level:g}"] = cov
        report["coverage"][f"mpiw@{level:g}"] = width

    if scaler is not None:
        scaled = scaler.apply(sigma)
        curve = calibration_curve(error, scaled)
        report["recalibrated"] = {
            "scale": scaler.scale,
            "fitted_on": scaler.fitted_on,
            "nll": gaussian_nll(error, scaled),
            "ece": regression_ece(curve),
            "curve": curve,
            "coverage": {
                f"picp@{lv:g}": interval_coverage(error, scaled, lv)[0] for lv in levels
            },
        }
    return report


# --------------------------------------------------------------------------------------
def _rank(x: torch.Tensor) -> torch.Tensor:
    order = x.argsort()
    ranks = torch.empty_like(x)
    ranks[order] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return ranks


def _norm_ppf(p: float) -> float:
    from .stats import _norm_ppf as ppf

    return ppf(p)
