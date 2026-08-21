"""Experiment orchestration: the gap-to-design matrix, the ablation grid and the tiers.

This module is the executable form of the study design.  It states, in one place and in
machine-readable form:

* which evidence from the attached review drives which design decision
  (:data:`GAP_TO_DESIGN`);
* which architectural claims are tested by which ablation (:data:`ABLATION_GRID`);
* which experiments are required for the main claim and which merely support it
  (:data:`EXPERIMENT_TIERS`);
* the sequential single-GPU execution order (:func:`experiment_plan`).

Nothing here trains anything by itself -- :mod:`ldctkan.runner` executes the plan -- so
the design can be inspected, reviewed and cited without running a single epoch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import ExperimentConfig


# --------------------------------------------------------------------------------------
# Gap -> design traceability
# --------------------------------------------------------------------------------------
#: Every row is (evidence, gap, implication, design decision, validating experiment).
#: This table is reproduced verbatim in the notebook and in the manuscript's methods.
GAP_TO_DESIGN: List[Dict[str, str]] = [
    {
        "evidence": (
            "Across 135 screened studies, no work evaluates Kolmogorov-Arnold Networks "
            "in LDCT reconstruction, either standalone or hybridised with CNNs, "
            "Transformers or physics modules."
        ),
        "gap": "Primary gap: the KAN paradigm is entirely untested for this inverse problem.",
        "implication": (
            "It is unknown whether learnable univariate edge functions offer a better "
            "bias-variance trade-off than fixed-kernel convolutions for noise suppression "
            "and detail preservation."
        ),
        "decision": (
            "Make the KAN the *learned proximal operator* of an unrolled reconstruction, "
            "and compare it against CNN and MLP operators under identical physics, "
            "identical data and identical training budget."
        ),
        "experiment": "Ablation A1-A3 (prox operator) + parameter-matched CNN control.",
    },
    {
        "evidence": (
            "Sinogram-domain data fidelity appears in a small minority of works; true "
            "iterative unrolling that links the measurement model to the learned "
            "regulariser is rare, and physics terms are usually lightweight additions."
        ),
        "gap": "Secondary gap: physics is decoupled from the learned prior.",
        "implication": (
            "Image-domain methods generalise poorly across scanners, reconstruction "
            "kernels and dose levels."
        ),
        "decision": (
            "Embed a matched-adjoint, Lipschitz-normalised weighted-least-squares data "
            "consistency layer in every unrolled stage, with a learnable step size."
        ),
        "experiment": "Ablation B (data consistency off) + kernel/dose robustness battery.",
    },
    {
        "evidence": (
            "Dual-domain approaches are documented to help, yet most reviewed methods "
            "operate on the reconstructed image only."
        ),
        "gap": "Secondary gap: the measurement itself is left unrestored.",
        "implication": (
            "Noise that is structured in the projection domain is never addressed where "
            "it is separable."
        ),
        "decision": (
            "Add a photon-statistics-conditioned sinogram restoration branch feeding the "
            "data-consistency term."
        ),
        "experiment": "Ablation C (sinogram branch off) + leave-one-site-out.",
    },
    {
        "evidence": (
            "Only one of 135 studies incorporates uncertainty estimation, and none "
            "evaluates the calibration of that uncertainty."
        ),
        "gap": "Secondary gap: no calibrated predictive uncertainty.",
        "implication": (
            "Over-confident reconstructions in exactly the low-contrast regions where "
            "errors carry clinical risk are undetectable."
        ),
        "decision": (
            "Heteroscedastic head trained with Gaussian NLL, MC-dropout epistemic term, "
            "and validation-fitted variance recalibration."
        ),
        "experiment": "Ablation D (uncertainty head off) + full calibration analysis.",
    },
    {
        "evidence": (
            "Evaluation is overwhelmingly restricted to PSNR and SSIM, which are "
            "acknowledged to correlate imperfectly with diagnostic utility; task-based "
            "endpoints appear in a small subset of studies."
        ),
        "gap": "Secondary gap: pixel-fidelity metrics stand in for diagnostic value.",
        "implication": (
            "A model can win on PSNR by over-smoothing, the exact failure mode reported "
            "for several reviewed CNNs."
        ),
        "decision": (
            "Report low-contrast detectability (NPW d'), CNR, NPS peak frequency and "
            "MTF-50 alongside PSNR/SSIM, and treat detectability as a co-primary endpoint."
        ),
        "experiment": "Task-based evaluation on lesion inserts + NPS/MTF phantoms.",
    },
    {
        "evidence": (
            "Validation is dominated by a single adult abdominal benchmark acquired on "
            "one scanner; cross-scanner and cross-anatomy testing is rare."
        ),
        "gap": "Secondary gap: narrow validation, unproven generalisation.",
        "implication": "Reported gains may not transfer to another site or anatomy.",
        "decision": (
            "Patient-level stratified splits, grouped k-fold cross-validation and "
            "leave-one-site-out evaluation without fine-tuning."
        ),
        "experiment": "Cross-validation + leave-one-site-out + cross-anatomy subgroup.",
    },
    {
        "evidence": (
            "Statistical significance is frequently not reported; reader studies are of "
            "limited statistical power."
        ),
        "gap": "Secondary gap: claims are made without inferential support.",
        "implication": "Small differences are indistinguishable from noise.",
        "decision": (
            "Patient-level cluster bootstrap CIs, paired Wilcoxon tests and "
            "Holm-Bonferroni correction over the full baseline family."
        ),
        "experiment": "Statistical comparison table for every endpoint.",
    },
]


# --------------------------------------------------------------------------------------
# Ablation grid
# --------------------------------------------------------------------------------------
#: Each variant is a ModelConfig override plus the claim it tests.  ``full`` is the
#: proposed model; every other row removes or substitutes exactly one component.
ABLATION_GRID: Dict[str, Dict[str, Any]] = {
    "full": {
        "label": "PIKAN-Net (full)",
        "overrides": {},
        "tests": "The complete proposed model.",
    },
    "A1_prox_cnn": {
        "label": "prox = CNN",
        "overrides": {"prox_type": "cnn"},
        "tests": "Does the KAN proximal operator beat a CNN one at identical topology?",
    },
    "A2_prox_mlp": {
        "label": "prox = MLP",
        "overrides": {"prox_type": "mlp"},
        "tests": "Is spatial structure in the prox operator necessary at all?",
    },
    "B_no_data_consistency": {
        "label": "no data consistency",
        "overrides": {"use_data_consistency": False},
        "tests": "Does the physics layer contribute beyond acting as a deep denoiser?",
    },
    "C_no_sinogram_branch": {
        "label": "no sinogram branch",
        "overrides": {"use_sinogram_branch": False},
        "tests": "Does dual-domain restoration add anything over image-domain unrolling?",
    },
    "D_no_uncertainty": {
        "label": "no uncertainty head",
        "overrides": {"use_uncertainty": False},
        "tests": "Does the NLL term cost reconstruction accuracy?",
    },
    "E_stages_2": {
        "label": "T = 2 stages",
        "overrides": {"n_stages": 2},
        "tests": "How much of the gain is unrolling depth?",
    },
    "E_stages_4": {
        "label": "T = 4 stages",
        "overrides": {"n_stages": 4},
        "tests": "Depth-accuracy trade-off at half the reference depth.",
    },
    "F_shared_weights": {
        "label": "shared stage weights",
        "overrides": {"share_stage_weights": True},
        "tests": "Can the parameter count be cut by tying stages?",
    },
}

#: Minimal cumulative ablation path for the manuscript's staircase table.
ABLATION_PATH: List[Tuple[str, str]] = [
    ("B_no_data_consistency", "learned prior only"),
    ("A1_prox_cnn", "+ physics, CNN prox"),
    ("C_no_sinogram_branch", "+ KAN prox"),
    ("full", "+ sinogram branch (full)"),
]


# --------------------------------------------------------------------------------------
# Sensitivity analysis
# --------------------------------------------------------------------------------------
#: Only variables whose value is scientifically contested are swept; arbitrary
#: hyper-parameter sweeps are deliberately excluded.
SENSITIVITY_GRID: Dict[str, Dict[str, Any]] = {
    "kan_grid_size": {
        "values": [4, 8, 12, 16],
        "path": "model.kan_grid_size",
        "why": "Spline resolution G is the KAN's core capacity knob and has no established "
               "default for imaging inverse problems.",
    },
    "kan_spline_order": {
        "values": [2, 3, 4],
        "path": "model.kan_spline_order",
        "why": "Spline order k controls the smoothness of every learned edge function.",
    },
    "n_stages": {
        "values": [2, 4, 6, 8],
        "path": "model.n_stages",
        "why": "Unrolling depth trades accuracy against latency and VRAM.",
    },
    "base_channels": {
        "values": [16, 32, 48],
        "path": "model.base_channels",
        "why": "Separates the operator's contribution from raw width.",
    },
    "w_pwls": {
        "values": [0.0, 0.02, 0.10],
        "path": "loss.w_pwls",
        "why": "Strength of measurement consistency; too high refits the low-dose noise.",
    },
    "w_gradient": {
        "values": [0.0, 0.05, 0.15],
        "path": "loss.w_gradient",
        "why": "Detail-preservation term; the noise-vs-detail trade-off the review "
               "identifies as the central tension in LDCT denoising.",
    },
}


# --------------------------------------------------------------------------------------
# Experiment tiers
# --------------------------------------------------------------------------------------
EXPERIMENT_TIERS: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "Required for the main scientific claim",
        "items": [
            "Train PIKAN-Net and every baseline on the identical patient-level split.",
            "Test-set evaluation at the primary dose with PSNR/SSIM/RMSE and the "
            "task-based endpoints.",
            "Patient-level bootstrap CIs and paired statistical comparison against every "
            "baseline with Holm correction.",
            "Operator ablation A1-A3 including the parameter-matched CNN control.",
            "Physics ablation B.",
            "Computational analysis of every model on the single RTX 5090.",
        ],
    },
    2: {
        "name": "Strong supporting evidence",
        "items": [
            "Remaining ablations C-F.",
            "Dose-transfer and reconstruction-kernel robustness battery.",
            "Leave-one-site-out domain generalisation.",
            "Calibration and uncertainty analysis with validation-fitted recalibration.",
            "Multi-seed repetition of the proposed model and the strongest baseline.",
            "Interpretability: learned spline functions and stage decomposition.",
        ],
    },
    3: {
        "name": "Additional experiments, run only if the budget allows",
        "items": [
            "Grouped k-fold cross-validation of the proposed model and the top baseline.",
            "Sensitivity sweeps over G, k, T, width and the loss weights.",
            "Sequential deep ensemble for epistemic uncertainty.",
            "Sparse-view and detector-drift stress tests.",
        ],
    },
}


# --------------------------------------------------------------------------------------
@dataclass
class PlannedRun:
    """One unit of sequential GPU work."""

    key: str
    kind: str            # {"baseline", "proposed", "ablation", "seed", "sensitivity"}
    model: str
    tier: int
    overrides: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    description: str = ""

    def experiment_id(self, base: str) -> str:
        suffix = f"_seed{self.seed}" if self.seed is not None else ""
        return f"{base}__{self.key}{suffix}"


def experiment_plan(
    cfg: ExperimentConfig,
    baselines: Sequence[str],
    max_tier: int = 2,
    seeds: Optional[Sequence[int]] = None,
) -> List[PlannedRun]:
    """Build the ordered, sequential list of training runs for this study.

    Ordering is deliberate: the proposed model and the operator controls run first, so
    that if the budget is exhausted the Tier-1 claim is still fully supported.
    """
    runs: List[PlannedRun] = []

    runs.append(PlannedRun("proposed", "proposed", "pikan", 1,
                           description="The proposed model."))
    for variant in ("A1_prox_cnn", "A2_prox_mlp", "B_no_data_consistency"):
        runs.append(
            PlannedRun(variant, "ablation", "pikan", 1,
                       overrides={f"model.{k}": v
                                  for k, v in ABLATION_GRID[variant]["overrides"].items()},
                       description=ABLATION_GRID[variant]["tests"])
        )
    runs.append(
        PlannedRun("A4_prox_cnn_matched", "ablation", "unrolled_cnn_matched", 1,
                   description="CNN prox widened to PIKAN-Net's parameter budget.")
    )
    for name in baselines:
        runs.append(PlannedRun(f"baseline_{name}", "baseline", name, 1,
                               description=f"Baseline {name} on the identical protocol."))

    if max_tier >= 2:
        for variant in ("C_no_sinogram_branch", "D_no_uncertainty",
                        "E_stages_2", "E_stages_4", "F_shared_weights"):
            runs.append(
                PlannedRun(variant, "ablation", "pikan", 2,
                           overrides={f"model.{k}": v
                                      for k, v in ABLATION_GRID[variant]["overrides"].items()},
                           description=ABLATION_GRID[variant]["tests"])
            )
        for seed in (seeds or cfg.runtime.seeds)[1:]:
            runs.append(
                PlannedRun("proposed", "seed", "pikan", 2, seed=int(seed),
                           description="Additional seed for the proposed model.")
            )

    return [r for r in runs if r.tier <= max_tier]


def plan_summary(runs: Sequence[PlannedRun]) -> str:
    """Readable execution order, printed before the pipeline starts."""
    lines = [f"{len(runs)} sequential runs on one GPU (nothing runs concurrently):"]
    for i, r in enumerate(runs, 1):
        seed = f" seed={r.seed}" if r.seed is not None else ""
        lines.append(f"  {i:2d}. [T{r.tier}] {r.key:24s} model={r.model}{seed}")
    return "\n".join(lines)
