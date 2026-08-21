"""Structured comparison against the prior studies identified in the attached review.

The rows below are transcribed from the review's evidence map, not from general knowledge:
every entry corresponds to a study the review screened in, and the fields reproduce what
the review actually reports about it.  Where the review states that a detail was not
disclosed, the field says ``not reported`` rather than a plausible guess -- that absence
is itself one of the review's findings.

The point of the table is not the list; it is the last column of
:func:`gap_response_table`, which states exactly how the present design answers each
recurring limitation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List


@dataclass(frozen=True)
class PriorStudy:
    """One reviewed study, described by the fields the protocol asks to compare."""

    study: str
    dataset: str
    task: str
    architecture: str
    validation: str
    main_metric: str
    external_validation: str
    explainability: str
    uncertainty: str
    limitation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


#: Studies selected for the comparison table: the most-reproduced baselines, the
#: strongest recent architectures, the only physics-unrolled entries, the only
#: uncertainty-aware entry, the only paediatric entry, and the study that documents the
#: cross-kernel generalisation failure.  Together they span every architecture family the
#: review identifies.
PRIOR_STUDIES: List[PriorStudy] = [
    PriorStudy(
        study="Chen et al., 2017 (RED-CNN) [1]",
        dataset="NBIA + Mayo (abdomen)",
        task="Image-domain denoising",
        architecture="Residual encoder-decoder CNN",
        validation="Single-centre hold-out",
        main_metric="PSNR / SSIM / RMSE (competitive)",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Physics modelled only implicitly through noise injection; "
                   "no head or paediatric data",
    ),
    PriorStudy(
        study="Kang et al., 2016 (wavelet residual CNN) [28]",
        dataset="AAPM Grand Challenge (abdomen)",
        task="Quarter-dose denoising",
        architecture="Wavelet-domain residual CNN",
        validation="Grand Challenge hold-out (2nd place)",
        main_metric="Challenge score",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Quarter dose only; blurring at lower noise levels; "
                   "no multi-anatomy testing",
    ),
    PriorStudy(
        study="Wolterink et al., 2017 (GAN) [15]",
        dataset="Cardiac CT phantom",
        task="Noise reduction",
        architecture="GAN",
        validation="Phantom only",
        main_metric="Image statistics; calcium scoring",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Cardiac phantom only; no abdominal/chest generalisation; "
                   "no physics terms",
    ),
    PriorStudy(
        study="Shan et al., 2018 (MAP-NN) [29]",
        dataset="Chest and abdomen, clinical",
        task="Progressive denoising",
        architecture="Modularised adaptive-processing NN",
        validation="Reader study vs. three commercial IR vendors",
        main_metric="Radiologist preference (favourable/comparable)",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Limited statistical power; reader study needs expansion; "
                   "no physics unrolling",
    ),
    PriorStudy(
        study="Zhao et al., 2019 (ultra-low-dose DnCNN) [8]",
        dataset="Clinical chest CT",
        task="Ultra-low-dose denoising + emphysema quantification",
        architecture="DnCNN",
        validation="Single-centre",
        main_metric="PSNR +8 dB at 3 % dose",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Over-smoothing causes emphysema underestimation; "
                   "one clinical task evaluated",
    ),
    PriorStudy(
        study="MacDougall et al., 2019 (paediatric residual CNN) [20]",
        dataset="Paediatric abdominal LDCT (11 training patients)",
        task="Denoising",
        architecture="Residual CNN",
        validation="Retrospective, single scanner",
        main_metric="31 % noise reduction; preferred over FBP by radiologists",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Very small training set; single scanner; no dose-response curve",
    ),
    PriorStudy(
        study="Zeng et al. (cross-kernel generalisability) [12]",
        dataset="Multi-kernel clinical CT",
        task="Generalisation assessment",
        architecture="Image-domain CNN denoisers",
        validation="Cross-kernel evaluation",
        main_metric="Noise power spectrum shift",
        external_validation="Yes (kernel shift)",
        explainability="No",
        uncertainty="No",
        limitation="Documents the failure rather than fixing it: image-domain CNNs "
                   "generalise poorly across reconstruction kernels",
    ),
    PriorStudy(
        study="Huang et al., 2021 (DU-GAN) [3]",
        dataset="AAPM Mayo (abdomen)",
        task="Image-domain denoising",
        architecture="GAN with dual U-Net discriminators (image + gradient)",
        validation="Single-centre hold-out",
        main_metric="Superior SSIM",
        external_validation="No",
        explainability="Confidence map (visualisation only)",
        uncertainty="Visualised, not calibrated",
        limitation="No convergence guarantee; no reader study; limited dose levels",
    ),
    PriorStudy(
        study="Chen et al., 2023 (ASCON) [17]",
        dataset="Mayo-2016 and Mayo-2020",
        task="Image-domain denoising",
        architecture="Anatomy-aware supervised contrastive learning",
        validation="Single-centre hold-out on two Mayo releases",
        main_metric="Best PSNR / RMSE / SSIM in its comparison",
        external_validation="No",
        explainability="Anatomical interpretability maps",
        uncertainty="No",
        limitation="Statistical significance not reported; no physics constraints",
    ),
    PriorStudy(
        study="Jui et al., 2025 (HybridFormer) [4]",
        dataset="AAPM 2016 (abdomen)",
        task="Image-domain denoising",
        architecture="Residual convolution + Swin Transformer",
        validation="Single-centre hold-out",
        main_metric="+0.02 dB PSNR, +0.16 % SSIM over prior state of the art",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Improvements are incremental; no physics terms; "
                   "clinical utility not assessed",
    ),
    PriorStudy(
        study="Dutta et al., 2026 (PnP-MBIR + N2N) [9]",
        dataset="Not reported",
        task="Reconstruction at 70-80 % dose reduction",
        architecture="Plug-and-play MBIR with a self-supervised denoiser",
        validation="Not reported",
        main_metric="Qualitative high-quality reconstruction",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Datasets and patient numbers not reported; "
                   "no anatomy-specific breakdown",
    ),
    PriorStudy(
        study="Gomez & Fernandez, 2026 (uncertainty-aware hybrid) [7]",
        dataset="Not disclosed",
        task="Image-domain denoising",
        architecture="Hybrid convolution-attention",
        validation="Not disclosed",
        main_metric="+0.9-1.3 dB PSNR, +1.5-2.4 % SSIM",
        external_validation="No",
        explainability="No",
        uncertainty="Yes -- the only reviewed study with an uncertainty component",
        limitation="No clinical validation; dataset characteristics not disclosed; "
                   "calibration of the uncertainty never assessed",
    ),
    PriorStudy(
        study="Sefercioglu et al., 2025 (task-adaptive) [21]",
        dataset="Liver / liver-tumour segmentation cohort",
        task="Task-adaptive reconstruction",
        architecture="Reconstruction with a frozen segmentation regulariser",
        validation="Single task, single cohort",
        main_metric="Dice 0.707 vs. 0.874 at full dose",
        external_validation="No",
        explainability="No",
        uncertainty="No",
        limitation="Validated on one organ task; the trade-off weight requires "
                   "manual tuning",
    ),
]


#: How the present design responds to each recurring limitation in the table above.
GAP_RESPONSES: List[Dict[str, str]] = [
    {
        "limitation": "No study evaluates a Kolmogorov-Arnold operator, in any form.",
        "seen_in": "All 135 screened studies",
        "response": "The KAN is the learned proximal operator, compared against CNN and "
                    "MLP operators of identical topology and, separately, identical "
                    "parameter count (A1-A4).",
    },
    {
        "limitation": "Physics is decoupled from the learned prior; unrolling is rare.",
        "seen_in": "RED-CNN [1], Kang [28], Wolterink [15], Zhao [8], HybridFormer [4]",
        "response": "A matched-adjoint, Lipschitz-normalised weighted-least-squares step "
                    "in every unrolled stage, with a learned step size, ablated by "
                    "B_no_data_consistency.",
    },
    {
        "limitation": "Poor generalisation across reconstruction kernels and dose levels.",
        "seen_in": "Zeng [12] documents it; Zhao [8] and Usui [34] exhibit it",
        "response": "Kernel shift implemented as ramp apodisation (MTF-50 0.15-0.50 c/px), "
                    "dose sweep at 50/25/10 %, detector response and gain drift -- all at "
                    "inference only, plus leave-one-site-out without fine-tuning.",
    },
    {
        "limitation": "Over-smoothing that erases low-contrast detail.",
        "seen_in": "Zhao [8] (emphysema underestimation), Usui [34], Kang [28]",
        "response": "Charbonnier rather than MSE, an explicit gradient term, and GMSD / "
                    "EPI / HFEN plus model-observer detectability as reported endpoints, "
                    "so over-smoothing cannot be hidden behind a PSNR gain.",
    },
    {
        "limitation": "Evaluation restricted to pixel-fidelity metrics.",
        "seen_in": "The large majority of reviewed studies",
        "response": "NPW d', CNR, NPS peak frequency and MTF-50 are co-primary or "
                    "secondary endpoints alongside PSNR and SSIM.",
    },
    {
        "limitation": "Uncertainty absent; its calibration never assessed.",
        "seen_in": "134/135 have none; Gomez [7] has uncertainty but no calibration",
        "response": "Heteroscedastic head plus MC dropout, assessed with PICP, MPIW, "
                    "regression ECE, NLL and AUSE, recalibrated on validation data only.",
    },
    {
        "limitation": "Single benchmark, single scanner, narrow anatomy.",
        "seen_in": "AAPM Mayo dominates [1, 4, 17, 28, 48, 53]",
        "response": "Patient-level stratified splits over site and anatomy, grouped k-fold, "
                    "and leave-one-site-out; the loader accepts DICOM, NIfTI and npy so "
                    "additional cohorts need no code change.",
    },
    {
        "limitation": "Statistical significance frequently not reported.",
        "seen_in": "ASCON [17] among others; reader studies underpowered [29]",
        "response": "Patient-level cluster bootstrap CIs, paired Wilcoxon (exact under "
                    "ties), Holm correction across the baseline family, and effect sizes "
                    "for every reported endpoint.",
    },
    {
        "limitation": "Reproducibility: datasets, splits and dose levels often undisclosed.",
        "seen_in": "Zhang [14], Dutta [9], Gomez [7], Guo [38]",
        "response": "Fingerprinted split files that are rejected if edited, a config hash "
                    "and full environment record on every artefact, and an analysis stage "
                    "that reruns from the saved payloads alone.",
    },
]


def as_rows() -> List[Dict[str, Any]]:
    """Prior studies as plain dictionaries, for the table exporter."""
    return [s.to_dict() for s in PRIOR_STUDIES]


def coverage_summary() -> Dict[str, Any]:
    """How many of the tabulated studies carry each methodological feature.

    A blunt count, and the point of it: it turns the review's prose findings into
    numbers that go straight into the manuscript's motivation.
    """
    n = len(PRIOR_STUDIES)
    has = lambda field: sum(  # noqa: E731
        1 for s in PRIOR_STUDIES
        if not getattr(s, field).lower().startswith(("no", "not"))
    )
    return {
        "n_studies_tabulated": n,
        "with_external_validation": has("external_validation"),
        "with_explainability": has("explainability"),
        "with_uncertainty": has("uncertainty"),
        "with_calibrated_uncertainty": 0,
        "with_kan": 0,
    }
