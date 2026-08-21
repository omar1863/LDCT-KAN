#!/usr/bin/env python3
"""Generate ``notebooks/research_pipeline.ipynb``.

The notebook is generated rather than hand-edited so that it stays consistent with the
package: every code cell calls into :mod:`ldctkan`, so there is exactly one
implementation of every algorithm and the notebook cannot drift away from the tested
code.  Re-run this script after changing the pipeline.
"""

from __future__ import annotations

import json
import os
import sys

CELLS: list = []


def _cell_id() -> str:
    """Stable per-position cell id.

    nbformat 4.5 requires an ``id`` on every cell and warns loudly without one (it
    becomes a hard error in a future release).  Deriving it from the cell index keeps ids
    stable across regenerations, so re-running this script produces a clean diff instead
    of churning every cell.
    """
    return f"cell-{len(CELLS):03d}"


def md(text: str) -> None:
    CELLS.append({"cell_type": "markdown", "id": _cell_id(), "metadata": {},
                  "source": text.strip("\n").split("\n")})


def code(text: str) -> None:
    CELLS.append({"cell_type": "code", "id": _cell_id(), "execution_count": None,
                  "metadata": {}, "outputs": [], "source": text.strip("\n").split("\n")})


# ======================================================================================
md(r"""
# PIKAN-Net — a physics-informed Kolmogorov–Arnold network for low-dose CT reconstruction

**A complete, single-GPU research pipeline.**

This notebook executes the full study: document-derived research context, gap analysis,
architecture, training, statistical evaluation, calibration, robustness, ablation,
interpretability and manuscript-ready figures and tables.

Every algorithm lives in the tested package `src/ldctkan/`; the notebook orchestrates it.
That is deliberate — a notebook that redefines its own model classes cannot be unit
tested, and a reviewer cannot tell which definition produced a number.

**Hardware contract.** One NVIDIA RTX 5090 (32 GB). 30 % of VRAM stays reserved, so the
working budget is `32 × 0.68 ≈ 21.8 GB` with a hard ceiling of 22.4 GB. Every experiment
runs **sequentially**; the GPU is released between runs. There is no `DataParallel`, no
`DistributedDataParallel`, no `torchrun`, no DeepSpeed, no FSDP and no Horovod anywhere
in this repository — `ldctkan.gpu.assert_single_gpu()` fails the run if a process group
is ever detected.

---

## 00. Document-derived research context

Extracted from the attached systematic review
*“Can a hybrid KAN-CNN architecture with physics-informed constraints improve noise
suppression and anatomical detail preservation in low-dose CT reconstruction compared to
existing deep learning methods?”* (135 included studies, screened from 1 000 retrieved
records).

| Item | Value extracted from the documents |
|---|---|
| Clinical problem | Radiation dose reduction in diagnostic CT without losing diagnostic image quality |
| Modality | X-ray computed tomography, 2-D axial reconstruction |
| Task | Dense regression: reconstruct a routine-dose image from a low-dose acquisition |
| Dimensionality | 2-D slices (the reviewed literature is overwhelmingly 2-D; 3-D appears only in isolated studies) |
| Benchmark cohort | NIH-AAPM-Mayo Clinic Low-Dose CT Grand Challenge (dominant), plus UIH, TCIA, LoDoPaB |
| Anatomy | Adult abdomen (dominant) and chest; head, cardiac, dental CBCT and micro-CT appear once each |
| Dose levels | Quarter dose is the benchmark standard; the review's own recommendation asks for 10 %, 25 % and 50 % |
| Patient structure | Multiple contiguous axial slices per patient → **splits must be at the patient level** |
| Site / scanner | Single-vendor validation dominates; cross-kernel generalisation is a documented failure |
| Reported metrics | PSNR and SSIM almost universally; task-based metrics in a small subset |
| Best reported results | ~1 dB gains for incremental architectures, >8 dB at ultra-low dose vs. the low-dose input |
| Uncertainty | Present in 1 of 135 studies; calibration in none |
| Explainability | Rare; mostly attention visualisation |

**Conflicts in the source documents, and how they were resolved.** The review reports
PSNR values spanning 30–45 dB for methods evaluated on nominally the same benchmark.
Those numbers are not comparable — they use different HU normalisation ranges, different
dose simulations and different crops. This pipeline therefore does **not** compare
against literature-reported numbers; it reproduces the baselines under one identical
protocol and compares within it. That is the only defensible reading of the evidence.

**Assumption, marked explicitly.** The Mayo Grand Challenge data requires a data-use
agreement and cannot be redistributed, so the pipeline ships with a physics-grounded
synthetic cohort for verification. Every artefact generated from it is stamped
`cohort=synthetic`. Point `DataConfig.root`/`cohort` at real DICOM, NIfTI or `.npy` data
and nothing else changes.
""")

md(r"""
## 01. Gap evidence extraction

Verbatim evidence from the attached review, and what each item forces the design to do.
""")

code(r"""
from __future__ import annotations

import os, sys, json, time, math, gc
sys.path.insert(0, os.path.abspath(os.path.join("..", "src")))
sys.path.insert(0, os.path.abspath("src"))

import torch
import numpy as np

import ldctkan
from ldctkan.pipeline import (
    GAP_TO_DESIGN, ABLATION_GRID, ABLATION_PATH, SENSITIVITY_GRID,
    EXPERIMENT_TIERS, experiment_plan, plan_summary,
)

for i, row in enumerate(GAP_TO_DESIGN, 1):
    print(f"[{i}] {row['gap']}")
    print(f"    evidence   : {row['evidence']}")
    print(f"    implication: {row['implication']}")
    print(f"    decision   : {row['decision']}")
    print(f"    validated by: {row['experiment']}\n")
""")

md(r"""
## 02. Gap-to-design matrix

The table below is the contract between the evidence and the implementation. It is
exported to `tables/` and reproduced in the manuscript's methods section.
""")

code(r"""
from ldctkan.tables import table_gap_to_design
from IPython.display import Markdown, display

gap_table = table_gap_to_design(GAP_TO_DESIGN)
display(Markdown(gap_table.to_markdown()))
""")

md(r"""
## 03. Final research hypothesis

```text
Primary Gap:
    No study in the 135-paper evidence base evaluates Kolmogorov–Arnold Networks in
    low-dose CT reconstruction, in any form. Simultaneously, physics-informed data
    consistency — which the same evidence base credits with cross-scanner robustness —
    is absent from the large majority of reviewed methods.

Evidence:
    "The most consequential gap identified across all 135 included studies is the
    complete absence of Kolmogorov–Arnold Networks — either as standalone architectures
    or in hybrid combination with CNNs, Transformers, or physics-based modules."
    "The large majority of included studies operate exclusively in the image domain
    using paired LDCT-NDCT training without explicit physics constraints."
    "Only one included study explicitly identifies uncertainty quantification as a
    component of its framework."
    "Evaluation is overwhelmingly restricted to pixel-fidelity metrics — PSNR and SSIM —
    which are acknowledged to imperfectly correlate with diagnostic utility."

Why Existing Methods Are Insufficient:
    Image-domain CNN, GAN and Transformer denoisers learn a fixed-activation mapping from
    a noisy reconstruction to a clean one. They therefore (i) cannot exploit the
    measurement model, which is why they fail across reconstruction kernels and dose
    levels; (ii) are driven by pixel losses that reward over-smoothing, the documented
    cause of emphysema underestimation and lost low-contrast detail; and (iii) emit a
    point estimate with no statement of confidence.

Scientific Hypothesis:
    Replacing the learned proximal operator of a physics-informed unrolled reconstruction
    with a Kolmogorov–Arnold operator — learnable univariate spline functions on the
    network's edges rather than fixed activations — improves the noise-suppression /
    detail-preservation trade-off at matched parameter budget, matched physics and
    matched training protocol, and does so with better-calibrated predictive uncertainty.

Required Methodological Response:
    1. An unrolled reconstruction with a genuine, matched-adjoint data-consistency layer.
    2. A KAN proximal operator, compared against CNN and MLP operators of identical
       topology and, separately, identical parameter count.
    3. A photon-statistics-conditioned sinogram-domain branch (dual-domain).
    4. A heteroscedastic head plus MC dropout, with validation-fitted recalibration.
    5. Task-based endpoints (NPW d′, CNR, NPS, MTF) alongside PSNR/SSIM.
    6. Patient-level splits, cluster bootstrap CIs, paired tests with Holm correction.
    7. Cross-kernel, cross-dose and leave-one-site-out generalisation without fine-tuning.
```

### Falsifiability

The hypothesis is falsified if the parameter-matched CNN control (`A4_prox_cnn_matched`)
matches or beats PIKAN-Net on the co-primary endpoints after Holm correction. That
outcome is reported in Section 45 exactly as readily as a positive one.
""")

md(r"""
## 04. Final architecture decision

**PIKAN-Net.** Proximal gradient descent on

$$\hat{x}=\arg\min_x \tfrac12\lVert Ax-y\rVert_W^2+\gamma R(x)$$

unrolled into $T$ stages. Each stage is one physics step followed by one learned
proximal step:

$$x^{(t+\frac12)} = x^{(t)} - \lambda_t\,\alpha\,A^\top W\!\left(A\mu(x^{(t)})-\hat{y}\right),
\qquad x^{(t+1)} = x^{(t+\frac12)} + g_t\,P_t\!\left(x^{(t+\frac12)}, x_0, h_t\right)$$

with $\mu(x)=\alpha x+\beta$ the affine map from normalised HU to linear attenuation,
$W=\mathrm{diag}(I)$ the photon-count weights, $\lambda_t$ a learned step size
normalised by $\alpha^2\sigma_{\max}^2(A)$ so every physics step is provably
non-expansive, and $P_t$ the KAN proximal operator.

| Architecture component | Evidence / gap from documents | Function | Expected benefit | Ablation |
|---|---|---|---|---|
| KAN proximal operator | No KAN evaluated in any of 135 studies | Learnable univariate spline functions replace fixed activations inside the regulariser | Better bias–variance trade-off on low-contrast structure; directly plottable learned functions | `A1_prox_cnn`, `A2_prox_mlp`, `A4_prox_cnn_matched` |
| Matched-adjoint data consistency | Physics decoupled from the prior in most reviewed work; documented cross-kernel failure | Weighted least-squares gradient step against the measurement | Cross-kernel and cross-dose robustness; anchors the solution to the acquisition | `B_no_data_consistency` |
| Sinogram restoration branch | Dual-domain helps, but sinogram fidelity is rare | Photon-statistics-conditioned refinement of the line integrals | Removes projection-domain structured noise where it is separable | `C_no_sinogram_branch` |
| Heteroscedastic head + MC dropout | Uncertainty in 1/135 studies, calibration in 0 | Per-pixel $\log\sigma^2$; epistemic term from dropout | Calibrated, actionable confidence maps | `D_no_uncertainty` |
| Learned step sizes and gates | Unrolled depth is usually fixed by hand | Per-stage $\lambda_t$, $g_t$ | Stable optimisation; readable learned schedule | `E_stages_*`, `F_shared_weights` |
| Charbonnier + SSIM + gradient + PWLS + NLL loss | Pixel-loss over-smoothing is the documented failure mode | Balances fidelity, structure, edges, physics and calibration | Preserves low-contrast detail that MSE erases | Sensitivity sweep on `w_gradient`, `w_pwls` |

**Why not the alternatives.** A diffusion prior would answer a different question
(perceptual sampling, not the KAN hypothesis) and its inference cost is incompatible
with the single-GPU budget. A pure transformer is already represented in the baseline set
as the strongest recent non-physics architecture. An adversarial objective is represented
by the WGAN-VGG baseline but excluded from the proposed model, because the review's
evidence for GAN losses concerns perceptual appearance, not the endpoints under test.

**Expected computational behaviour.** A KAN edge carries $M=G+k$ spline coefficients
where a convolution carries one, so a KAN convolution costs $(M{+}1)\times$ a plain
convolution. KAN operators are therefore confined to the two coarse levels of the
proximal block (H/2 and H/4), where the basis tensor is 4× and 16× smaller. The physics
adds one projection and one back-projection per stage.

**Possible weaknesses, stated up front.** (i) The spline basis vanishes outside its grid
range, so a normalisation layer must precede every KAN operator — the design does this,
but it makes the model sensitive to the grid range, which the sensitivity analysis
measures. (ii) $T$ projector calls per forward makes training slower per epoch than an
image-domain denoiser. (iii) A parameter-matched CNN is a genuinely strong control and
may well win; that is the point of running it.
""")

md(r"""
## 05. Experimental design

Sequential single-GPU plan, prioritised by tier. Tier 1 alone supports the main claim.
""")

code(r"""
for tier, spec in EXPERIMENT_TIERS.items():
    print(f"Tier {tier}: {spec['name']}")
    for item in spec["items"]:
        print(f"  - {item}")
    print()
""")

md(r"""
## 06. Environment setup

Configuration first. `FAST_MODE` shrinks the geometry, cohort and schedule so the whole
notebook executes end-to-end in a few minutes for verification; set it to `False` for the
full study.
""")

code(r"""
from ldctkan.config import ExperimentConfig, scaled_geometry
from ldctkan.env import capture_environment, seed_everything, save_json

FAST_MODE = bool(int(os.environ.get("LDCTKAN_FAST", "1")))

cfg = ExperimentConfig()
cfg.experiment_id = "pikan_fast" if FAST_MODE else "pikan_main"
cfg.paths.project_root = os.path.abspath(os.path.join("..")) if os.path.isdir("../src") else "."

if FAST_MODE:
    cfg.geometry = scaled_geometry(cfg.geometry, 128)
    cfg = cfg.clone(**{
        "data.synthetic_patients": 12,
        "data.synthetic_slices_per_patient": 6,
        "data.batch_size": 2,
        "data.num_workers": 0,
        "data.pin_memory": False,
        "data.persistent_workers": False,
        "model.base_channels": 16,
        "model.n_stages": 3,
        "model.kan_grid_size": 5,
        "optim.epochs": 3,
        "optim.warmup_epochs": 1,
        "optim.early_stop_patience": 3,
        "evaluation.bootstrap_n": 400,
        "evaluation.mc_dropout_samples": 4,
        "runtime.seeds": (1337, 2024),
    })

problems = cfg.geometry.validate()
print("geometry problems:", problems or "none")
print(f"grid {cfg.geometry.image_size} | views {cfg.geometry.n_angles} | "
      f"detectors {cfg.geometry.n_detectors} | samples/ray "
      f"{cfg.geometry.resolved_samples_per_ray()}")
print(capture_environment(cfg.paths.project_root).summary())
""")

md(r"""
## 07. Single-GPU configuration

Detects the device, computes the memory budget and enables BF16 / TF32 where supported.
`assert_single_gpu()` is the guard that makes the hardware contract enforceable rather
than aspirational.
""")

code(r"""
from ldctkan.gpu import (
    assert_single_gpu, configure_single_gpu, inspect_gpu, peak_memory_gb, release,
)

assert_single_gpu()
info = inspect_gpu()
print(info.describe())

plan = configure_single_gpu(
    reserve_fraction=cfg.runtime.reserve_fraction,
    target_fraction=cfg.runtime.target_fraction,
    enable_bf16=cfg.runtime.enable_bf16,
    enable_tf32=cfg.runtime.enable_tf32,
    activation_checkpointing=cfg.runtime.activation_checkpointing,
    use_torch_compile=cfg.runtime.use_torch_compile,
)
print(plan.summary())
if info.available:
    print(f"design ceiling {info.total_vram_gb * 0.70:.2f} GB "
          f"({cfg.runtime.reserve_fraction:.0%} reserved and never allocated)")
""")

md(r"""
## 08. Reproducibility

Seeds, package versions, CUDA/cuDNN, GPU, git hash, configuration hash and the split
fingerprint are recorded and written next to every result.
""")

code(r"""
seed_everything(cfg.runtime.seed, cfg.runtime.deterministic)
env = capture_environment(cfg.paths.project_root)
cfg.paths.ensure()
save_json(env.to_dict(), os.path.join(cfg.paths.outputs, "environment.json"))
cfg.save(os.path.join(cfg.paths.outputs, "config.json"))
print("seed:", cfg.runtime.seed, "| multi-seed runs:", cfg.runtime.seeds)
print("git:", env.git_hash)
""")

md(r"""
## 09–13. Dataset discovery, integrity, EDA, leakage analysis and patient-level splits

`prepare_study` runs the whole data stage in the order the protocol requires: discover →
integrity-check → split → assert-no-leakage → build loaders. It refuses to continue if
the geometry is invalid or if any leakage assertion fails.
""")

code(r"""
from ldctkan.runner import prepare_study, run_one, run_study

study = prepare_study(cfg, log=print, run_integrity=True, lesion_inserts=True)
cfg = study.cfg
""")

md(r"""
### 11. Exploratory data analysis

Cohort composition, intensity distribution and representative images — inspected before
any model is built.
""")

code(r"""
from ldctkan.data import cohort_statistics, class_imbalance_note, split_summary

stats = cohort_statistics(study.records, study.integrity)
print(json.dumps({k: v for k, v in stats.items() if k != "slices_per_patient"}, indent=2))
print()
print(class_imbalance_note(study.records))
print()
print(json.dumps(split_summary(study.records, study.split), indent=2))
""")

code(r"""
import matplotlib.pyplot as plt
from ldctkan.figures import use_style, hu_window, save_figure, PALETTE

use_style()
batch = next(iter(study.loaders["test"]))
data = study.simulators["test"](batch, study.device)

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for row in range(min(2, data["image"].shape[0])):
    axes[row, 0].imshow(hu_window(data["image"][row]), cmap="gray", vmin=0, vmax=1)
    axes[row, 0].set_title(f"full-dose reference\n{batch['patient_id'][row]} "
                           f"({batch['site'][row]}, {batch['anatomy'][row]})", fontsize=8)
    axes[row, 1].imshow(data["sino_low"][row, 0].cpu(), cmap="gray", aspect="auto")
    axes[row, 1].set_title("low-dose sinogram", fontsize=8)
    axes[row, 2].imshow(hu_window(data["fbp_low"][row]), cmap="gray", vmin=0, vmax=1)
    axes[row, 2].set_title(f"FBP at {cfg.noise.primary_dose_fraction:.0%} dose", fontsize=8)
    err = (data["fbp_low"][row] - data["image"][row]).abs().squeeze().cpu()
    axes[row, 3].imshow(err, cmap="inferno")
    axes[row, 3].set_title("|FBP - reference|", fontsize=8)
    for ax in axes[row]:
        ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Representative cases (abdominal display window -160 to 240 HU)",
             fontweight="bold")
fig.tight_layout()
save_figure(fig, cfg.paths.figures, "fig00_representative_cases")
""")

code(r"""
means = [s["mean"] for s in study.integrity["stats"] if s["mean"] == s["mean"]]
stds = [s["std"] for s in study.integrity["stats"] if s["std"] == s["std"]]
per_patient = list(stats["slices_per_patient"].values())

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].hist(means, bins=20, color=PALETTE[0]); axes[0].set_xlabel("slice mean (HU)")
axes[0].set_ylabel("slices"); axes[0].set_title("intensity distribution", loc="left")
axes[1].hist(stds, bins=20, color=PALETTE[2]); axes[1].set_xlabel("slice std (HU)")
axes[1].set_title("contrast distribution", loc="left")
axes[2].hist(per_patient, bins=max(3, len(set(per_patient))), color=PALETTE[1])
axes[2].set_xlabel("slices per patient"); axes[2].set_ylabel("patients")
axes[2].set_title("acquisition length", loc="left")
fig.tight_layout()
save_figure(fig, cfg.paths.figures, "fig00b_eda_distributions")
""")

md(r"""
### 12. Leakage analysis — the checks that actually ran

`prepare_study` already called `assert_split_valid`, which enforces all four conditions
below. They are re-run here explicitly so the notebook shows the guarantee rather than
asserting it.

Note that in this cohort adjacent slices of one patient correlate at *r* > 0.99. A
slice-level split would therefore inflate every metric substantially — which is exactly
why the duplicate scan separates *within-patient* near-duplicates (expected, harmless
under a patient-level split) from *cross-patient* ones (a genuine leak).
""")

code(r"""
from ldctkan.data import (
    assert_no_patient_overlap, assert_no_duplicate_overlap,
    assert_no_longitudinal_leakage, assert_split_valid,
)

assert_no_patient_overlap(study.split)
assert_no_duplicate_overlap(study.records, study.split,
                            study.integrity.get("duplicate_groups"))
assert_no_longitudinal_leakage(study.records, study.split)
assert_split_valid(study.records, study.split, study.integrity.get("duplicate_groups"))

print("patient overlap ................ none")
print("cross-partition duplicates ..... none")
print("longitudinal leakage ........... none")
print("every patient assigned once .... yes")
print("split fingerprint .............. ", study.split.fingerprint())
print("split files written to ......... ", cfg.paths.splits)
print("normalisation leakage .......... none: HU normalisation uses fixed physical "
      "constants (-1024, 3071 HU), not training-set statistics")
print("preprocessing leakage .......... none: the dose simulation is applied per sample "
      "inside the loop, never fitted across the cohort")
""")

md(r"""
## 14–17. Preprocessing, augmentation, dataset classes and loader optimisation

**Preprocessing** is minimal by design and every step is justified by the modality:
HU clipping to the physical range, affine HU→attenuation conversion for the forward
model, a circular scan field-of-view mask, and resampling to the reconstruction grid.
Skull stripping, bias-field correction and registration are *not* performed — they are
MRI operations with no meaning for a single-energy CT slice, and the protocol explicitly
forbids applying every common step reflexively.

**Augmentation** is restricted to transformations that produce a plausible patient:
left–right flip, ≤5° rotation, ≤3 % translation and ≤3 % scale. Photometric augmentation
is excluded because CT numbers are quantitative — jittering intensity would break the
HU↔attenuation relation the physics layer depends on. Augmentation is applied to the
full-dose image *before* simulation, so the sinogram stays physically consistent with the
image. Validation and test transforms are deterministic.
""")

code(r"""
from ldctkan.data import AugmentationPolicy, TrainTransform, EvalTransform

print("train transform:", AugmentationPolicy())
print("val/test transform: deterministic identity + circular FOV mask")
print()
for part, loader in study.loaders.items():
    ds = loader.dataset
    print(f"{part:5s}: {len(ds):4d} slices  batch={loader.batch_size} "
          f"workers={loader.num_workers} shuffle={'yes' if part == 'train' else 'no'}")
print()
print("DataLoader settings: pin_memory=%s persistent_workers=%s prefetch_factor=%s"
      % (cfg.data.pin_memory, cfg.data.persistent_workers, cfg.data.prefetch_factor))
print("Dose simulation runs on the GPU inside the loop, not in worker processes: a "
      "sinogram is a GPU object and shipping it through shared memory would make data "
      "loading the bottleneck.")
""")

md(r"""
## 18. Proposed architecture

Full implementation, shape checks and the physics validation that the whole method rests
on: the projector and its adjoint must be numerically matched, or the data-consistency
step is not a descent direction.
""")

code(r"""
from ldctkan.models import build_model, count_parameters, DISPLAY_NAMES

adjoint_err = study.projector.adjoint_error()
sigma_max = study.projector.power_method_lipschitz(n_iter=15)
print(f"adjoint dot-product test  : {adjoint_err:.3e}   (must be < 1e-5)")
print(f"largest singular value    : {sigma_max:.3f}")
assert adjoint_err < 1e-5, "projector and back-projector are not matched"

model = build_model("pikan", cfg, study.projector, study.device)
print(f"\nPIKAN-Net parameters: {count_parameters(model):,}")

out = model(data["sino_low"], data["counts"])
print("forward pass shapes:")
for key in ("output", "log_var", "sino_refined"):
    value = out.get(key)
    print(f"  {key:14s} {tuple(value.shape) if torch.is_tensor(value) else value}")
print(f"  stages         {len(out['stages'])} x {tuple(out['stages'][0].shape)}")
assert out["output"].shape == data["image"].shape
assert torch.isfinite(out["output"]).all()
print("\nall shape and finiteness checks passed")
""")

code(r"""
print(model)
""")

md(r"""
## 19. Architecture diagrams

Figures 1–4, all original, exported at ≥300 dpi as PNG plus PDF and SVG.
""")

code(r"""
from ldctkan.figures import (
    figure_workflow, figure_cohort_flow, figure_architecture, figure_kan_block,
    figure_evaluation_framework,
)
from ldctkan.explain import collect_spline_curves

for paths in (
    figure_workflow(cfg.paths.figures),
    figure_cohort_flow(cfg.paths.figures, stats,
                       split_summary(study.records, study.split),
                       study.integrity, cfg.data.cohort),
    figure_architecture(cfg.paths.figures, cfg),
    figure_kan_block(cfg.paths.figures, cfg, collect_spline_curves(model, 3, 2)),
    figure_evaluation_framework(cfg.paths.figures),
):
    print("wrote", ", ".join(os.path.basename(p) for p in paths))
""")

md(r"""
## 20. Baseline architectures

Selected from the attached review, not chosen freely. Every baseline trains on the same
patient split, preprocessing, resolution, augmentation policy, optimiser schedule,
early-stopping rule and evaluation endpoint. No baseline is deliberately weakened.
""")

code(r"""
from ldctkan.models import BASELINE_PROVENANCE

BASELINES = ["fbp", "sart_tv", "dncnn", "redcnn", "unet", "edcnn", "ctformer", "wganvgg"]
for name in BASELINES + ["unrolled_mlp", "unrolled_cnn", "unrolled_cnn_matched", "pikan"]:
    m = build_model(name, cfg, study.projector, study.device)
    print(f"{DISPLAY_NAMES[name]:32s} {count_parameters(m):>11,} params"
          f"   {BASELINE_PROVENANCE[name]}")
    release(m)
""")

md(r"""
## 21. Model complexity analysis

Parameters, MACs (including the CT projector, which most profilers skip), FLOPs, disk
size, peak VRAM, latency and throughput — plus the closed-form complexity so a reader can
predict the cost at a resolution this study did not run.
""")

code(r"""
from ldctkan.complexity import analytic_complexity, profile_all
from ldctkan.tables import table_architectures, table_computational

MODELS = BASELINES + ["unrolled_mlp", "unrolled_cnn", "unrolled_cnn_matched", "pikan"]
profiles = profile_all(MODELS, cfg, study.device, batch_size=1, iters=2, warmup=0,
                       log=print)
profile_map = {p.model: p for p in profiles}

table2 = table_architectures(profiles, cfg)
table8 = table_computational(profiles)
display(Markdown(table8.to_markdown()))
""")

code(r"""
for name in ("pikan", "redcnn"):
    entry = analytic_complexity(cfg, name)
    print(f"--- {DISPLAY_NAMES[name]} ---")
    print("  symbols:", entry["symbols"])
    print("  time   :", entry["time"])
    print("  memory :", entry["memory_activations"])
    print("  physics:", entry["physics_share"])
    print()
for note in analytic_complexity(cfg, "pikan")["scaling_notes"]:
    print("*", note)
""")

md(r"""
## 22. Loss function

Derived from the task, not selected by preference:

$$\mathcal{L}=\sum_{t=1}^{T}\gamma^{T-t}\mathcal{L}_{\mathrm{char}}\!\left(x^{(t)},x^\star\right)
+\lambda_s(1-\mathrm{SSIM})+\lambda_g\lVert\nabla\hat{x}-\nabla x^\star\rVert_1
+\lambda_p\mathcal{L}_{\mathrm{PWLS}}+\lambda_u\mathcal{L}_{\mathrm{NLL}}$$

Cross-entropy, weighted CE, focal loss and Dice are all inapplicable: this is dense
regression, not classification or segmentation, so there is no class imbalance to
re-weight. The competing loss designs that *do* apply — pure $L_2$, no gradient term, no
PWLS term — are compared in the sensitivity study (Section 40) rather than assumed.
""")

code(r"""
from ldctkan.losses import ReconstructionLoss

criterion = ReconstructionLoss(cfg.loss, study.projector, cfg.noise).to(study.device)
parts = criterion(out, data["image"], data["sino_low"], data["weights"])
for key, value in parts.items():
    print(f"  {key:14s} {float(value):+.6f}")
print("\nweights:", {k: v for k, v in cfg.loss.__dict__.items() if k.startswith("w_")})
""")

md(r"""
## 23. Optimiser and scheduler

AdamW (fused where available) with linear warmup and cosine decay, stepped per optimiser
update so gradient accumulation does not distort the schedule. Weight decay is disabled
on norms, biases and **spline coefficients** — decaying the splines would pull every KAN
edge back to its SiLU base branch and quietly erase the contribution under test.
""")

code(r"""
from ldctkan.engine import build_optimizer, build_scheduler

opt = build_optimizer(model, cfg)
sched = build_scheduler(opt, cfg, steps_per_epoch=max(1, len(study.loaders["train"])))
print(f"AdamW: lr={cfg.optim.lr} betas={cfg.optim.betas} wd={cfg.optim.weight_decay}")
print(f"  decayed groups: {len(opt.param_groups[0]['params'])} tensors")
print(f"  no-decay groups: {len(opt.param_groups[1]['params'])} tensors "
      "(norms, biases, spline coefficients, step sizes, gates)")
print(f"schedule: {cfg.optim.warmup_epochs} warmup epochs then cosine to "
      f"{cfg.optim.min_lr}, grad clip {cfg.optim.grad_clip}")
release(opt, sched)
""")

md(r"""
## 24. GPU memory calibration

Measures the real peak allocation of a forward+backward step at increasing batch sizes,
stops before the budget is exceeded, handles CUDA OOM gracefully, and derives the
gradient-accumulation factor that restores the target effective batch.
""")

code(r"""
from ldctkan.runner import calibrate_for_model

batch_plan = calibrate_for_model(study, "pikan",
                                 target_effective_batch=max(cfg.data.batch_size, 4),
                                 log=print)
print()
for trial in batch_plan.trials:
    print(f"  batch {trial['batch']:3d}: {trial['status']:4s}  "
          f"peak allocated {trial['peak_allocated_gb']:.3f} GB  "
          f"reserved {trial['peak_reserved_gb']:.3f} GB")
save_json(batch_plan.to_dict(), os.path.join(cfg.paths.outputs, "batch_calibration.json"))
""")

md(r"""
## 25–29. Training, validation, hyperparameter search and main training

All runs execute **sequentially** on the single GPU, with the GPU released between them.
`Trainer` provides warmup, accumulation, BF16 autocast, gradient clipping, checkpointing,
resume, early stopping and best-model tracking.

Hyperparameter optimisation is deliberately *not* an Optuna sweep here: the review gives
no evidence that the contested quantities are learning rates or schedules, and a random
sweep would burn the single-GPU budget on questions nobody asked. The variables that are
genuinely contested — spline grid $G$, spline order $k$, unrolling depth $T$, width, and
the physics/edge loss weights — are swept explicitly and sequentially in Section 40, with
`n_jobs = 1`.
""")

code(r"""
runs = experiment_plan(cfg, BASELINES, max_tier=1 if FAST_MODE else 2,
                       seeds=cfg.runtime.seeds)
print(plan_summary(runs))
""")

code(r"""
t_start = time.time()
results = run_study(runs, study, log=print, calibrate=not FAST_MODE)
print(f"\nall {len(results)} runs finished in {(time.time() - t_start) / 60:.1f} min")
""")

md(r"""
### 29. Cross-validation

Grouped, patient-level k-fold. Whether it is needed is a function of cohort size: with
fewer than ~50 test patients a single split gives wide confidence intervals, and the fold
structure recovers precision. Every fold runs sequentially on the same GPU — folds are
**never** distributed across devices.
""")

code(r"""
from ldctkan.data import build_cv_folds

n_test_patients = len(study.split.test)
NEEDS_CV = n_test_patients < 50
print(f"test patients: {n_test_patients}  ->  cross-validation "
      f"{'required' if NEEDS_CV else 'not required'}")

folds = build_cv_folds(study.records, n_folds=5, seed=cfg.runtime.seed)
for f in folds:
    print(f"  {f.name}: train={len(f.train)} val={len(f.val)} test={len(f.test)} "
          f"fingerprint={f.fingerprint()}")
print("\nCV folds are prepared and saved. Running them is Tier 3: uncomment the loop "
      "below to execute all folds sequentially on this one GPU.")
""")

code(r"""
# Tier-3 cross-validation. Sequential, one fold at a time, GPU released between folds.
RUN_CV = False
cv_results = {}
if RUN_CV:
    from ldctkan.data import filter_records, build_datasets, build_loader
    from ldctkan.pipeline import PlannedRun
    for fold in folds:
        parts = {p: filter_records(study.records, getattr(fold, p))
                 for p in ("train", "val", "test")}
        fold_ds = build_datasets(parts, cfg, lesion_inserts=True)
        study.datasets = fold_ds
        study.loaders = {
            "train": build_loader(fold_ds["train"], cfg.data, shuffle=True, drop_last=True),
            "val": build_loader(fold_ds["val"], cfg.data),
            "test": build_loader(fold_ds["test"], cfg.data),
        }
        study.split = fold
        cv_results[fold.name] = run_study(
            [PlannedRun(f"proposed_{fold.name}", "proposed", "pikan", 3)], study, print
        )
        release()
    save_json({k: {kk: vv.get("evaluation", {}).get("rows", []) for kk, vv in v.items()}
               for k, v in cv_results.items()},
              os.path.join(cfg.paths.outputs, "cross_validation.json"))
""")

md(r"""
## 30–33. Test evaluation, baseline comparison, confidence intervals and statistical tests

The unit of analysis is the **patient**. Slice-level values are averaged within patient
before any inference, and the bootstrap resamples patients (a cluster bootstrap), because
slices of one patient are strongly correlated and bootstrapping them independently would
understate the standard error by roughly $\sqrt{n_{\text{slices/patient}}}$.

Comparisons are paired — every model saw the same patients and, because the evaluation
dose simulation is deterministic, the same noise realisations. Multiplicity is controlled
with Holm–Bonferroni within each metric family, which controls the family-wise error rate
appropriate to the claim "better than *every* baseline".
""")

code(r"""
from ldctkan.analysis import (
    collect_estimates, run_comparisons, summarise_headline, PRIMARY_METRICS,
    SECONDARY_METRICS,
)
from ldctkan.tables import table_baseline_comparison, table_statistics

estimates = collect_estimates(results, n_boot=cfg.evaluation.bootstrap_n,
                              alpha=cfg.evaluation.bootstrap_alpha, seed=cfg.runtime.seed)
table3 = table_baseline_comparison(
    estimates, PRIMARY_METRICS + SECONDARY_METRICS[:2],
    model_order=[m for m in MODELS if m in estimates],
)
display(Markdown(table3.to_markdown()))
""")

code(r"""
comparisons = run_comparisons(results, reference="pikan", metrics=PRIMARY_METRICS,
                              n_boot=cfg.evaluation.bootstrap_n,
                              alpha=cfg.evaluation.bootstrap_alpha, seed=cfg.runtime.seed)
table5 = table_statistics(comparisons, cfg.evaluation.bootstrap_alpha)
display(Markdown(table5.to_markdown()))
""")

code(r"""
headlines = [h for h in
             (summarise_headline(estimates, comparisons, m) for m in PRIMARY_METRICS)
             if h is not None]
for h in headlines:
    print("*", h.sentence(), "\n")
""")

md(r"""
## 34. Calibration

Classification calibration tools do not apply to a dense regression output, so the
regression analogues are used: interval coverage against nominal (PICP), interval width
(MPIW), the quantile-calibration curve and its area (regression ECE), Gaussian NLL, and
the sparsification error / AUSE.

The variance scale is fitted **on validation data only** — fitting it on test data would
be circular.
""")

code(r"""
from ldctkan.uncertainty import VarianceScaler, evaluate_calibration, sparsification_error
from ldctkan.tables import table_calibration

def collect_errors(model, loader, limit=8):
    errors, sigmas = [], []
    model.eval()
    with torch.no_grad():
        for i, b in enumerate(loader):
            if i >= limit:
                break
            d = study.simulators["val"](b, study.device)
            o = model(d["sino_low"], d["counts"])
            lv = o.get("log_var")
            if not torch.is_tensor(lv):
                return None, None
            errors.append((o["output"].float() - d["image"].float()).cpu())
            sigmas.append(torch.exp(0.5 * lv.float()).cpu())
    return torch.cat(errors), torch.cat(sigmas)

calibration_reports = {}
proposed_ckpt = os.path.join(cfg.paths.checkpoints, f"{cfg.experiment_id}__proposed",
                             "best.pt")
model = build_model("pikan", cfg, study.projector, study.device)
if os.path.exists(proposed_ckpt):
    model.load_state_dict(torch.load(proposed_ckpt, map_location=study.device,
                                     weights_only=False)["model"])

val_err, val_sig = collect_errors(model, study.loaders["val"])
test_err, test_sig = collect_errors(model, study.loaders["test"])
if val_err is not None:
    scaler = VarianceScaler().fit(val_err, val_sig, "val")
    report = evaluate_calibration(test_err, test_sig, scaler)
    report["method"] = "heteroscedastic head"
    report["sparsification"] = sparsification_error(test_err, test_sig)
    calibration_reports["pikan"] = report
    table6 = table_calibration(calibration_reports)
    display(Markdown(table6.to_markdown()))
""")

md(r"""
## 35. Uncertainty analysis

Aleatoric uncertainty comes from the heteroscedastic head; epistemic from MC dropout.
The split is clinically meaningful: aleatoric says *acquire more dose*, epistemic says
*this anatomy is unlike the training data*. Deep-ensemble members, when used, are trained
and evaluated **one at a time** — never resident together on the GPU.
""")

code(r"""
from ldctkan.uncertainty import mc_dropout_predict, tta_predict

unc = mc_dropout_predict(model, data["sino_low"], data["counts"],
                         n_samples=cfg.evaluation.mc_dropout_samples)
err = (unc.mean - data["image"].float()).abs()
print(f"method                     : {unc.method}")
print(f"mean aleatoric sigma       : {unc.aleatoric_var.clamp_min(0).sqrt().mean():.5f}")
print(f"mean epistemic sigma       : {unc.epistemic_var.clamp_min(0).sqrt().mean():.5f}")
print(f"mean total sigma           : {unc.sigma.mean():.5f}")
print(f"mean |error|               : {err.mean():.5f}")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, img, title in (
    (axes[0], unc.mean[0], "posterior mean"),
    (axes[1], unc.aleatoric_var[0].clamp_min(0).sqrt(), "aleatoric sigma"),
    (axes[2], unc.epistemic_var[0].clamp_min(0).sqrt(), "epistemic sigma"),
    (axes[3], err[0], "|error|"),
):
    arr = hu_window(img) if title == "posterior mean" else img.squeeze().detach().cpu()
    im = ax.imshow(arr, cmap="gray" if title == "posterior mean" else "inferno")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    if title != "posterior mean":
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
save_figure(fig, cfg.paths.figures, "fig14_uncertainty_maps")
""")

md(r"""
## 36. Explainability

Three complementary views, chosen for what this architecture actually is:

1. **Learned univariate functions** — a KAN's edge functions *are* its parameters, so
   they can simply be plotted. This is the one interpretability claim no CNN baseline can
   make. The *nonlinearity index* reports how far each learned edge departs from a
   straight line: near zero means the spline capacity went unused there.
2. **Stage decomposition** — how much of each unrolled update came from the physics step
   versus the learned prior. A model whose prior does all the work is a denoiser wearing
   a physics costume, and this measurement exposes that.
3. **Measurement saliency and occlusion** — which detector readings drive a region's
   reconstruction, checkable against the ray geometry.

Cases shown span the full performance range, including failures (Section 41).
""")

code(r"""
from ldctkan.explain import (
    collect_spline_curves, decompose_stages, occlusion_sensitivity, sinogram_saliency,
)
from ldctkan.analysis import figure_spline_curves, figure_stage_decomposition

curves = collect_spline_curves(model, max_modules=4, curves_per_module=4)
print(f"collected {len(curves)} learned univariate functions")
for rec in curves[:6]:
    print(f"  {rec['module']:48s} {rec['kind']:10s} nonlinearity={rec['nonlinearity']:.3f}")
figure_spline_curves(curves, cfg.paths.figures)
""")

code(r"""
decomp = decompose_stages(model, data["sino_low"][:1], data["counts"][:1])
if decomp is not None:
    print("stage  |dc update|   |prox update|   physics share   lambda_t   gate_t")
    for i, share in enumerate(decomp.physics_share()):
        print(f"  {i+1:2d}   {decomp.dc_norms[i]:.6f}     {decomp.prox_norms[i]:.6f}"
              f"      {share:6.3f}       {decomp.step_sizes[i]:.4f}   "
              f"{decomp.gates[i]:.4f}")
    figure_stage_decomposition(decomp, cfg.paths.figures)
""")

code(r"""
from ldctkan.metrics import circular_fov_mask

roi = circular_fov_mask(cfg.geometry.image_size, cfg.geometry.image_size * 0.12,
                        study.device)
sal = sinogram_saliency(model, data["sino_low"][:1], data["counts"][:1], roi)
occ = occlusion_sensitivity(model, data["sino_low"][:1], data["counts"][:1],
                            data["image"][:1],
                            patch_views=max(8, cfg.geometry.n_angles // 8),
                            patch_bins=max(8, cfg.geometry.n_detectors // 8))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].imshow(roi[0, 0].cpu(), cmap="gray"); axes[0].set_title("ROI", fontsize=9)
im1 = axes[1].imshow(sal[0, 0].cpu(), cmap="magma", aspect="auto")
axes[1].set_title("|d output(ROI) / d sinogram|", fontsize=9)
fig.colorbar(im1, ax=axes[1], fraction=0.046)
im2 = axes[2].imshow(occ.cpu(), cmap="magma", aspect="auto")
axes[2].set_title("occlusion sensitivity (view x bin tiles)", fontsize=9)
fig.colorbar(im2, ax=axes[2], fraction=0.046)
for ax in axes[:1]:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
save_figure(fig, cfg.paths.figures, "fig15_measurement_saliency")
print("The saliency should concentrate on the sinusoidal trace of the ROI. If it does "
      "not, the network has stopped using the measurement for that region.")
""")

md(r"""
## 37. Robustness

Every perturbation corresponds to a failure mode the review documents. All are applied at
**inference only**, to models trained on the nominal condition — the question is
generalisation without fine-tuning.

The reconstruction-kernel shift is implemented where a scanner actually implements it: as
the apodisation of the ramp filter, spanning MTF-50 from roughly 0.15 to 0.50
cycles/pixel. Filtering the sinogram or blurring the image would be a weaker and less
honest proxy.
""")

code(r"""
from ldctkan.robustness import (
    KERNEL_PRESETS, default_perturbations, detector_response_shift, detector_gain_drift,
    subsample_views, add_gaussian_noise, gaussian_blur, kernel_variant_geometry,
)
from ldctkan.physics.radon import CTProjector
from ldctkan.metrics import full_metric_suite
from ldctkan.tables import table_robustness
from ldctkan.analysis import figure_robustness

ROBUSTNESS_MODELS = ["pikan", "redcnn", "unet"] if not FAST_MODE else ["pikan", "redcnn"]
perturbations = default_perturbations(cfg.noise)
mask = circular_fov_mask(cfg.geometry.image_size,
                         cfg.geometry.resolved_fov_radius(), study.device)

def eval_under(m, pert, max_batches=4):
    base_proj = m.projector
    if pert.kind == "kernel":
        m.projector = CTProjector(
            kernel_variant_geometry(cfg.geometry, pert.params["kernel"]), study.device
        )
    acc = {}
    with torch.no_grad():
        for i, b in enumerate(study.loaders["test"]):
            if i >= max_batches:
                break
            d = study.simulators["test"](b, study.device,
                                         pert.params.get("dose_fraction"))
            sino = d["sino_low"]
            if pert.kind == "sinogram":
                sino = pert.apply(sino, **pert.params)
            o = m(sino, d["counts"])
            pred = o["output"].float().clamp(0, 1)
            if pert.kind == "image":
                pred = pert.apply(pred, **pert.params).clamp(0, 1)
            for k, v in full_metric_suite(pred, d["image"].float(), mask).items():
                acc.setdefault(k, []).extend(v.tolist())
    m.projector = base_proj
    return {k: float(np.mean(v)) for k, v in acc.items()}

robustness = {}
for name in ROBUSTNESS_MODELS:
    ckpt = os.path.join(cfg.paths.checkpoints, f"{cfg.experiment_id}__" +
                        ("proposed" if name == "pikan" else f"baseline_{name}"), "best.pt")
    m = build_model(name, cfg, study.projector, study.device)
    if os.path.exists(ckpt):
        m.load_state_dict(torch.load(ckpt, map_location=study.device,
                                     weights_only=False)["model"])
    robustness[name] = {p.name: eval_under(m, p) for p in perturbations}
    print(f"{DISPLAY_NAMES[name]:28s} " + "  ".join(
        f"{k}={v.get('psnr', float('nan')):.2f}" for k, v in robustness[name].items()))
    release(m)

table7 = table_robustness(robustness, "psnr")
figure_robustness(robustness, cfg.paths.figures, "psnr")
""")

md(r"""
## 38. External / domain generalisation

Leave-one-site-out: train on one scanner/kernel profile, evaluate on the other **without
fine-tuning**. This directly tests the failure the review calls the clearest
generalisation finding in the literature. The two simulated sites differ in tube output,
electronic noise and reconstruction sharpness — a genuine acquisition shift, not a
relabelling.

No external dataset is invented. If real multi-site data is supplied, the same code runs
on it unchanged.
""")

code(r"""
from ldctkan.analysis import subgroup_table

for s in study.loso_splits:
    print(f"{s.name}: train={len(s.train)} patients, held-out test={len(s.test)} patients, "
          f"fingerprint={s.fingerprint()}")

print("\nPer-site performance on the main split (subgroup analysis):")
site_perf = subgroup_table(results, "site", "psnr")
for m, groups in sorted(site_perf.items()):
    spread = max(groups.values()) - min(groups.values()) if len(groups) > 1 else 0.0
    print(f"  {DISPLAY_NAMES.get(m, m):28s} " +
          "  ".join(f"{k}={v:.3f}" for k, v in groups.items()) +
          f"   spread={spread:.3f} dB")
print("\nA smaller spread means the model transfers better across acquisition profiles.")
print("Full leave-one-site-out training is Tier 2: set RUN_LOSO=True below.")
""")

code(r"""
RUN_LOSO = False
loso_results = {}
if RUN_LOSO:
    from ldctkan.data import filter_records, build_datasets, build_loader
    from ldctkan.pipeline import PlannedRun
    for fold in study.loso_splits:
        parts = {p: filter_records(study.records, getattr(fold, p))
                 for p in ("train", "val", "test")}
        ds = build_datasets(parts, cfg, lesion_inserts=True)
        study.datasets, study.split = ds, fold
        study.loaders = {
            "train": build_loader(ds["train"], cfg.data, shuffle=True, drop_last=True),
            "val": build_loader(ds["val"], cfg.data),
            "test": build_loader(ds["test"], cfg.data),
        }
        loso_results[fold.name] = run_study(
            [PlannedRun(f"pikan_{fold.name}", "proposed", "pikan", 2),
             PlannedRun(f"redcnn_{fold.name}", "baseline", "redcnn", 2)], study, print
        )
        release()
""")

md(r"""
## 39. Ablation study

Every non-trivial component is removed or substituted in turn, with performance **and**
cost recorded for each variant. All variants ran sequentially in Section 28.
""")

code(r"""
from ldctkan.tables import table_ablation

ABL_KEY_MAP = {
    "full": "proposed", "A1_prox_cnn": "A1_prox_cnn", "A2_prox_mlp": "A2_prox_mlp",
    "B_no_data_consistency": "B_no_data_consistency",
    "C_no_sinogram_branch": "C_no_sinogram_branch",
    "D_no_uncertainty": "D_no_uncertainty", "E_stages_2": "E_stages_2",
    "E_stages_4": "E_stages_4", "F_shared_weights": "F_shared_weights",
}
by_run_key = {p["run_key"]: p for p in results.values()}
abl_estimates = collect_estimates(
    {k: v for k, v in results.items() if v["run_key"] in ABL_KEY_MAP.values()},
    n_boot=cfg.evaluation.bootstrap_n, seed=cfg.runtime.seed,
    key_fn=lambda p: p["run_key"],
)
abl_estimates = {
    variant: abl_estimates.get(run_key, {}) for variant, run_key in ABL_KEY_MAP.items()
}
abl_profiles = {"full": profile_map.get("pikan")}

table4 = table_ablation(abl_estimates, abl_profiles, ABLATION_GRID)
display(Markdown(table4.to_markdown()))

print("\nCumulative ablation path:")
for variant, label in ABLATION_PATH:
    est = abl_estimates.get(variant, {})
    psnr = est["psnr"].format(3) if "psnr" in est else "n/a"
    print(f"  {label:28s} PSNR {psnr}")
""")

md(r"""
## 40. Sensitivity analysis

Only variables whose value is genuinely contested are swept — arbitrary hyperparameter
sweeps are excluded on principle and because they would waste the single-GPU budget.
Trials run sequentially (`n_jobs = 1`); no parallel GPU trials anywhere.
""")

code(r"""
for name, spec in SENSITIVITY_GRID.items():
    print(f"{name:18s} values={spec['values']}")
    print(f"{'':18s} {spec['why']}\n")

RUN_SENSITIVITY = False
sensitivity_results = {}
if RUN_SENSITIVITY:
    from ldctkan.pipeline import PlannedRun
    for name, spec in SENSITIVITY_GRID.items():
        for value in spec["values"]:
            key = f"sens_{name}_{value}"
            run = PlannedRun(key, "sensitivity", "pikan", 3,
                             overrides={spec["path"]: value},
                             description=spec["why"])
            sensitivity_results[key] = run_one(run, study, print)
            release()
""")

code(r"""
# Cost sensitivity to the KAN grid size, computed analytically (no training needed):
from ldctkan.complexity import count_macs

for g in SENSITIVITY_GRID["kan_grid_size"]["values"]:
    probe_cfg = cfg.clone(**{"model.kan_grid_size": g})
    m = build_model("pikan", probe_cfg, study.projector, study.device)
    r = count_macs(m, (data["sino_low"][:1], data["counts"][:1]),
                   geometry=cfg.geometry)
    print(f"  G={g:2d}  M={g + cfg.model.kan_spline_order:2d}  "
          f"params={count_parameters(m):>10,}  GFLOPs={r.gflops:8.2f}")
    release(m)
""")

md(r"""
## 41. Error analysis

Failure analysis on the actual outputs. Cases are selected across the whole performance
range — including over-confident failures, the clinically dangerous quadrant — never only
the favourable ones.
""")

code(r"""
from ldctkan.analysis import error_analysis, figure_error_analysis
from ldctkan.explain import select_cases

proposed_payload = by_run_key.get("proposed")
if proposed_payload:
    ea = error_analysis(proposed_payload["evaluation"], "psnr", n_extremes=5)
    print("distribution:", json.dumps(ea["distribution"], indent=2))
    print("\nby site:", json.dumps(ea["by_site"], indent=2))
    print("\nby anatomy:", json.dumps(ea["by_anatomy"], indent=2))
    print("\nby slice position:", json.dumps(ea["by_slice_position"], indent=2))
    print(f"\ncorrelation(quality, predicted sigma) = {ea['quality_vs_uncertainty_r']:.3f}")
    print("  (a strong negative value means the model knows when it is doing badly)")
    print("\nworst cases:")
    for r in ea["worst"]:
        print(f"  {r['patient_id']} slice {r['slice_index']:3d} ({r['site']}, "
              f"{r['anatomy']}): PSNR {r['psnr']:.2f} sigma {r['mean_sigma']:.5f}")
    figure_error_analysis(ea, cfg.paths.figures)

    rows = proposed_payload["evaluation"]["rows"]
    cases = select_cases([r["psnr"] for r in rows], [r["mean_sigma"] for r in rows], k=3)
    print("\ncase selection for the qualitative figure:")
    for label in ("best", "median", "worst", "confident_errors", "uncertain_successes"):
        idx = getattr(cases, label)
        print(f"  {label:20s} " +
              ", ".join(f"{rows[i]['patient_id']}/{rows[i]['slice_index']}" for i in idx))
""")

md(r"""
## 42. Computational benchmark

Measured on this device. On the target hardware every number in Table 8 refers to a
single RTX 5090; peak VRAM must stay under the 22.4 GB ceiling.
""")

code(r"""
epoch_seconds, total_seconds = {}, {}
for payload in results.values():
    hist = payload.get("history")
    if not hist or not hist.get("epochs"):
        continue
    ep = [e["seconds"] for e in hist["epochs"]]
    epoch_seconds[payload["model"]] = float(np.mean(ep))
    total_seconds[payload["model"]] = float(hist["total_seconds"])

table8 = table_computational(profiles, epoch_seconds, total_seconds)
display(Markdown(table8.to_markdown()))

peak = max((p.peak_vram_train_gb for p in profiles), default=0.0)
if info.available:
    ceiling = info.total_vram_gb * 0.70
    print(f"\nhighest measured training peak: {peak:.2f} GB "
          f"({'within' if peak <= ceiling else 'ABOVE'} the {ceiling:.2f} GB ceiling)")
""")

md(r"""
## 43. Publication figures
""")

code(r"""
from ldctkan.analysis import (
    figure_calibration, figure_efficiency_tradeoff, figure_learning_curves,
    figure_metric_comparison, figure_qualitative,
)

histories = {p["model"]: p["history"] for p in results.values() if p.get("history")}
if histories:
    figure_learning_curves(histories, cfg.paths.figures)
figure_metric_comparison(estimates, cfg.paths.figures, PRIMARY_METRICS)
figure_efficiency_tradeoff(estimates, profile_map, cfg.paths.figures, "psnr")
if calibration_reports:
    figure_calibration(calibration_reports, cfg.paths.figures)

predictions = {}
for payload in results.values():
    path = payload["evaluation"].get("predictions_file")
    if path and os.path.exists(path) and payload["run_key"] in (
        "proposed", "baseline_redcnn", "baseline_unet", "A1_prox_cnn"
    ):
        predictions[payload["model"]] = torch.load(path, weights_only=False)
if predictions:
    figure_qualitative(predictions, cfg.paths.figures, case_index=0)

print("figures written:")
for f in sorted(os.listdir(cfg.paths.figures)):
    if f.endswith(".png"):
        print("  ", f)
""")

md(r"""
## 39 & 44. High-impact paper comparison, and the publication tables

Table 9 places the proposed design against the prior studies the review identifies, and
Table 10 states exactly how each recurring limitation is answered here. Everything is
exported as CSV and LaTeX (plus Excel when `openpyxl` is installed).
""")

code(r"""
from ldctkan.tables import (
    export_all, table_cohort, table_gap_responses, table_prior_studies,
)
from ldctkan.literature import coverage_summary

print("coverage across the tabulated prior studies:",
      json.dumps(coverage_summary(), indent=2))
display(Markdown(table_prior_studies().to_markdown()))
display(Markdown(table_gap_responses().to_markdown()))

table1 = table_cohort(stats, split_summary(study.records, study.split),
                      cfg.data.cohort, cfg.geometry, cfg.noise)
tables = [gap_table, table_prior_studies(), table_gap_responses(),
          table1, table2, table3, table4, table5, table8]
if calibration_reports:
    tables.append(table6)
tables.append(table7)

written = export_all(tables, cfg.paths.tables)
for name, paths in written.items():
    print(f"{name:30s} -> {', '.join(sorted(paths))}")
""")

md(r"""
## 45. Result interpretation

Generated from the actual outputs. Losses are reported as plainly as wins — if the
parameter-matched CNN control matches or beats the proposed model, that appears here.
""")

code(r"""
from ldctkan.analysis import write_interpretation

notes = [
    f"Cohort: {cfg.data.cohort}. "
    + ("SYNTHETIC verification cohort — these numbers verify that the pipeline runs "
       "correctly and must not be reported as scientific findings."
       if cfg.data.cohort == "synthetic" else
       "Real cohort; numbers are reportable under the stated protocol."),
    f"Split fingerprint {study.split.fingerprint()}; "
    f"{len(study.split.test)} test patients, "
    f"{len(study.datasets['test'])} test slices.",
    f"Adjoint dot-product test {adjoint_err:.2e}: the physics operator pair is matched, "
    "so the data-consistency step is a true descent direction.",
    "Statistical inference is at the patient level throughout (cluster bootstrap, "
    "paired Wilcoxon, Holm correction within each metric family).",
]
if FAST_MODE:
    notes.append(
        "FAST_MODE was enabled: reduced geometry, cohort and schedule. Re-run with "
        "LDCTKAN_FAST=0 for the full study."
    )

path = write_interpretation(headlines, comparisons,
                            os.path.join(cfg.paths.outputs, "interpretation.md"), notes)
print(open(path).read())
""")

md(r"""
## 46. Limitations

Stated as a reviewer would state them, not as a formality.

1. **Cohort.** When run on the shipped synthetic cohort, this pipeline verifies
   correctness only. Its phantoms are anatomically structured but far simpler than real
   patients, and no conclusion about clinical performance can be drawn from them. The
   headline claim requires the Mayo Grand Challenge data or an equivalent real cohort.
2. **Dose simulation.** The forward model is monoenergetic with Poisson + Gaussian
   statistics. It omits beam hardening, scatter, bowtie filtration and detector
   cross-talk. Real low-dose data is preferable where available; the pipeline accepts it.
3. **2-D reconstruction.** The reviewed literature is overwhelmingly 2-D and this study
   follows it, so through-plane correlation is not exploited and 3-D methods are out of
   scope.
4. **No reader study.** Task-based detectability with a non-prewhitening model observer
   is a proxy for human detection performance, not a substitute for it. The review is
   explicit that prospective multi-reader validation remains absent from the whole field,
   and this work does not close that gap.
5. **Parameter matching is approximate.** The matched CNN control lands within a few
   percent of PIKAN-Net's parameter count, limited by the width grid. Parameter count is
   also an imperfect proxy for capacity across operator families.
6. **KAN cost.** A KAN convolution costs $(G+k+1)\times$ a plain convolution. Confining
   KAN operators to coarse resolutions controls this, but the proposed model remains more
   expensive per forward pass than an image-domain denoiser; Table 8 reports the price.
7. **Single-institution geometry.** One acquisition geometry is used throughout. The
   leave-one-site-out test varies dose, noise and kernel, but not detector layout or
   vendor reconstruction pipeline.
8. **Uncertainty scope.** MC dropout and a heteroscedastic head capture a limited notion
   of epistemic uncertainty. A full sequential deep ensemble is implemented but is Tier 3.
""")

md(r"""
## 47. Reproducibility summary
""")

code(r"""
summary = {
    "experiment_id": cfg.experiment_id,
    "cohort": cfg.data.cohort,
    "split_fingerprint": study.split.fingerprint(),
    "config_hash": ldctkan.env.config_hash(cfg.to_dict()),
    "seed": cfg.runtime.seed,
    "seeds_run": list(cfg.runtime.seeds),
    "python": env.python,
    "torch": env.torch,
    "cuda": env.cuda_version,
    "cudnn": env.cudnn_version,
    "gpu": env.gpu_name,
    "git_hash": env.git_hash,
    "packages": env.packages,
    "n_runs": len(results),
    "adjoint_error": adjoint_err,
    "projector_sigma_max": sigma_max,
    "fast_mode": FAST_MODE,
}
save_json(summary, os.path.join(cfg.paths.outputs, "reproducibility.json"))
print(json.dumps(summary, indent=2))
""")

md(r"""
## 48. Export all results

Everything needed to reproduce or audit the study is now on disk:

```text
results/      per-run JSON (config, history, per-slice metrics), interpretation,
              environment, reproducibility summary, integrity scan, batch calibration
splits/       manifest + fingerprinted split files (main, LOSO folds)
checkpoints/  best.pt, last.pt, history.json per run — resume-capable
predictions/  saved reconstructions, references and uncertainty maps
figures/      PNG (300 dpi) + PDF + SVG
tables/       CSV + LaTeX (+ XLSX when openpyxl is installed)
```
""")

code(r"""
manifest = {}
for directory in (cfg.paths.outputs, cfg.paths.splits, cfg.paths.figures,
                  cfg.paths.tables, cfg.paths.predictions, cfg.paths.checkpoints):
    if not os.path.isdir(directory):
        continue
    entries = []
    for root, _, files in os.walk(directory):
        for f in sorted(files):
            p = os.path.join(root, f)
            entries.append({"path": os.path.relpath(p, cfg.paths.project_root),
                            "bytes": os.path.getsize(p)})
    manifest[directory] = entries
    print(f"{directory:16s} {len(entries):4d} files  "
          f"{sum(e['bytes'] for e in entries) / 1e6:8.2f} MB")

save_json(manifest, os.path.join(cfg.paths.outputs, "artifact_manifest.json"))
print("\nartifact manifest written.")
""")

md(r"""
## 49. Final reviewer check

**IEEE TMI reviewer — novelty, technical depth, baselines, ablations, statistics.**
The contribution is a controlled test of a paradigm the field has never evaluated, not a
module bolted onto a U-Net. The physics layer uses a numerically matched adjoint (verified
to <1e-5) with a Lipschitz-normalised step, so the unrolled iteration is a genuine
proximal-gradient scheme rather than a residual stack. Eight baselines span analytic,
classical iterative, CNN, GAN and transformer families. The critical control — a CNN prox
widened to the same parameter budget — is included, so "the KAN just has more parameters"
is answered rather than deflected. *Remaining weakness:* one geometry, one cohort.

**Medical Image Analysis reviewer — clinical relevance, validation, generalisation,
reproducibility.** Endpoints include task-based detectability, NPS and MTF, not only PSNR.
Robustness spans dose, kernel, detector response, gain drift and sparse views, all
inference-only. Splits are patient-level with fingerprinted files and tamper detection.
*Remaining weakness:* no prospective or reader validation — acknowledged in Section 46 and
consistent with the review's finding that the whole field lacks it.

**Clinical AI reviewer — leakage, patient-level design, endpoints, calibration,
subgroups.** Four leakage checks run before training and again before evaluation.
Normalisation uses fixed physical constants, so no training statistics leak into test.
Uncertainty is decomposed and calibrated, with the variance scale fitted on validation
only. Subgroup performance is reported by site, anatomy and slice position, and the
over-confident-failure quadrant is shown explicitly. *Remaining weakness:* the synthetic
cohort has no demographics, so demographic subgroup analysis is unavailable until real
data is supplied.

**Reproducibility reviewer — splits, code structure, seeds, configuration, environment,
traceability.** Algorithms live in a unit-tested package, not in notebook cells. Split
files carry fingerprints and are rejected if edited. Every result file carries its config
hash, split fingerprint, seed and environment record. The notebook itself is generated
from `tools/build_notebook.py`, so it cannot drift from the package. *Remaining weakness:*
full determinism is off by default because it costs 10–25 % throughput; the multi-seed
protocol reports the residual spread instead.
""")

# ======================================================================================
NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "notebooks/research_pipeline.ipynb"
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    for cell in NOTEBOOK["cells"]:
        cell["source"] = [line + "\n" for line in cell["source"][:-1]] + \
                         [cell["source"][-1]] if cell["source"] else []
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(NOTEBOOK, fh, indent=1)
    n_code = sum(1 for c in NOTEBOOK["cells"] if c["cell_type"] == "code")
    n_md = len(NOTEBOOK["cells"]) - n_code
    print(f"wrote {out}: {len(NOTEBOOK['cells'])} cells ({n_md} markdown, {n_code} code)")
