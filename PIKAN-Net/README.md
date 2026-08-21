# PIKAN-Net — a physics-informed Kolmogorov–Arnold network for low-dose CT reconstruction

A complete, single-GPU research pipeline: document-derived design, full implementation,
patient-level evaluation, statistical inference, calibration, robustness, ablation,
interpretability, and manuscript-ready figures and tables.

Everything here is derived from the attached systematic review of 135 studies on deep
learning for low-dose CT (LDCT) reconstruction. The review's central finding is that
**no study in the evidence base has evaluated Kolmogorov–Arnold Networks in this problem
at all**, and that physics-informed data consistency — which the same evidence credits
with cross-scanner robustness — is absent from the large majority of reviewed methods.
This repository is the controlled experiment that finding calls for.

**[`docs/DESIGN_SUMMARY.md`](docs/DESIGN_SUMMARY.md)** is the decision record: research
context, gap, hypothesis, architecture, baselines, ablations, evaluation, statistics,
execution strategy, VRAM budget and the experiment tiers — each traced to the evidence
that forced it.

---

## The claim, and how it is tested

> Replacing the learned proximal operator of a physics-informed unrolled reconstruction
> with a **Kolmogorov–Arnold operator** — learnable univariate spline functions on the
> network's edges rather than fixed activations — improves the noise-suppression /
> detail-preservation trade-off at matched parameter budget, matched physics and matched
> training protocol, with better-calibrated predictive uncertainty.

The hypothesis is **falsified** if the parameter-matched CNN control
(`unrolled_cnn_matched`) matches or beats PIKAN-Net on the co-primary endpoints after
Holm correction. That outcome is reported by `write_interpretation()` exactly as readily
as a positive one; nothing in the analysis code favours the proposed model.

---

## Architecture

Proximal gradient descent on the penalised weighted least-squares objective

```
x̂ = argmin_x  ½‖Ax − y‖²_W + γ R(x)
```

unrolled into `T` stages, each one physics step followed by one learned proximal step:

```
x^(t+½) = x^(t) − λ_t · α · Aᵀ W ( A μ(x^(t)) − ŷ )        # data consistency
x^(t+1) = x^(t+½) + g_t · P_t( x^(t+½), x₀, h_t )          # learned KAN prox
```

with `μ(x) = αx + β` mapping normalised HU to linear attenuation, `W = diag(I)` the
photon-count weights, and `λ_t` a learned step normalised by `α²σ²_max(A)` so **every
physics step is provably non-expansive**.

| Component | Gap it answers | Ablation |
|---|---|---|
| KAN proximal operator | No KAN evaluated in any of 135 studies | `A1_prox_cnn`, `A2_prox_mlp`, `A4_prox_cnn_matched` |
| Matched-adjoint data consistency | Physics decoupled from the prior; documented cross-kernel failure | `B_no_data_consistency` |
| Sinogram restoration branch | Sinogram-domain fidelity rare despite dual-domain benefit | `C_no_sinogram_branch` |
| Heteroscedastic head + MC dropout | Uncertainty in 1/135 studies, calibration in 0 | `D_no_uncertainty` |
| Learned step sizes and gates | Unrolled depth usually hand-fixed | `E_stages_*`, `F_shared_weights` |

### Why the physics is exact, not decorative

`ldctkan.physics.radon.CTProjector` implements a ray-driven fan-beam / parallel-beam
forward operator **and its exact adjoint** — the transposed bilinear scatter, not a
pixel-driven approximation. `test_adjoint_is_exact` asserts
`|⟨Ax,y⟩ − ⟨x,Aᵀy⟩| / |⟨Ax,y⟩| < 1e-5`; the measured value is `0.0` for parallel beam and
`8e-8` for fan beam. Mismatched projector/back-projector pairs are a classical source of
drift in unrolled networks, and a data-consistency step built on one is not a descent
direction.

FBP is validated quantitatively rather than visually: reconstructing a disc of known
attenuation returns **1.00018** (fan) and **0.99990** (parallel) against a true value of
1.0, with background bias below `1e-4`.

---

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 5090 = sm_120
pip install -r requirements.txt

pytest -q                                        # 97 tests, ~4 min on CPU
python scripts/run_study.py --fast               # end-to-end verification run
python scripts/run_study.py                      # full study (single GPU)
jupyter lab notebooks/research_pipeline.ipynb    # the same pipeline, narrated
```

The notebook is **generated** by `tools/build_notebook.py`, so it cannot drift away from
the package. Regenerate it after changing the pipeline.

---

## Data

The pipeline runs out of the box on a physics-grounded **synthetic verification cohort**:
anatomically structured abdominal and thoracic phantoms with realistic HU values,
multiple slices per patient, two simulated scanner sites, and low-contrast lesions with
known ground-truth position and contrast (which is what makes the task-based
detectability endpoint computable at all).

> **The synthetic cohort verifies that the pipeline is correct. It is not evidence about
> clinical performance.** Every artefact generated from it is stamped
> `cohort=synthetic`, and Section 45 of the notebook says so in the interpretation text.

For real data, point the config at it — nothing else changes:

| `cohort` | Layout |
|---|---|
| `mayo_dicom` | `root/<patient>/{full_1mm,quarter_1mm}/*.dcm` (AAPM/Mayo Grand Challenge) |
| `nifti` | `root/**/<patient>.nii[.gz]`, every axial slice becomes a record |
| `npy` | `root/**/<patient>_<index>.npy` in Hounsfield units |
| `synthetic` | generated, no files needed |

```yaml
data:
  cohort: mayo_dicom
  root: /path/to/Mayo-LDCT
```

Low-dose measurements are simulated through the forward model with Poisson photon
statistics plus Gaussian read-out noise, `Ĩ ~ Poisson(I₀e^{−p}) + N(0, σ²_e)`, so the
dose level is controlled physically through `I₀` and the PWLS weights `W = diag(I)` come
out of the same simulation rather than being assumed.

---

## Baselines

Selected from the review, not chosen freely. All train on the same patient split,
preprocessing, resolution, augmentation policy, optimiser schedule, early-stopping rule
and evaluation endpoint. **No baseline is deliberately weakened.**

| Model | Why it is in the comparison |
|---|---|
| `fbp` | The analytic reference every reviewed study reports against |
| `sart_tv` | Classical iterative arm (PWLS-TV / SART+TV) — the non-learned physics control |
| `dncnn` | Residual CNN denoiser used for ultra-low-dose CT and cross-dose transfer |
| `redcnn` | The single most frequently reproduced LDCT baseline in the review |
| `unet` | Second most common architecture family |
| `edcnn` | Edge-enhanced dense CNN — the detail-preservation-oriented CNN |
| `ctformer` | CNN + windowed self-attention (the HybridFormer/CTformer class) |
| `wganvgg` | Adversarial arm with dual image/gradient critics (DU-GAN style) |
| `unrolled_cnn` / `unrolled_mlp` | Operator controls: identical physics and topology, CNN or MLP prox |
| `unrolled_cnn_matched` | Operator control at an **equal parameter budget** |

`src/ldctkan/literature.py` carries the structured comparison against the prior studies
the review identifies (Table 9) and, more usefully, the explicit
limitation → response mapping (Table 10). Across the 13 tabulated studies: **1** performs
any external validation, **2** offer any explainability, **2** report uncertainty, **0**
assess its calibration, and **0** evaluate a KAN.

---

## Evaluation

**The unit of analysis is the patient, never the slice.** Adjacent slices of one patient
correlate at *r* > 0.99 in this cohort, so slice-level bootstrapping would understate the
standard error by roughly `√(slices per patient)`. Every resampling routine draws
*patients* with replacement and carries all their slices (a cluster bootstrap).

- **Co-primary:** PSNR, SSIM, and non-prewhitening matched-filter detectability `d′`
- **Detail preservation:** GMSD, edge-preservation index, HFEN
- **Physical:** noise power spectrum peak frequency, MTF-50
- **Quantitative:** RMSE and MAE in Hounsfield units
- **Inference:** BCa cluster bootstrap CIs, paired Wilcoxon signed-rank (exact for
  `n ≤ 50`, including under ties), Holm–Bonferroni within each metric family, `d_z` and
  Cliff's δ
- **Calibration:** PICP, MPIW, regression ECE, Gaussian NLL, AUSE, with a variance scale
  fitted **on validation data only**

Task-based and physical metrics are not decoration: the review states plainly that
evaluation is *"overwhelmingly restricted to pixel-fidelity metrics … which imperfectly
correlate with diagnostic utility"*, and a model can win on PSNR purely by over-smoothing
— the documented failure mode of several reviewed CNNs.

The statistical module is verified against SciPy to machine precision
(`test_wilcoxon_matches_the_exact_distribution`, and a direct comparison across
`n ∈ {8, 18, 25, 40, 50, 80}`).

---

## Leakage prevention

Four checks run before training **and again** before evaluation; `prepare_study` refuses
to continue if any fails.

```python
assert_no_patient_overlap(split)          # no patient in two partitions
assert_no_duplicate_overlap(...)          # no near-duplicate image spanning partitions
assert_no_longitudinal_leakage(...)       # repeat scans of one subject stay together
assert_all_slices_assigned(...)           # every slice assigned exactly once
```

Split files carry a SHA-256 fingerprint and are **rejected if edited after writing**.
Duplicate detection distinguishes *within-patient* near-duplicates (expected in a
contiguous stack, harmless under a patient-level split) from *cross-patient* ones (a
genuine leak) — flagging the former as problems would train the reader to ignore the
check.

Normalisation uses fixed physical constants (−1024, 3071 HU), not training-set
statistics, so no preprocessing statistic leaks from train to test.

---

## Single-GPU contract

**One NVIDIA RTX 5090 (32 GB). No exceptions.**

- 30 % of VRAM stays reserved → working budget `32 × 0.68 ≈ 21.8 GB`, hard ceiling 22.4 GB
- `calibrate_batch_size()` measures the real forward+backward peak, doubles the batch
  while it fits, handles CUDA OOM gracefully, and derives the gradient-accumulation
  factor that restores the target effective batch
- BF16 autocast (FP16 + `GradScaler` as the documented pre-Ampere fallback), TF32,
  activation checkpointing per unrolled stage, fused AdamW, `set_to_none=True`,
  `pin_memory`, `persistent_workers`, `non_blocking` transfers
- Every experiment — baselines, ablations, seeds, CV folds, ensemble members — runs
  **sequentially**, with `release()` between runs. One model on the GPU at a time.
- `assert_single_gpu()` raises if a `torch.distributed` process group is ever
  initialised or if an inherited `WORLD_SIZE > 1` is detected

There is no `DataParallel`, `DistributedDataParallel`, `torchrun`, DeepSpeed, FSDP or
Horovod anywhere in this repository.

---

## Complexity

Measured on the reference configuration (256×256 grid, 512 views, 448 detector bins,
269 samples/ray, batch 1). MACs **include the CT projector**, which most profilers skip
entirely and which is a large share of an unrolled model's cost. FLOPs = 2 × MACs.

| Model | Params | GFLOPs/slice | Physics share |
|---|---:|---:|---:|
| FBP | 0 | 0.27 | 100 % |
| SART-TV (30 iter) | 0 | 0.27 | 100 % |
| EDCNN | 86 693 | 11.6 | 2.4 % |
| CTformer | 229 969 | 17.0 | 1.6 % |
| DnCNN | 556 097 | 72.9 | 0.4 % |
| RED-CNN | 1 848 865 | 216.8 | 0.1 % |
| U-Net | 17 464 945 | 54.4 | 0.5 % |
| Unrolled-CNN (same width) | 5 606 469 | 118.2 | 5.2 % |
| **PIKAN-Net (proposed)** | **54 270 021** | **760.3** | 0.8 % |
| Unrolled-CNN (parameter-matched) | 54 575 071 | 1 092.9 | 0.6 % |

Analytic cost, in terms a reader can extrapolate (`n` grid, `A` views, `S` bins, `N_t`
samples/ray, `T` stages, `C` prox width, `M = G + k`):

| Operator | Time | Memory (chunked) |
|---|---|---|
| `project` / `backproject` | `O(A·S·N_t)` | `O(A_c·S·N_t)` |
| `fbp` | `O(A·S·log S + A·n²)` | `O(A_c·n²)` |
| KAN convolution | `(M+1)×` a plain convolution | `O(H·W·C_in·M)` |
| PIKAN-Net forward | `O(T·(A·S·N_t + n²C²))` | `O(1)` in `T` with checkpointing |

**Three honest observations from this table.**

1. PIKAN-Net is a *large* model — 54 M parameters — because a KAN edge carries `M = G+k`
   spline coefficients where a convolution carries one, and unrolling with unshared
   weights multiplies that by `T`. This is exactly why the parameter-matched control
   exists, and why `F_shared_weights` (which cuts parameters ~6×) is in the ablation grid.
   A win over RED-CNN alone would be capacity-confounded; a win over
   `unrolled_cnn_matched` would not be.
2. Parameter matching and FLOP matching are **not** the same thing. Widening the CNN
   control to 54.6 M parameters pushes it to 1 093 GFLOPs — *more* expensive than
   PIKAN-Net's 760. The KAN buys parameters more cheaply in compute than width does.
3. KAN operators are confined to the two coarse levels of the proximal block (H/2, H/4),
   where the basis tensor is 4× and 16× smaller. Running them at full resolution is what
   makes naive KAN image models intractable.

**On making the KAN affordable.** A B-spline of order `k` has compact support: at most
`k+1` bases are non-zero at any point, regardless of `G`. Materialising the full
`(…, G+k)` basis tensor — the obvious implementation, and the one the reference
`bspline_basis` uses — wastes a factor of `(G+k)/(k+1)` in arithmetic and, far more
importantly on real hardware, in memory traffic. `bspline_compact` evaluates only the
non-zero bases with the local Cox–de Boor recursion, exploiting uniform knots so every
denominator collapses to an integer. Measured on CPU at the reference configuration:

| Operator | Dense recursion | Compact support | Speedup |
|---|---:|---:|---:|
| `KANConv2d` 64→64 @ 32×32 | 289 ms | 8.6 ms | **34×** |
| `KANConv2d` 32→32 @ 64×64 | 293 ms | 17.4 ms | **17×** |
| `SplineActivation2d` @ (2,16,256,224) | 732 ms | 155 ms | **4.7×** |
| Full PIKAN-Net training step | 69.6 s | 4.4 s | **16×** |

The two implementations are asserted numerically identical everywhere — inside the grid,
outside it, and at the boundaries — by
`test_compact_support_path_equals_the_reference`.

Latency in the table above was measured on CPU for verification. On the target RTX 5090
the same code reports GPU latency, throughput and peak VRAM; `results/` carries whichever
device actually ran.

---

## Layout

```
LDCT-KAN/
├── docs/DESIGN_SUMMARY.md              # the authoritative design decision record
├── notebooks/research_pipeline.ipynb   # the narrated pipeline (generated)
├── tools/build_notebook.py             # regenerates the notebook
├── scripts/run_study.py                # headless end-to-end runner
├── config.yaml                         # the reference configuration
├── requirements.txt
├── src/ldctkan/
│   ├── config.py          typed config, geometry validation, geometry scaling
│   ├── env.py             seeding, environment capture, experiment identity
│   ├── gpu.py             single-GPU plan, VRAM budget, batch calibration
│   ├── physics/           ray geometry, projector + exact adjoint, FBP, dose simulation
│   ├── data/              synthetic cohort, discovery, integrity, splits, transforms
│   ├── models/            KAN primitives, prox blocks, PIKAN-Net, baselines, registry
│   ├── losses.py          Charbonnier + SSIM + gradient + PWLS + NLL, GAN losses
│   ├── metrics.py         pixel, structural and task-based image quality
│   ├── engine.py          Trainer: AMP, accumulation, checkpointing, resume, early stop
│   ├── stats.py           cluster bootstrap, exact Wilcoxon, Holm/BH, effect sizes
│   ├── uncertainty.py     MC dropout, TTA, sequential ensembles, calibration
│   ├── explain.py         learned splines, stage decomposition, saliency, case selection
│   ├── robustness.py      dose/kernel/detector/sparse-view stress battery
│   ├── complexity.py      MAC counter (incl. projector), analytic cost, profiling
│   ├── figures.py         Figures 1–4 (workflow, architecture, KAN block, evaluation)
│   ├── tables.py          Tables 1–8, CSV + LaTeX + XLSX
│   ├── analysis.py        aggregation, inference, error analysis, result figures
│   ├── pipeline.py        gap-to-design matrix, ablation grid, tiers, execution plan
│   └── runner.py          sequential study execution
├── tests/                 97 tests: physics, KAN, models, data, leakage, stats,
│                          metrics, calibration, and end-to-end integration
├── splits/  checkpoints/  logs/  predictions/  figures/  tables/  results/
└── statistical_tests/          all generated; only results/reference_complexity_profile.json
                                is committed, as the measured reference at 256 px
```

---

## Reproducibility

Every result file carries its config hash, split fingerprint, seed and full environment
record (Python, package versions, OS, CUDA, cuDNN, GPU, git hash). Checkpoints store
model, optimiser, scheduler, scaler, epoch, best metric, config and seed, and training
resumes from `last.pt` automatically.

Determinism is **off** by default because deterministic cuDNN kernels cost 10–25 %
throughput on this workload; seeds alone make runs reproducible up to kernel-level
non-determinism, and the multi-seed protocol (`runtime.seeds`) reports the residual
spread rather than hiding it.

---

## Limitations

Stated as a reviewer would state them, not as a formality. The full list is Section 46 of
the notebook; the load-bearing ones:

1. **The shipped cohort is synthetic.** It verifies correctness. The headline claim
   requires the Mayo Grand Challenge data or an equivalent real cohort.
2. **The forward model is monoenergetic.** No beam hardening, scatter, bowtie filtration
   or detector cross-talk. Real low-dose acquisitions are preferable where available.
3. **2-D only**, following the reviewed literature; through-plane correlation is unused.
4. **No reader study.** Model-observer detectability is a proxy for human detection, not
   a substitute. The review is explicit that prospective multi-reader validation is
   missing from the entire field, and this work does not close that gap.
5. **Parameter matching is approximate** (within a few percent, limited by the width
   grid), and parameter count is an imperfect proxy for capacity across operator families.
6. **One acquisition geometry.** Leave-one-site-out varies dose, noise and reconstruction
   kernel, but not detector layout or vendor pipeline.
