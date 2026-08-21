# Authoritative design summary

Every decision below was determined from the attached documents — the systematic review
of 135 studies on deep learning for low-dose CT reconstruction, and the single-GPU
methodology specification. No alternatives are offered; this is the design.

---

## 1. Research context extracted from documents

| Item | Extracted value |
|---|---|
| Clinical problem | Radiation-dose reduction in diagnostic CT without loss of diagnostic image quality |
| Modality | X-ray CT, 2-D axial reconstruction |
| Task | Dense regression — reconstruct a routine-dose image from a low-dose acquisition |
| Dimensionality | 2-D slices (the reviewed literature is overwhelmingly 2-D; 3-D appears in isolated studies) |
| Benchmark cohort | NIH-AAPM-Mayo Clinic Low-Dose CT Grand Challenge (dominant), plus UIH, TCIA, LoDoPaB |
| Anatomy | Adult abdomen (dominant) and chest; head, cardiac, dental CBCT, micro-CT each appear once |
| Dose levels | Quarter dose is the benchmark standard; the review's own recommendation asks for 10 %, 25 %, 50 % |
| Patient structure | Multiple contiguous axial slices per patient → splits must be patient-level |
| Site / scanner | Single-vendor validation dominates; cross-kernel generalisation is a documented failure |
| Reported metrics | PSNR and SSIM almost universally; task-based endpoints in a small subset |
| Best reported results | ~1 dB for incremental architectures; >8 dB at ultra-low dose vs. the low-dose input |
| Uncertainty | Present in 1 of 135 studies; calibration of that uncertainty in none |
| Explainability | Rare; mostly attention visualisation |

**Conflict found, and how it was resolved.** The review reports PSNR spanning 30–45 dB for
methods evaluated on nominally the same benchmark. Those numbers are not comparable —
they use different HU normalisation ranges, different dose simulations and different
crops. This pipeline therefore does **not** compare against literature-reported numbers;
it reproduces the baselines under one identical protocol and compares within it.

**Assumption, marked explicitly.** The Mayo data requires a data-use agreement and cannot
be redistributed, so the pipeline ships a physics-grounded synthetic verification cohort.
Every artefact from it is stamped `cohort=synthetic`. Real data changes only the config.

---

## 2. Main research gap

> No study in the 135-paper evidence base evaluates Kolmogorov–Arnold Networks in low-dose
> CT reconstruction, in any form — standalone, or hybridised with CNNs, Transformers or
> physics modules.

The review states it directly: *"The most consequential gap identified across all 135
included studies is the complete absence of Kolmogorov–Arnold Networks."*

Because the gap is an absence of evidence rather than a deficiency of one method, the
required response is a **controlled comparison**, not a new module bolted onto a U-Net.

---

## 3. Supporting gaps

1. **Physics is decoupled from the learned prior.** *"The large majority of included
   studies operate exclusively in the image domain … without explicit physics
   constraints."* True iterative unrolling that links the measurement model to the learned
   regulariser is rare. Consequence: documented failure to generalise across
   reconstruction kernels and dose levels.
2. **Sinogram-domain fidelity is rare** despite documented dual-domain benefit.
3. **No calibrated predictive uncertainty.** Uncertainty in 1/135 studies, calibration in 0.
4. **Pixel-fidelity metrics stand in for diagnostic value.** *"Evaluation is overwhelmingly
   restricted to pixel-fidelity metrics — PSNR and SSIM — which are acknowledged to
   imperfectly correlate with diagnostic utility."* A model can win on PSNR purely by
   over-smoothing — the documented failure mode of several reviewed CNNs.
5. **Narrow validation.** Single benchmark, single scanner, rare cross-anatomy testing.
6. **Claims made without inferential support.** Statistical significance frequently
   unreported; reader studies underpowered.

---

## 4. Final scientific hypothesis

```text
Primary Gap:
    KANs have never been evaluated for LDCT reconstruction, and physics-informed data
    consistency — which the same evidence credits with cross-scanner robustness — is
    absent from most reviewed methods.

Why Existing Methods Are Insufficient:
    Image-domain CNN, GAN and Transformer denoisers learn a fixed-activation mapping from
    a noisy reconstruction to a clean one. They therefore (i) cannot exploit the
    measurement model, which is why they fail across kernels and dose levels; (ii) are
    driven by pixel losses that reward over-smoothing; and (iii) emit a point estimate
    with no statement of confidence.

Scientific Hypothesis:
    Replacing the learned proximal operator of a physics-informed unrolled reconstruction
    with a Kolmogorov–Arnold operator — learnable univariate spline functions on the
    network's edges rather than fixed activations — improves the noise-suppression /
    detail-preservation trade-off at matched parameter budget, matched physics and
    matched training protocol, with better-calibrated predictive uncertainty.

Falsification:
    The hypothesis is falsified if the parameter-matched CNN control
    (unrolled_cnn_matched) matches or beats PIKAN-Net on the co-primary endpoints after
    Holm correction. write_interpretation() reports that outcome as readily as a positive
    one; nothing in the analysis code favours the proposed model.
```

---

## 5. Final proposed architecture

**PIKAN-Net** — proximal gradient descent on the penalised weighted least-squares
objective, unrolled into `T = 6` stages:

```
x̂ = argmin_x  ½‖Ax − y‖²_W + γ R(x)

x^(t+½) = x^(t) − λ_t · α · Aᵀ W ( A μ(x^(t)) − ŷ )     data consistency
x^(t+1) = x^(t+½) + g_t · P_t( x^(t+½), x₀, h_t )       learned KAN prox
```

- `μ(x) = αx + β` maps normalised HU to linear attenuation (an affine map, so the
  projector never needs a nonlinear inverse).
- `W = diag(I)` are the photon counts from the same simulation that produced `y`.
- `λ_t = softplus(·) / (α²σ²_max(A))` — normalising by the operator's squared Lipschitz
  constant makes every physics step **provably non-expansive** for any learned step size
  in the stable range, so the unrolled iteration cannot diverge.
- `P_t` is a 3-level U-shaped proximal block. KAN operators sit at the two coarse levels
  (H/2, H/4) where the basis tensor is 4× and 16× smaller; the full-resolution level is
  convolutional in every variant, so the operator comparison stays controlled.
- A photon-statistics-conditioned sinogram branch produces `ŷ` from `y`.
- A heteroscedastic head emits per-pixel `log σ²`; MC dropout supplies the epistemic term.

**Why not the alternatives.** A diffusion prior answers a different question (perceptual
sampling) and its inference cost is incompatible with the single-GPU budget. A pure
transformer is already the strongest non-physics baseline. An adversarial objective is
represented by the WGAN-VGG baseline but excluded from the proposed model, because the
review's evidence for GAN losses concerns perceptual appearance, not the endpoints under
test.

---

## 6. Architecture components and their gap-based justification

| Component | Evidence / gap | Function | Expected benefit | Ablation |
|---|---|---|---|---|
| KAN proximal operator | No KAN in any of 135 studies | Learnable univariate spline functions inside the regulariser | Better bias–variance trade-off on low-contrast structure; plottable learned functions | `A1_prox_cnn`, `A2_prox_mlp`, `A4_prox_cnn_matched` |
| Matched-adjoint data consistency | Physics decoupled; cross-kernel failure documented | Weighted least-squares gradient step against the measurement | Cross-kernel and cross-dose robustness | `B_no_data_consistency` |
| Sinogram restoration branch | Sinogram fidelity rare despite dual-domain benefit | Noise-conditioned refinement of the line integrals | Removes projection-domain structured noise where it is separable | `C_no_sinogram_branch` |
| Heteroscedastic head + MC dropout | Uncertainty 1/135, calibration 0/135 | Aleatoric/epistemic decomposition | Calibrated, actionable confidence maps | `D_no_uncertainty` |
| Learned steps and gates | Unrolled depth usually hand-fixed | Per-stage `λ_t`, `g_t` | Stable optimisation; readable learned schedule | `E_stages_*`, `F_shared_weights` |
| Charbonnier + SSIM + gradient + PWLS + NLL | Pixel-loss over-smoothing is the documented failure | Balances fidelity, structure, edges, physics, calibration | Preserves low-contrast detail MSE erases | Sensitivity sweep on `w_gradient`, `w_pwls` |

**Excluded, with reasons.** No attention-everywhere, no learned positional encodings, no
frequency-domain branch: none is motivated by a gap in the documents, and each would add
a confound to the operator comparison the study exists to run.

---

## 7. Final baselines

| Model | Why it is in the comparison |
|---|---|
| `fbp` | The analytic reference every reviewed study reports against |
| `sart_tv` | Classical iterative arm (PWLS-TV / SART+TV) — the non-learned physics control |
| `dncnn` | Residual CNN denoiser used for ultra-low-dose CT and cross-dose transfer |
| `redcnn` | The single most frequently reproduced LDCT baseline |
| `unet` | Second most common architecture family |
| `edcnn` | Edge-enhanced dense CNN — the detail-preservation-oriented CNN |
| `ctformer` | CNN + windowed self-attention (HybridFormer/CTformer class) |
| `wganvgg` | Adversarial arm with dual image/gradient critics (DU-GAN style) |
| `unrolled_cnn`, `unrolled_mlp` | Operator controls: identical physics and topology |
| `unrolled_cnn_matched` | Operator control at an **equal parameter budget** |

All share the patient split, preprocessing, resolution, augmentation policy, optimiser
schedule, early-stopping rule and evaluation endpoint. The **effective** batch size is
held fixed across models; the VRAM probe only decides how it is split into physical steps
and accumulation, so a model that fits less in memory is not also handed a different
optimisation trajectory.

**Documented substitution.** The WGAN-VGG perceptual term uses a fixed random multi-scale
convolutional projection rather than ImageNet VGG features: downloading ImageNet weights
is not reproducible in an air-gapped environment and VGG features transfer poorly to CT.
The substitution preserves the character of the term and is recorded in the baseline table.

---

## 8. Final ablation plan

| Variant | Tests |
|---|---|
| `full` | The complete proposed model |
| `A1_prox_cnn` | Does the KAN prox beat a CNN one at identical topology? |
| `A2_prox_mlp` | Is spatial structure in the prox necessary at all? |
| `A4_prox_cnn_matched` | Does it still win at an equal parameter budget? |
| `B_no_data_consistency` | Does the physics contribute beyond acting as a deep denoiser? |
| `C_no_sinogram_branch` | Does dual-domain restoration add anything? |
| `D_no_uncertainty` | Does the NLL term cost reconstruction accuracy? |
| `E_stages_2`, `E_stages_4` | How much of the gain is unrolling depth? |
| `F_shared_weights` | Can the parameter count be cut ~6× by tying stages? |

Each records performance **and** cost (parameters, GFLOPs, peak VRAM, latency). Cumulative
path for the staircase table: learned prior only → + physics (CNN prox) → + KAN prox →
+ sinogram branch.

---

## 9. Final evaluation strategy

**Unit of analysis: the patient.** Adjacent slices of one patient correlate at *r* > 0.99,
so slice-level statistics would understate the standard error by roughly
`√(slices per patient)`.

- **Co-primary:** PSNR, SSIM, and non-prewhitening matched-filter detectability `d′`
- **Detail preservation:** GMSD, edge-preservation index, HFEN
- **Physical:** noise power spectrum peak frequency, MTF-50
- **Quantitative:** RMSE and MAE in Hounsfield units
- **Calibration:** PICP, MPIW, regression ECE, Gaussian NLL, AUSE — variance scale fitted
  on validation only
- **Robustness (inference only, no fine-tuning):** dose 50/25/10 %, reconstruction kernel
  (MTF-50 0.15–0.50 c/px), detector response, gain drift, sparse views 2×/4×
- **Generalisation:** leave-one-site-out; grouped patient-level k-fold

Accuracy alone is never reported for this problem, and PSNR is never reported alone.

---

## 10. Final statistical analysis plan

- **Estimation:** BCa cluster bootstrap over patients, 2 000 resamples, 95 % CI
- **Comparison:** paired Wilcoxon signed-rank — exact null distribution for `n ≤ 50`,
  computed over the *observed* (possibly averaged) ranks so ties are handled rigorously;
  matches SciPy to machine precision on untied data
- **Multiplicity:** Holm–Bonferroni within each metric family (family-wise error rate,
  appropriate to the claim "better than *every* baseline"). Benjamini–Hochberg is used for
  the exploratory subgroup and sensitivity analyses only.
- **Effect size:** paired `d_z` and Cliff's δ
- **Paired bootstrap** for the difference and its achieved significance level
- **Multi-seed** repetition reports residual run-to-run spread

---

## 11. Final single-GPU RTX 5090 execution strategy

```
prepare (discover → integrity → split → assert no leakage)
  ↓
for each run in the plan:            ← strictly sequential, one model resident at a time
      calibrate batch size (measured forward+backward peak, OOM-safe)
      train (BF16 autocast, accumulation, clipping, checkpointing, early stop)
      load best → evaluate on the fixed test noise realisations
      save checkpoint, predictions, per-slice metrics, config hash, split fingerprint
      del model; gc.collect(); torch.cuda.empty_cache()
  ↓
profile → statistics → calibration → robustness → figures → tables → interpretation
```

`assert_single_gpu()` raises if a `torch.distributed` process group is initialised or an
inherited `WORLD_SIZE > 1` is detected. No `DataParallel`, `DistributedDataParallel`,
`torchrun`, DeepSpeed, FSDP or Horovod appears anywhere in the repository. Cross-validation
folds, ablation variants, seeds and ensemble members all run one after another.

---

## 12. Estimated peak VRAM

Budget: `32 GB × 0.68 ≈ 21.8 GB`, hard ceiling `32 GB × 0.70 = 22.4 GB`.

| Contribution | Estimate at the reference configuration |
|---|---:|
| Parameters + gradients + AdamW state (54.3 M × 16 B) | ≈ 0.87 GB |
| Projector working set (`A_c = 64`, per sample) | ≈ 0.09 GB |
| Stage activations with checkpointing (per sample) | ≈ 0.4 GB |
| **Per-sample total** | **≈ 0.5 GB** |
| Batch 8 + parameters + fragmentation headroom | **≈ 5–6 GB** |

The design is comfortably inside the budget at batch 8; the calibrator measures the real
peak and raises the batch further if headroom allows, capping before the ceiling. If a
configuration ever exceeded it, the documented order of adjustment is: batch size →
gradient accumulation → `angle_chunk` → stage count → prox width → resolution — preserving
the hypothesis for as long as possible.

---

## 13. Experiments required for the main paper claim

**Tier 1 — required.** Without all of these there is no claim.

1. Train PIKAN-Net and every baseline on the identical patient-level split.
2. Test-set evaluation at the primary dose: PSNR, SSIM, RMSE **and** the task-based
   endpoints.
3. Patient-level bootstrap CIs and paired, Holm-corrected comparison against every
   baseline.
4. Operator ablation `A1`–`A3` **including the parameter-matched CNN control** — this is
   the experiment the claim actually rests on.
5. Physics ablation `B`.
6. Computational analysis of every model on the single RTX 5090.

**Tier 2 — strong supporting evidence.** Remaining ablations `C`–`F`; dose and kernel
robustness; leave-one-site-out; calibration and uncertainty with recalibration; multi-seed
repetition; interpretability (learned spline curves, stage decomposition).

**Tier 3 — if the budget allows.** Grouped k-fold CV; sensitivity sweeps over `G`, `k`,
`T`, width and the loss weights; sequential deep ensemble; sparse-view and detector-drift
stress tests.

The execution order in `pipeline.experiment_plan` runs the proposed model and the operator
controls **first**, so that if the compute budget is exhausted the Tier-1 claim is still
fully supported.
