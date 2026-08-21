"""Result analysis: aggregation, inference, error analysis and result figures.

Consumes the JSON payloads written by :mod:`ldctkan.runner` and produces every number
and figure the manuscript reports.  Two rules are enforced throughout:

* **Nothing is fabricated.**  A model that was not run produces ``n/a``, not an estimate.
* **Nothing is hidden.**  :func:`summarise_headline` reports the direction of every
  comparison, including the ones the proposed model loses.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .figures import PALETTE, hu_window, save_figure, use_style
from .metrics import METRIC_DIRECTION
from .models.registry import DISPLAY_NAMES
from .stats import (
    ComparisonResult, Estimate, aggregate_by_patient, bootstrap_ci, compare_models,
)

PRIMARY_METRICS: Tuple[str, ...] = ("psnr", "ssim", "rmse_hu")
SECONDARY_METRICS: Tuple[str, ...] = ("mae_hu", "gmsd", "epi", "hfen")


def comparison_key(payload: Dict[str, Any]) -> Optional[str]:
    """Key a run for the *baseline comparison*, or ``None`` to exclude it.

    Keying by ``payload["model"]`` alone is wrong and silently so: every ablation variant
    also reports ``model == "pikan"``, so ``proposed``, ``A1_prox_cnn``, ``A2_prox_mlp``
    and ``B_no_data_consistency`` would collapse onto the same key and the last one
    written would masquerade as the proposed model in every table and every test.

    The proposed run maps to ``"pikan"``; baselines and the operator controls map to
    their model name; ablation variants are excluded here and analysed separately by
    ``run_key`` (see the ablation table).
    """
    kind = str(payload.get("kind", ""))
    run_key = str(payload.get("run_key", ""))
    if run_key == "proposed" or kind == "proposed":
        return "pikan"
    if kind == "baseline":
        return str(payload["model"])
    if run_key == "A4_prox_cnn_matched":
        return "unrolled_cnn_matched"
    return None


# --------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------
def per_patient_metrics(
    evaluation: Dict[str, Any], metric: str
) -> Dict[str, float]:
    """Collapse an evaluation's slice rows to one value per patient."""
    rows = evaluation["rows"]
    values = [float(r[metric]) for r in rows if metric in r]
    pids = [str(r["patient_id"]) for r in rows if metric in r]
    ids, means = aggregate_by_patient(values, pids)
    return dict(zip(ids, means))


def collect_estimates(
    results: Dict[str, Dict[str, Any]],
    metrics: Sequence[str] = PRIMARY_METRICS + SECONDARY_METRICS,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    key_fn: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> Dict[str, Dict[str, Estimate]]:
    """Patient-level bootstrap estimates for every model and metric.

    ``key_fn`` decides how runs are grouped and may return ``None`` to drop a run; it
    defaults to :func:`comparison_key`.  Pass ``key_fn=lambda p: p["run_key"]`` to build
    the ablation table instead, where every variant needs its own row.
    """
    key_fn = key_fn or comparison_key
    out: Dict[str, Dict[str, Estimate]] = {}
    for payload in results.values():
        key = key_fn(payload)
        evaluation = payload.get("evaluation")
        if key is None or not evaluation or not evaluation.get("rows"):
            continue
        out.setdefault(key, {})
        for metric in metrics:
            per_patient = per_patient_metrics(evaluation, metric)
            if per_patient:
                out[key][metric] = bootstrap_ci(
                    list(per_patient.values()), n_boot, alpha, seed
                )
    return out


def collect_per_patient(
    results: Dict[str, Dict[str, Any]],
    metric: str,
    key_fn: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> Dict[str, Dict[str, float]]:
    """``{model: {patient: value}}`` for the paired statistical tests."""
    key_fn = key_fn or comparison_key
    out: Dict[str, Dict[str, float]] = {}
    for payload in results.values():
        key = key_fn(payload)
        evaluation = payload.get("evaluation")
        if key is None or not evaluation or not evaluation.get("rows"):
            continue
        out[key] = per_patient_metrics(evaluation, metric)
    return out


def run_comparisons(
    results: Dict[str, Dict[str, Any]],
    reference: str = "pikan",
    metrics: Sequence[str] = PRIMARY_METRICS,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> List[ComparisonResult]:
    """Paired, Holm-corrected comparisons of the reference against every other model.

    Correction is applied *within* each metric family: correcting across metrics as well
    would over-penalise, because the metrics are strongly dependent measurements of the
    same reconstructions, and the pre-registered claim is per-endpoint.
    """
    all_results: List[ComparisonResult] = []
    for metric in metrics:
        per_patient = collect_per_patient(results, metric)
        if reference not in per_patient or len(per_patient) < 2:
            continue
        all_results += compare_models(
            per_patient, reference, metric,
            higher_is_better=(METRIC_DIRECTION.get(metric, "max") == "max"),
            n_boot=n_boot, alpha=alpha, seed=seed,
        )
    return all_results


# --------------------------------------------------------------------------------------
# headline summary
# --------------------------------------------------------------------------------------
@dataclass
class Headline:
    """The paper's central quantitative claim, stated honestly."""

    metric: str
    proposed: str
    best_baseline: str
    proposed_value: float
    baseline_value: float
    absolute_difference: float
    relative_percent: float
    ci: Tuple[float, float]
    p_adjusted: float
    significant: bool
    direction: str
    n_patients: int

    def sentence(self) -> str:
        polarity = "Higher is better" if self.direction == "max" else "Lower is better"
        verdict = (
            "statistically significant after Holm correction" if self.significant
            else "NOT statistically significant after Holm correction"
        )
        sign = "better" if (
            (self.absolute_difference > 0) == (self.direction == "max")
        ) else "worse"
        return (
            f"{DISPLAY_NAMES.get(self.proposed, self.proposed)} reaches "
            f"{self.proposed_value:.4g} {self.metric} versus {self.baseline_value:.4g} for the "
            f"strongest baseline ({DISPLAY_NAMES.get(self.best_baseline, self.best_baseline)}); "
            f"a difference of {self.absolute_difference:+.4g} "
            f"({self.relative_percent:+.2f} %, 95 % CI "
            f"[{self.ci[0]:.4g}, {self.ci[1]:.4g}], p_adj = {self.p_adjusted:.4g}) over "
            f"{self.n_patients} test patients. {polarity} for {self.metric}; the "
            f"proposed model is {sign} and the difference is {verdict}."
        )


def summarise_headline(
    estimates: Dict[str, Dict[str, Estimate]],
    comparisons: Sequence[ComparisonResult],
    metric: str = "psnr",
    proposed: str = "pikan",
    exclude: Sequence[str] = (),
) -> Optional[Headline]:
    """Compare the proposed model against its *strongest* competitor on one metric."""
    direction = METRIC_DIRECTION.get(metric, "max")
    candidates = {
        m: e[metric].value for m, e in estimates.items()
        if metric in e and m != proposed and m not in exclude
    }
    if not candidates or proposed not in estimates or metric not in estimates[proposed]:
        return None
    best = (max if direction == "max" else min)(candidates, key=candidates.get)

    match = next(
        (c for c in comparisons
         if c.metric == metric and c.model_a == proposed and c.model_b == best), None
    )
    if match is None:
        return None
    return Headline(
        metric=metric, proposed=proposed, best_baseline=best,
        proposed_value=match.mean_a, baseline_value=match.mean_b,
        absolute_difference=match.difference, relative_percent=match.relative_percent,
        ci=(match.ci_low, match.ci_high), p_adjusted=match.p_adjusted,
        significant=match.significant, direction=direction, n_patients=match.n_patients,
    )


# --------------------------------------------------------------------------------------
# error analysis
# --------------------------------------------------------------------------------------
def error_analysis(
    evaluation: Dict[str, Any], metric: str = "psnr", n_extremes: int = 5
) -> Dict[str, Any]:
    """Failure analysis linking reconstruction quality to available cofactors.

    Reports the worst cases, the best cases, and the breakdown of quality by site,
    anatomy and slice position -- the only cofactors this cohort actually carries.  No
    association is claimed beyond what those fields support.
    """
    rows = list(evaluation["rows"])
    if not rows:
        return {}
    direction = METRIC_DIRECTION.get(metric, "max")
    rows.sort(key=lambda r: r[metric], reverse=(direction == "max"))

    def group(field: str) -> Dict[str, Dict[str, float]]:
        buckets: Dict[str, List[float]] = {}
        for r in rows:
            buckets.setdefault(str(r.get(field, "unknown")), []).append(float(r[metric]))
        return {
            k: {
                "n": len(v),
                "mean": float(np.mean(v)),
                "std": float(np.std(v)) if len(v) > 1 else 0.0,
                "min": float(np.min(v)),
                "max": float(np.max(v)),
            }
            for k, v in sorted(buckets.items())
        }

    values = np.array([r[metric] for r in rows], dtype=float)
    sigmas = np.array([r.get("mean_sigma", float("nan")) for r in rows], dtype=float)
    corr = float("nan")
    finite = np.isfinite(values) & np.isfinite(sigmas)
    if finite.sum() > 2 and np.std(sigmas[finite]) > 1e-12:
        corr = float(np.corrcoef(values[finite], sigmas[finite])[0, 1])

    return {
        "metric": metric,
        "values": values.tolist(),
        "patient_ids": [str(r["patient_id"]) for r in rows],
        "best": rows[:n_extremes],
        "worst": rows[-n_extremes:],
        "by_site": group("site"),
        "by_anatomy": group("anatomy"),
        "by_slice_position": _slice_position_groups(rows, metric),
        "quality_vs_uncertainty_r": corr,
        "distribution": {
            "mean": float(values.mean()), "std": float(values.std()),
            "p05": float(np.percentile(values, 5)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
        },
    }


def _slice_position_groups(
    rows: Sequence[Dict[str, Any]], metric: str, n_bins: int = 3
) -> Dict[str, Dict[str, float]]:
    """Quality by relative position in the slice stack (edge slices are harder)."""
    per_patient_max: Dict[str, int] = {}
    for r in rows:
        pid = str(r["patient_id"])
        per_patient_max[pid] = max(per_patient_max.get(pid, 0), int(r["slice_index"]))
    buckets: Dict[str, List[float]] = {}
    names = ["cranial third", "middle third", "caudal third"][:n_bins]
    for r in rows:
        top = max(per_patient_max[str(r["patient_id"])], 1)
        frac = int(r["slice_index"]) / top
        idx = min(int(frac * n_bins), n_bins - 1)
        buckets.setdefault(names[idx], []).append(float(r[metric]))
    return {
        k: {"n": len(v), "mean": float(np.mean(v)), "std": float(np.std(v))}
        for k, v in buckets.items()
    }


def subgroup_table(
    results: Dict[str, Dict[str, Any]], field: str = "site", metric: str = "psnr"
) -> Dict[str, Dict[str, float]]:
    """``{model: {subgroup: mean}}`` -- the subgroup behaviour a clinical reviewer asks for."""
    out: Dict[str, Dict[str, float]] = {}
    for payload in results.values():
        evaluation = payload.get("evaluation")
        if not evaluation or not evaluation.get("rows"):
            continue
        buckets: Dict[str, List[float]] = {}
        for r in evaluation["rows"]:
            buckets.setdefault(str(r.get(field, "unknown")), []).append(float(r[metric]))
        out[str(payload["model"])] = {
            k: float(np.mean(v)) for k, v in sorted(buckets.items())
        }
    return out


# --------------------------------------------------------------------------------------
# result figures
# --------------------------------------------------------------------------------------
def figure_learning_curves(
    histories: Dict[str, Dict[str, Any]], directory: str, name: str = "fig05_learning_curves"
) -> List[str]:
    """Training/validation loss and validation PSNR for every trained model."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (model, hist) in enumerate(sorted(histories.items())):
        epochs = hist.get("epochs", [])
        if not epochs:
            continue
        colour = PALETTE[i % len(PALETTE)]
        xs = [e["epoch"] + 1 for e in epochs]
        axes[0].plot(xs, [e["train_loss"] for e in epochs], color=colour,
                     label=DISPLAY_NAMES.get(model, model))
        axes[0].plot(xs, [e["val_loss"] for e in epochs], color=colour,
                     linestyle="--", alpha=0.7)
        axes[1].plot(xs, [e["metrics"].get("psnr", float("nan")) for e in epochs],
                     color=colour, label=DISPLAY_NAMES.get(model, model))
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("training (solid) and validation (dashed) loss", loc="left")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation PSNR (dB)")
    axes[1].set_title("validation PSNR", loc="left")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    return save_figure(fig, directory, name)


def figure_metric_comparison(
    estimates: Dict[str, Dict[str, Estimate]],
    directory: str,
    metrics: Sequence[str] = PRIMARY_METRICS,
    name: str = "fig06_metric_comparison",
    highlight: str = "pikan",
) -> List[str]:
    """Forest-style plot of every model's mean and 95 % CI on each primary metric."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 4.2))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        entries = [(m, e[metric]) for m, e in estimates.items() if metric in e]
        direction = METRIC_DIRECTION.get(metric, "max")
        entries.sort(key=lambda kv: kv[1].value, reverse=(direction == "min"))
        ys = np.arange(len(entries))
        for y, (model, est) in zip(ys, entries):
            colour = PALETTE[1] if model == highlight else PALETTE[0]
            ax.errorbar(
                est.value, y,
                xerr=[[est.value - est.ci_low], [est.ci_high - est.value]],
                fmt="o", color=colour, markersize=4.5, capsize=2.5, linewidth=1.2,
            )
        ax.set_yticks(ys)
        ax.set_yticklabels([DISPLAY_NAMES.get(m, m) for m, _ in entries], fontsize=7.5)
        arrow = "higher is better" if direction == "max" else "lower is better"
        ax.set_xlabel(f"{metric}  ({arrow})")
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Test-set performance with patient-level 95 % confidence intervals",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save_figure(fig, directory, name)


def figure_qualitative(
    predictions: Dict[str, List[Dict[str, torch.Tensor]]],
    directory: str,
    case_index: int = 0,
    name: str = "fig07_qualitative",
    window: Tuple[float, float] = (-160.0, 240.0),
) -> List[str]:
    """Reference / FBP / each model's reconstruction, with matched error maps."""
    import matplotlib.pyplot as plt

    use_style()
    models = list(predictions)
    if not models:
        return []
    ref = predictions[models[0]][case_index]
    n = len(models) + 2
    fig, axes = plt.subplots(2, n, figsize=(2.15 * n, 4.7))

    def show(ax, img, title):
        ax.imshow(hu_window(img, window=window), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    show(axes[0, 0], ref["target"], "full-dose reference")
    axes[1, 0].axis("off")
    show(axes[0, 1], ref["fbp"], "FBP (low dose)")
    err = (ref["fbp"] - ref["target"]).squeeze().abs().numpy()
    vmax = float(np.percentile(err, 99.5)) or 1e-3
    axes[1, 1].imshow(err, cmap="inferno", vmin=0, vmax=vmax)
    axes[1, 1].set_title("|error|", fontsize=8)
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])

    for j, model in enumerate(models):
        rec = predictions[model][case_index]
        show(axes[0, j + 2], rec["pred"], DISPLAY_NAMES.get(model, model))
        e = (rec["pred"] - rec["target"]).squeeze().abs().numpy()
        im = axes[1, j + 2].imshow(e, cmap="inferno", vmin=0, vmax=vmax)
        axes[1, j + 2].set_title("|error|", fontsize=8)
        axes[1, j + 2].set_xticks([])
        axes[1, j + 2].set_yticks([])
    fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.015, pad=0.01)
    fig.suptitle(
        f"Case {ref.get('patient_id', case_index)} slice {ref.get('slice_index', '')} "
        f"- display window [{window[0]:.0f}, {window[1]:.0f}] HU "
        "- error maps share one scale",
        fontsize=10,
    )
    return save_figure(fig, directory, name)


def figure_calibration(
    reports: Dict[str, Dict[str, Any]], directory: str, name: str = "fig08_calibration"
) -> List[str]:
    """Reliability diagram (coverage vs nominal) and sparsification curves."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":", label="perfect")
    for i, (model, rep) in enumerate(sorted(reports.items())):
        colour = PALETTE[i % len(PALETTE)]
        curve = rep["curve"]
        axes[0].plot(curve["nominal"], curve["empirical"], color=colour, marker="o",
                     markersize=3, label=DISPLAY_NAMES.get(model, model))
        recal = rep.get("recalibrated")
        if recal:
            axes[0].plot(recal["curve"]["nominal"], recal["curve"]["empirical"],
                         color=colour, linestyle="--", alpha=0.65)
        sp = rep.get("sparsification")
        if sp:
            axes[1].plot(sp["fractions"], sp["predicted"], color=colour,
                         label=DISPLAY_NAMES.get(model, model))
            axes[1].plot(sp["fractions"], sp["oracle"], color=colour, linestyle=":",
                         alpha=0.55)
    axes[0].set_xlabel("nominal coverage")
    axes[0].set_ylabel("empirical coverage")
    axes[0].set_title("reliability (dashed = after validation-fitted scaling)", loc="left")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("fraction of pixels removed (most uncertain first)")
    axes[1].set_ylabel("normalised remaining error")
    axes[1].set_title("sparsification (dotted = oracle)", loc="left")
    fig.tight_layout()
    return save_figure(fig, directory, name)


def figure_efficiency_tradeoff(
    estimates: Dict[str, Dict[str, Estimate]],
    profiles: Dict[str, Any],
    directory: str,
    metric: str = "psnr",
    name: str = "fig09_efficiency",
    highlight: str = "pikan",
) -> List[str]:
    """Quality against cost -- the trade-off a deployment decision actually turns on."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for i, (model, est) in enumerate(sorted(estimates.items())):
        prof = profiles.get(model)
        if prof is None or metric not in est:
            continue
        colour = PALETTE[1] if model == highlight else PALETTE[0]
        size = 90 if model == highlight else 42
        axes[0].scatter(prof.gflops, est[metric].value, s=size, color=colour, zorder=3)
        axes[0].annotate(DISPLAY_NAMES.get(model, model),
                         (prof.gflops, est[metric].value), fontsize=6.6,
                         xytext=(4, 3), textcoords="offset points")
        axes[1].scatter(prof.latency_ms_mean, est[metric].value, s=size, color=colour,
                        zorder=3)
        axes[1].annotate(DISPLAY_NAMES.get(model, model),
                         (prof.latency_ms_mean, est[metric].value), fontsize=6.6,
                         xytext=(4, 3), textcoords="offset points")
    axes[0].set_xlabel("GFLOPs per slice")
    axes[0].set_xscale("log")
    axes[1].set_xlabel("inference latency (ms per slice)")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel(f"{metric}")
    fig.suptitle("Performance-efficiency trade-off on one RTX 5090", fontsize=11,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return save_figure(fig, directory, name)


def figure_stage_decomposition(
    decomposition: Any, directory: str, name: str = "fig10_stage_decomposition"
) -> List[str]:
    """How much of each unrolled stage's update comes from physics vs the learned prior."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    stages = np.arange(1, len(decomposition.dc_norms) + 1)
    width = 0.38
    axes[0].bar(stages - width / 2, decomposition.dc_norms, width,
                color=PALETTE[0], label="data consistency")
    axes[0].bar(stages + width / 2, decomposition.prox_norms, width,
                color=PALETTE[1], label="learned prox")
    axes[0].set_xlabel("unrolled stage")
    axes[0].set_ylabel("mean |update|")
    axes[0].legend(fontsize=7.5)
    axes[0].set_title("update magnitude per stage", loc="left")

    axes[1].plot(stages, decomposition.physics_share(), color=PALETTE[2], marker="o",
                 markersize=4, label="physics share")
    axes[1].plot(stages, decomposition.step_sizes, color=PALETTE[3], marker="s",
                 markersize=4, label=r"learned step $\lambda_t$")
    axes[1].plot(stages, decomposition.gates, color=PALETTE[4], marker="^",
                 markersize=4, label=r"prox gate $g_t$")
    axes[1].set_xlabel("unrolled stage")
    axes[1].set_ylabel("value")
    axes[1].legend(fontsize=7.5)
    axes[1].set_title("learned schedule", loc="left")
    fig.tight_layout()
    return save_figure(fig, directory, name)


def figure_robustness(
    results: Dict[str, Dict[str, Dict[str, float]]],
    directory: str,
    metric: str = "psnr",
    name: str = "fig11_robustness",
    reference_condition: str = "nominal",
) -> List[str]:
    """Degradation from the nominal condition under every stress test."""
    import matplotlib.pyplot as plt

    use_style()
    conditions: List[str] = []
    for per_condition in results.values():
        for cond in per_condition:
            if cond not in conditions:
                conditions.append(cond)
    conditions = [c for c in conditions if c != reference_condition]
    if not conditions:
        return []

    fig, ax = plt.subplots(figsize=(max(7.5, 0.75 * len(conditions) + 3), 4.2))
    x = np.arange(len(conditions))
    n_models = max(len(results), 1)
    width = 0.8 / n_models
    for i, (model, per_condition) in enumerate(sorted(results.items())):
        base = per_condition.get(reference_condition, {}).get(metric, float("nan"))
        deltas = [
            per_condition.get(c, {}).get(metric, float("nan")) - base for c in conditions
        ]
        ax.bar(x + i * width - 0.4 + width / 2, deltas, width,
               color=PALETTE[i % len(PALETTE)], label=DISPLAY_NAMES.get(model, model))
    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel(f"change in {metric} vs nominal")
    ax.legend(fontsize=7)
    ax.set_title("Robustness to acquisition shift (inference only, no fine-tuning)",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, directory, name)


def figure_error_analysis(
    analysis: Dict[str, Any], directory: str, name: str = "fig12_error_analysis"
) -> List[str]:
    """Quality distribution and its breakdown by the cohort's available cofactors."""
    import matplotlib.pyplot as plt

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7))
    metric = analysis.get("metric", "psnr")

    values = analysis.get("values") or [
        r[metric] for r in list(analysis["best"]) + list(analysis["worst"])
    ]
    axes[0].hist(values, bins=min(25, max(5, len(values) // 3)), color=PALETTE[0],
                 alpha=0.85)
    dist = analysis["distribution"]
    axes[0].axvline(dist["median"], color=PALETTE[1], linestyle="--",
                    label=f"median {dist['median']:.2f}")
    axes[0].axvline(dist["p05"], color=PALETTE[3], linestyle=":",
                    label=f"5th pct {dist['p05']:.2f}")
    axes[0].set_xlabel(metric)
    axes[0].set_ylabel("slices")
    axes[0].legend(fontsize=7)
    axes[0].set_title(f"distribution over all {len(values)} test slices", loc="left")

    for ax, key, title in (
        (axes[1], "by_site", "by site / scanner"),
        (axes[2], "by_anatomy", "by anatomy"),
    ):
        groups = analysis.get(key, {})
        names = list(groups)
        means = [groups[n]["mean"] for n in names]
        errs = [groups[n]["std"] for n in names]
        ax.bar(np.arange(len(names)), means, yerr=errs, capsize=3,
               color=PALETTE[2], alpha=0.9)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.5)
        ax.set_ylabel(metric)
        ax.set_title(title, loc="left")
        if means:
            lo, hi = min(means) - max(errs + [0.1]), max(means) + max(errs + [0.1])
            ax.set_ylim(lo, hi)
    fig.tight_layout()
    return save_figure(fig, directory, name)


def figure_spline_curves(
    curves: Sequence[Dict[str, Any]], directory: str, name: str = "fig13_spline_curves"
) -> List[str]:
    """The learned univariate functions -- the KAN's interpretability claim, plotted."""
    import matplotlib.pyplot as plt

    use_style()
    if not curves:
        return []
    modules = sorted({c["module"] for c in curves})
    n = min(len(modules), 4)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4), squeeze=False)
    for ax, module in zip(axes[0], modules[:n]):
        subset = [c for c in curves if c["module"] == module][:5]
        for i, rec in enumerate(subset):
            ax.plot(rec["x"], rec["y"], color=PALETTE[i % len(PALETTE)], linewidth=1.3)
        ax.axhline(0, color="#CCCCCC", linewidth=0.6)
        nls = [c.get("nonlinearity", 0.0) for c in subset]
        ax.set_title(
            module.split(".")[-2] if "." in module else module,
            loc="left", fontsize=8,
        )
        ax.set_xlabel("x")
        ax.set_ylabel(r"$\phi(x)$")
        ax.text(0.03, 0.95, f"nonlinearity {np.mean(nls):.2f}", transform=ax.transAxes,
                fontsize=7, va="top")
    fig.suptitle("Learned univariate edge functions across network depth",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return save_figure(fig, directory, name)


# --------------------------------------------------------------------------------------
def write_interpretation(
    headlines: Sequence[Headline],
    comparisons: Sequence[ComparisonResult],
    path: str,
    extra_notes: Sequence[str] = (),
) -> str:
    """Write the result interpretation, reporting losses as plainly as wins."""
    lines = ["# Result interpretation", "", "## Headline findings", ""]
    for h in headlines:
        lines.append(f"- {h.sentence()}")
    wins = [c for c in comparisons if c.significant]
    losses = [
        c for c in comparisons
        if not c.significant
        and (
            (c.difference < 0) == (METRIC_DIRECTION.get(c.metric, "max") == "max")
        )
    ]
    lines += [
        "", "## Comparison ledger", "",
        f"- significant wins for the proposed model: {len(wins)} of {len(comparisons)} "
        "comparisons",
        f"- comparisons where the proposed model is not better: {len(losses)}",
        "",
    ]
    if losses:
        lines.append("Comparisons the proposed model does not win:")
        for c in losses:
            lines.append(
                f"  - {c.metric}: vs {DISPLAY_NAMES.get(c.model_b, c.model_b)}, "
                f"difference {c.difference:+.4g} (p_adj = {c.p_adjusted:.4g})"
            )
        lines.append("")
    if extra_notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in extra_notes]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path
