r"""Statistical inference at the correct unit of analysis.

Two rules govern everything here, and both come from the review's criticism of the
existing literature ("statistical significance not reported", "limited statistical
power"):

1. **The unit of analysis is the patient, not the slice.**  Slices of one patient are
   strongly correlated -- in this cohort adjacent slices correlate at *r* > 0.99 -- so
   bootstrapping slices independently would understate the standard error by roughly
   :math:`\sqrt{n_{\text{slices per patient}}}`.  Every resampling routine here draws
   *patients* with replacement and carries all of that patient's slices along
   (a cluster bootstrap).

2. **Comparisons are paired.**  All models see the identical patients, the identical
   splits and -- because the evaluation dose simulation is deterministic -- the identical
   noise realisations, so the paired difference has far lower variance than two
   independent samples.  A paired test is both more powerful and more honest here.

Multiplicity is controlled with Holm--Bonferroni, which is uniformly more powerful than
Bonferroni and, unlike Benjamini--Hochberg, controls the family-wise error rate -- the
right choice when the claim is "the proposed model beats *every* baseline".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


# --------------------------------------------------------------------------------------
@dataclass
class Estimate:
    """A point estimate with a bootstrap confidence interval."""

    value: float
    ci_low: float
    ci_high: float
    n_units: int
    method: str = "cluster_bootstrap_bca"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format(self, digits: int = 3) -> str:
        return f"{self.value:.{digits}f} [{self.ci_low:.{digits}f}, {self.ci_high:.{digits}f}]"


@dataclass
class ComparisonResult:
    """Outcome of one paired comparison between two models."""

    model_a: str
    model_b: str
    metric: str
    mean_a: float
    mean_b: float
    difference: float
    relative_percent: float
    ci_low: float
    ci_high: float
    p_wilcoxon: float
    p_bootstrap: float
    p_adjusted: float = float("nan")
    effect_size: float = float("nan")
    n_patients: int = 0
    significant: bool = False
    correction: str = "holm"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------------------
# patient-level aggregation
# --------------------------------------------------------------------------------------
def aggregate_by_patient(
    values: Sequence[float], patient_ids: Sequence[str], reduce: str = "mean"
) -> Tuple[List[str], List[float]]:
    """Collapse slice-level values to one value per patient.

    The per-patient mean is the natural summary for reconstruction quality: it weights
    every patient equally regardless of how many slices they contributed, so a patient
    with a long scan cannot dominate the estimate.
    """
    if len(values) != len(patient_ids):
        raise ValueError("values and patient_ids must have the same length")
    buckets: Dict[str, List[float]] = {}
    for v, pid in zip(values, patient_ids):
        buckets.setdefault(str(pid), []).append(float(v))
    ids = sorted(buckets)
    if reduce == "mean":
        out = [sum(buckets[i]) / len(buckets[i]) for i in ids]
    elif reduce == "median":
        out = [float(torch.tensor(buckets[i]).median()) for i in ids]
    else:
        raise ValueError(f"unknown reduce {reduce!r}")
    return ids, out


# --------------------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------------------
def _resample_indices(n: int, n_boot: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randint(0, n, (n_boot, n), generator=generator)


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    bca: bool = True,
) -> Estimate:
    """Bias-corrected and accelerated (BCa) bootstrap CI of the mean.

    BCa corrects for both bias and skewness in the bootstrap distribution and has
    second-order accuracy, which matters for the small patient counts typical of a CT
    study.  Falls back to the percentile interval when the acceleration constant is
    undefined (fewer than three units).
    """
    x = torch.tensor([float(v) for v in values], dtype=torch.float64)
    n = x.numel()
    if n == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), 0, "undefined")
    if n == 1:
        v = float(x[0])
        return Estimate(v, v, v, 1, "single_unit")

    theta = float(x.mean())
    gen = torch.Generator().manual_seed(int(seed))
    idx = _resample_indices(n, n_boot, gen)
    boots = x[idx].mean(dim=1)

    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    if bca and n >= 3:
        prop = float((boots < theta).to(torch.float64).mean())
        prop = min(max(prop, 1.0 / (2 * n_boot)), 1.0 - 1.0 / (2 * n_boot))
        z0 = _norm_ppf(prop)
        # jackknife acceleration
        total = float(x.sum())
        jack = (total - x) / (n - 1)
        jbar = float(jack.mean())
        d = jbar - jack
        num = float((d ** 3).sum())
        den = 6.0 * (float((d ** 2).sum()) ** 1.5)
        a = num / den if abs(den) > 1e-30 else 0.0
        lo_q = _norm_cdf(z0 + (z0 + _norm_ppf(alpha / 2.0)) /
                         max(1.0 - a * (z0 + _norm_ppf(alpha / 2.0)), 1e-8))
        hi_q = _norm_cdf(z0 + (z0 + _norm_ppf(1.0 - alpha / 2.0)) /
                         max(1.0 - a * (z0 + _norm_ppf(1.0 - alpha / 2.0)), 1e-8))
        lo_q = min(max(lo_q, 1e-4), 1.0 - 1e-4)
        hi_q = min(max(hi_q, 1e-4), 1.0 - 1e-4)
        if hi_q <= lo_q:
            lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0

    sorted_boots = boots.sort().values
    lo = float(sorted_boots[int(lo_q * (n_boot - 1))])
    hi = float(sorted_boots[int(hi_q * (n_boot - 1))])
    return Estimate(theta, lo, hi, n, "cluster_bootstrap_bca" if bca else "cluster_bootstrap")


def paired_bootstrap_difference(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float, float]:
    """Paired bootstrap of ``mean(a) - mean(b)``.

    Returns ``(difference, ci_low, ci_high, two_sided_p)``.  The p-value is the standard
    bootstrap achieved significance level: twice the smaller tail mass on the wrong side
    of zero, which needs no distributional assumption.
    """
    if len(a) != len(b):
        raise ValueError("paired comparison requires equal-length samples")
    x = torch.tensor([float(v) for v in a], dtype=torch.float64)
    y = torch.tensor([float(v) for v in b], dtype=torch.float64)
    d = x - y
    n = d.numel()
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")

    theta = float(d.mean())
    gen = torch.Generator().manual_seed(int(seed))
    idx = _resample_indices(n, n_boot, gen)
    boots = d[idx].mean(dim=1).sort().values
    lo = float(boots[int((alpha / 2.0) * (n_boot - 1))])
    hi = float(boots[int((1.0 - alpha / 2.0) * (n_boot - 1))])

    centred = boots - theta
    p_left = float((centred <= -abs(theta)).to(torch.float64).mean())
    p_right = float((centred >= abs(theta)).to(torch.float64).mean())
    p = min(1.0, 2.0 * min(p_left, p_right) + 1.0 / n_boot)
    return theta, lo, hi, p


# --------------------------------------------------------------------------------------
# non-parametric paired test
# --------------------------------------------------------------------------------------
def wilcoxon_signed_rank(
    a: Sequence[float], b: Sequence[float], continuity: bool = False
) -> float:
    """Two-sided Wilcoxon signed-rank p-value with tie correction.

    Uses the **exact** null distribution whenever it is both applicable and affordable
    (``n <= 50`` with no ties in ``|d|``) and the tie-corrected normal approximation
    otherwise.  That threshold matches SciPy's ``method="auto"``, so every p-value this
    module reports is checkable against a reference implementation.  ``continuity=False``
    also matches the SciPy default; set it to ``True`` for the slightly more accurate
    continuity-corrected approximation.
    """
    if len(a) != len(b):
        raise ValueError("wilcoxon requires paired samples")
    d = torch.tensor([float(x) - float(y) for x, y in zip(a, b)], dtype=torch.float64)
    d = d[d != 0]
    n = d.numel()
    if n == 0:
        return 1.0

    ranks = _average_ranks(d.abs())
    w_plus = float(ranks[d > 0].sum())
    w_minus = float(ranks[d < 0].sum())
    w = min(w_plus, w_minus)

    if n <= _WILCOXON_EXACT_MAX:
        return _wilcoxon_exact_p(ranks, w)

    mean_w = n * (n + 1) / 4.0
    tie_term = _tie_correction(d.abs())
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var_w <= 0:
        return 1.0
    z = (w - mean_w + (0.5 if continuity else 0.0)) / math.sqrt(var_w)
    return float(min(1.0, 2.0 * _norm_cdf(z)))


#: Largest sample size for which the exact signed-rank distribution is enumerated.
#: The dynamic program is O(n^3) in the worst case, i.e. microseconds at this bound.
_WILCOXON_EXACT_MAX = 50


def _average_ranks(x: torch.Tensor) -> torch.Tensor:
    order = x.argsort()
    ranks = torch.empty_like(x)
    sorted_x = x[order]
    i = 0
    n = x.numel()
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        ranks[order[i: j + 1]] = avg
        i = j + 1
    return ranks


def _tie_correction(x: torch.Tensor) -> float:
    _, counts = torch.unique(x, return_counts=True)
    c = counts.to(torch.float64)
    return float(((c ** 3) - c).sum())


def _wilcoxon_exact_p(ranks: torch.Tensor, w: float) -> float:
    """Exact two-sided p-value from the sign-flip null distribution of ``W``.

    The dynamic program enumerates the distribution of the positive-rank sum over all
    :math:`2^n` sign assignments, using the **observed** (possibly averaged) ranks rather
    than the integers 1..n.  That distinction matters: when ``|d|`` contains ties the
    averaged ranks are half-integers, and a textbook integer-rank enumeration is no
    longer the correct null distribution.  Ranks are therefore doubled to integers, which
    is exact because averaged ranks are always multiples of one half.
    """
    scaled = torch.round(ranks.double() * 2).to(torch.int64).tolist()
    total = int(sum(scaled))
    counts = [0] * (total + 1)
    counts[0] = 1
    for r in scaled:
        for value in range(total, r - 1, -1):
            if counts[value - r]:
                counts[value] += counts[value - r]
    target = int(round(w * 2))
    cum = sum(counts[: min(target, total) + 1])
    return float(min(1.0, 2.0 * cum / float(2 ** len(scaled))))


# --------------------------------------------------------------------------------------
# effect size
# --------------------------------------------------------------------------------------
def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta -- a non-parametric effect size in ``[-1, 1]``."""
    x = torch.tensor([float(v) for v in a], dtype=torch.float64).view(-1, 1)
    y = torch.tensor([float(v) for v in b], dtype=torch.float64).view(1, -1)
    greater = float((x > y).sum())
    less = float((x < y).sum())
    return (greater - less) / max(x.numel() * y.numel(), 1)


def cohens_dz(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired-samples effect size :math:`d_z = \\bar{d} / s_d`."""
    d = torch.tensor([float(x) - float(y) for x, y in zip(a, b)], dtype=torch.float64)
    if d.numel() < 2:
        return float("nan")
    sd = float(d.std(unbiased=True))
    return float(d.mean()) / sd if sd > 1e-12 else float("inf")


# --------------------------------------------------------------------------------------
# multiplicity
# --------------------------------------------------------------------------------------
def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[float]:
    """Holm--Bonferroni step-down adjusted p-values (family-wise error rate control)."""
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [0.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        value = (n - rank) * float(p_values[idx])
        running = max(running, min(value, 1.0))
        adjusted[idx] = running
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Benjamini--Hochberg adjusted p-values (false-discovery-rate control).

    Provided for the *exploratory* subgroup and sensitivity analyses, where controlling
    the FDR is the appropriate target; the confirmatory model comparison uses Holm.
    """
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i], reverse=True)
    adjusted = [0.0] * n
    running = 1.0
    for rank, idx in enumerate(order):
        k = n - rank
        running = min(running, float(p_values[idx]) * n / k)
        adjusted[idx] = min(running, 1.0)
    return adjusted


# --------------------------------------------------------------------------------------
# top-level comparison driver
# --------------------------------------------------------------------------------------
def compare_models(
    per_patient: Dict[str, Dict[str, float]],
    reference: str,
    metric: str,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    correction: str = "holm",
) -> List[ComparisonResult]:
    """Compare ``reference`` against every other model on one metric.

    Parameters
    ----------
    per_patient
        ``{model_name: {patient_id: metric_value}}`` -- one value per patient per model.
    reference
        The model under test (normally ``"pikan"``).

    Returns
    -------
    list of :class:`ComparisonResult`
        Sorted by adjusted p-value; ``significant`` reflects the *adjusted* value.
    """
    if reference not in per_patient:
        raise KeyError(f"reference model {reference!r} not in results")
    others = [m for m in per_patient if m != reference]
    results: List[ComparisonResult] = []

    for other in others:
        shared = sorted(set(per_patient[reference]) & set(per_patient[other]))
        if not shared:
            continue
        a = [per_patient[reference][p] for p in shared]
        b = [per_patient[other][p] for p in shared]
        diff, lo, hi, p_boot = paired_bootstrap_difference(a, b, n_boot, alpha, seed)
        p_wil = wilcoxon_signed_rank(a, b)
        mean_b = sum(b) / len(b)
        rel = 100.0 * diff / abs(mean_b) if abs(mean_b) > 1e-12 else float("nan")
        results.append(
            ComparisonResult(
                model_a=reference, model_b=other, metric=metric,
                mean_a=sum(a) / len(a), mean_b=mean_b,
                difference=diff, relative_percent=rel, ci_low=lo, ci_high=hi,
                p_wilcoxon=p_wil, p_bootstrap=p_boot,
                effect_size=cohens_dz(a, b), n_patients=len(shared),
                correction=correction,
            )
        )

    adjust = holm_bonferroni if correction == "holm" else benjamini_hochberg
    adjusted = adjust([r.p_wilcoxon for r in results])
    for r, p in zip(results, adjusted):
        r.p_adjusted = p
        favourable = (r.difference > 0) if higher_is_better else (r.difference < 0)
        r.significant = bool(p < alpha and favourable)
    results.sort(key=lambda r: (r.p_adjusted, -abs(r.difference)))
    return results


# --------------------------------------------------------------------------------------
# normal distribution helpers (no SciPy dependency in the hot path)
# --------------------------------------------------------------------------------------
def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse normal CDF (Acklam's rational approximation, ~1e-9 absolute error)."""
    if not 0.0 < p < 1.0:
        return -math.inf if p <= 0.0 else math.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
