"""Manuscript-ready tables, exported to CSV, LaTeX and (when openpyxl is present) Excel.

Tables 1-8 follow the structure the protocol requires.  Every table is built from the
pipeline's own result files -- no number is typed by hand anywhere in this module, and a
missing experiment produces an explicit ``n/a`` rather than a plausible-looking blank.
"""

from __future__ import annotations

import csv
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .models.registry import BASELINE_PROVENANCE, DISPLAY_NAMES
from .stats import ComparisonResult, Estimate


# --------------------------------------------------------------------------------------
# core table object
# --------------------------------------------------------------------------------------
class Table:
    """A simple column-oriented table with CSV/LaTeX/Excel export."""

    def __init__(self, name: str, caption: str, columns: Sequence[str]) -> None:
        self.name = name
        self.caption = caption
        self.columns = list(columns)
        self.rows: List[List[Any]] = []

    def add(self, *values: Any) -> "Table":
        if len(values) != len(self.columns):
            raise ValueError(
                f"expected {len(self.columns)} values for {self.columns}, got {len(values)}"
            )
        self.rows.append(list(values))
        return self

    def __len__(self) -> int:
        return len(self.rows)

    # -- export ------------------------------------------------------------------------
    def to_csv(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.columns)
            writer.writerows(self.rows)
        return path

    def to_latex(self, directory: str, label: Optional[str] = None) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.name}.tex")
        align = "l" + "r" * (len(self.columns) - 1)
        lines = [
            r"\begin{table}[t]", r"\centering", r"\small",
            rf"\caption{{{_tex(self.caption)}}}",
            rf"\label{{tab:{label or self.name}}}",
            rf"\begin{{tabular}}{{{align}}}", r"\toprule",
            " & ".join(_tex(str(c)) for c in self.columns) + r" \\", r"\midrule",
        ]
        for row in self.rows:
            lines.append(" & ".join(_tex(_fmt(v)) for v in row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return path

    def to_markdown(self) -> str:
        head = "| " + " | ".join(str(c) for c in self.columns) + " |"
        rule = "|" + "|".join(["---"] * len(self.columns)) + "|"
        body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in self.rows]
        return "\n".join([head, rule, *body])

    def export(self, directory: str, excel: bool = True) -> Dict[str, str]:
        """Write every available format; Excel is skipped silently without openpyxl."""
        out = {"csv": self.to_csv(directory), "tex": self.to_latex(directory)}
        if excel:
            try:
                import pandas as pd

                path = os.path.join(directory, f"{self.name}.xlsx")
                pd.DataFrame(self.rows, columns=self.columns).to_excel(path, index=False)
                out["xlsx"] = path
            except Exception:  # noqa: BLE001 - openpyxl is optional
                pass
        return out


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if value != value:               # NaN
            return "n/a"
        if abs(value) >= 1e4 or (abs(value) < 1e-3 and value != 0):
            return f"{value:.3g}"
        return f"{value:.4g}"
    return str(value)


def _tex(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        text = text.replace(a, b)
    return text


def display_name(key: str) -> str:
    """Publication label for a model or ablation key."""
    return DISPLAY_NAMES.get(key, key)


# --------------------------------------------------------------------------------------
# Table 1 -- cohort
# --------------------------------------------------------------------------------------
def table_cohort(
    stats: Dict[str, Any], split_summary: Dict[str, Any], cohort: str,
    geometry: Any, noise: Any,
) -> Table:
    """Table 1: cohort and acquisition characteristics."""
    t = Table("table1_cohort", "Cohort, split and acquisition characteristics.",
              ["Characteristic", "Train", "Validation", "Test", "Total"])
    parts = ("train", "val", "test")
    t.add("Patients", *[split_summary[p]["patients"] for p in parts], stats["n_patients"])
    t.add("Slices", *[split_summary[p]["slices"] for p in parts], stats["n_slices"])
    for site in sorted(stats.get("slices_by_site", {})):
        t.add(f"Slices from {site}",
              *[split_summary[p]["sites"].get(site, 0) for p in parts],
              stats["slices_by_site"][site])
    for anat, n in sorted(stats.get("slices_by_anatomy", {}).items()):
        t.add(f"Slices, {anat}", "-", "-", "-", n)
    counts = list(stats.get("slices_per_patient", {}).values())
    if counts:
        t.add("Slices per patient (min/median/max)", "-", "-", "-",
              f"{min(counts)}/{sorted(counts)[len(counts)//2]}/{max(counts)}")
    t.add("Cohort source", "-", "-", "-", cohort)
    t.add("Reconstruction grid", "-", "-", "-",
          f"{geometry.image_size} x {geometry.image_size}")
    t.add("Geometry", "-", "-", "-",
          f"{geometry.mode}-beam, {geometry.n_angles} views, "
          f"{geometry.n_detectors} detector bins")
    t.add("Blank-scan intensity I0", "-", "-", "-", f"{noise.blank_photons_full:.0f} photons")
    t.add("Primary dose level", "-", "-", "-",
          f"{noise.primary_dose_fraction * 100:.0f}% of routine dose")
    t.add("Dose levels evaluated", "-", "-", "-",
          ", ".join(f"{d * 100:.0f}%" for d in noise.dose_fractions))
    t.add("Split fingerprint", "-", "-", "-", split_summary.get("fingerprint", "n/a"))
    return t


# --------------------------------------------------------------------------------------
# Table 2 -- architectures
# --------------------------------------------------------------------------------------
def table_architectures(profiles: Sequence[Any], cfg: Any) -> Table:
    """Table 2: architecture details and provenance of every compared model."""
    t = Table(
        "table2_architectures",
        "Architecture details. Provenance states why each model is in the comparison; "
        "all models share the patient split, preprocessing, resolution, augmentation "
        "policy, optimiser schedule and early-stopping rule.",
        ["Model", "Family", "Parameters", "GFLOPs/slice", "Provenance"],
    )
    families = {
        "fbp": "analytic", "sart_tv": "classical iterative", "dncnn": "CNN (residual)",
        "redcnn": "CNN (encoder-decoder)", "unet": "CNN (U-Net)",
        "edcnn": "CNN (edge-enhanced dense)", "ctformer": "CNN + windowed transformer",
        "wganvgg": "GAN (dual critic)",
        "unrolled_mlp": "unrolled + MLP prox", "unrolled_cnn": "unrolled + CNN prox",
        "unrolled_cnn_matched": "unrolled + CNN prox (param-matched)",
        "pikan": "unrolled + KAN prox (proposed)",
    }
    for p in profiles:
        t.add(display_name(p.model), families.get(p.model, "-"), p.parameters,
              round(p.gflops, 2), BASELINE_PROVENANCE.get(p.model, "-"))
    return t


# --------------------------------------------------------------------------------------
# Table 3 -- baseline comparison
# --------------------------------------------------------------------------------------
def table_baseline_comparison(
    estimates: Dict[str, Dict[str, Estimate]],
    metric_order: Sequence[str] = ("psnr", "ssim", "rmse_hu", "gmsd", "epi"),
    model_order: Optional[Sequence[str]] = None,
) -> Table:
    """Table 3: test-set performance with patient-level 95 % confidence intervals."""
    labels = {"psnr": "PSNR (dB)", "ssim": "SSIM", "rmse_hu": "RMSE (HU)",
              "mae_hu": "MAE (HU)", "gmsd": "GMSD", "epi": "EPI", "hfen": "HFEN",
              "dprime": "NPW d'", "cnr": "CNR"}
    t = Table(
        "table3_baseline_comparison",
        "Test-set reconstruction quality, mean [95 % CI] from a patient-level cluster "
        "bootstrap (2000 resamples, BCa).",
        ["Model"] + [labels.get(m, m) for m in metric_order],
    )
    order = model_order or sorted(estimates)
    for model in order:
        if model not in estimates:
            continue
        row = [display_name(model)]
        for metric in metric_order:
            est = estimates[model].get(metric)
            row.append(est.format(4 if metric in ("ssim", "gmsd", "epi") else 3)
                       if est else "n/a")
        t.add(*row)
    return t


# --------------------------------------------------------------------------------------
# Table 4 -- ablation
# --------------------------------------------------------------------------------------
def table_ablation(
    estimates: Dict[str, Dict[str, Estimate]],
    profiles: Dict[str, Any],
    grid: Dict[str, Dict[str, Any]],
    metric_order: Sequence[str] = ("psnr", "ssim", "rmse_hu"),
) -> Table:
    """Table 4: component ablation with the cost of every variant."""
    t = Table(
        "table4_ablation",
        "Ablation of the proposed components. Each variant removes or substitutes exactly "
        "one component; performance is mean [95 % CI] over test patients, and cost is "
        "measured on the single RTX 5090.",
        ["Variant", "Tests", "PSNR (dB)", "SSIM", "RMSE (HU)",
         "Params", "GFLOPs", "Peak VRAM (GB)", "Latency (ms)"],
    )
    for key, spec in grid.items():
        est = estimates.get(key, {})
        prof = profiles.get(key)
        t.add(
            spec["label"], spec["tests"],
            est["psnr"].format(3) if "psnr" in est else "n/a",
            est["ssim"].format(4) if "ssim" in est else "n/a",
            est["rmse_hu"].format(2) if "rmse_hu" in est else "n/a",
            prof.parameters if prof else "n/a",
            round(prof.gflops, 2) if prof else "n/a",
            round(prof.peak_vram_train_gb, 2) if prof else "n/a",
            round(prof.latency_ms_mean, 1) if prof else "n/a",
        )
    return t


# --------------------------------------------------------------------------------------
# Table 5 -- statistics
# --------------------------------------------------------------------------------------
def table_statistics(
    comparisons: Sequence[ComparisonResult], alpha: float = 0.05
) -> Table:
    """Table 5: paired statistical comparison against every baseline."""
    t = Table(
        "table5_statistics",
        "Paired comparison of the proposed model against every baseline at the patient "
        "level. Differences are proposed minus baseline with a paired bootstrap 95 % CI; "
        "p-values are two-sided Wilcoxon signed-rank, Holm-corrected across the family.",
        ["Comparison", "Metric", "Proposed", "Baseline", "Difference", "95 % CI",
         "Relative (%)", "p (raw)", "p (Holm)", "d_z", "n", "Significant"],
    )
    for c in comparisons:
        t.add(
            f"{display_name(c.model_a)} vs {display_name(c.model_b)}", c.metric,
            round(c.mean_a, 4), round(c.mean_b, 4), round(c.difference, 4),
            f"[{c.ci_low:.4g}, {c.ci_high:.4g}]",
            round(c.relative_percent, 2), _p(c.p_wilcoxon), _p(c.p_adjusted),
            round(c.effect_size, 2), c.n_patients,
            "yes" if c.significant else "no",
        )
    return t


def _p(value: float) -> str:
    if value != value:
        return "n/a"
    if value < 1e-4:
        return "<1e-4"
    return f"{value:.4f}"


# --------------------------------------------------------------------------------------
# Table 6 -- calibration
# --------------------------------------------------------------------------------------
def table_calibration(reports: Dict[str, Dict[str, Any]]) -> Table:
    """Table 6: uncertainty calibration before and after validation-fitted scaling."""
    t = Table(
        "table6_calibration",
        "Predictive-uncertainty calibration on the test set. The variance scale is fitted "
        "on validation data only. PICP is the empirical coverage of the nominal 95 % "
        "interval; ECE is the mean absolute coverage deviation across levels; AUSE is the "
        "area between the predicted and oracle sparsification curves.",
        ["Model", "Method", "NLL", "ECE", "PICP@0.95", "MPIW@0.95",
         "Spearman(sigma, |e|)", "AUSE", "Scale", "NLL (recal.)", "ECE (recal.)",
         "PICP@0.95 (recal.)"],
    )
    for model, rep in reports.items():
        recal = rep.get("recalibrated", {})
        t.add(
            display_name(model), rep.get("method", "-"),
            round(rep["nll"], 4), round(rep["ece"], 4),
            round(rep["coverage"].get("picp@0.95", float("nan")), 4),
            round(rep["coverage"].get("mpiw@0.95", float("nan")), 5),
            round(rep["spearman_sigma_error"], 3), round(rep["ause"], 4),
            round(recal.get("scale", float("nan")), 3) if recal else "n/a",
            round(recal.get("nll", float("nan")), 4) if recal else "n/a",
            round(recal.get("ece", float("nan")), 4) if recal else "n/a",
            round(recal.get("coverage", {}).get("picp@0.95", float("nan")), 4)
            if recal else "n/a",
        )
    return t


# --------------------------------------------------------------------------------------
# Table 7 -- robustness
# --------------------------------------------------------------------------------------
def table_robustness(
    results: Dict[str, Dict[str, Dict[str, float]]],
    metric: str = "psnr",
    reference_condition: str = "nominal",
) -> Table:
    """Table 7: performance under every stress condition, and the drop from nominal."""
    conditions: List[str] = []
    for per_condition in results.values():
        for cond in per_condition:
            if cond not in conditions:
                conditions.append(cond)
    t = Table(
        "table7_robustness",
        f"Robustness: {metric.upper()} under acquisition shifts applied at inference only "
        "(no fine-tuning). Delta is the change from the nominal training condition.",
        ["Model"] + [c for cond in conditions for c in (cond, f"{cond} delta")],
    )
    for model, per_condition in results.items():
        base = per_condition.get(reference_condition, {}).get(metric, float("nan"))
        row: List[Any] = [display_name(model)]
        for cond in conditions:
            value = per_condition.get(cond, {}).get(metric, float("nan"))
            row.append(round(value, 3))
            row.append(round(value - base, 3) if base == base else float("nan"))
        t.add(*row)
    return t


# --------------------------------------------------------------------------------------
# Table 8 -- computational analysis
# --------------------------------------------------------------------------------------
def table_computational(profiles: Sequence[Any], epoch_seconds: Optional[Dict[str, float]] = None,
                        total_seconds: Optional[Dict[str, float]] = None) -> Table:
    """Table 8: computational cost of every model on the single RTX 5090."""
    t = Table(
        "table8_computational",
        "Computational analysis on one NVIDIA RTX 5090 (32 GB). MACs include the CT "
        "projector; FLOPs are counted as two per MAC. VRAM is the measured peak during a "
        "forward+backward step at the calibrated batch size.",
        ["Model", "Params", "Trainable", "Disk (MB)", "GFLOPs", "Physics share (%)",
         "Peak VRAM infer (GB)", "Peak VRAM train (GB)", "Latency (ms/slice)",
         "Throughput (slices/s)", "Epoch (s)", "Total train (min)"],
    )
    for p in profiles:
        share = 100.0 * p.physics_macs / max(p.macs, 1)
        t.add(
            display_name(p.model), p.parameters, p.trainable_parameters,
            round(p.disk_size_mb, 2), round(p.gflops, 2), round(share, 1),
            round(p.peak_vram_gb, 2), round(p.peak_vram_train_gb, 2),
            round(p.latency_ms_mean, 2), round(p.throughput_slices_per_s, 2),
            round((epoch_seconds or {}).get(p.model, float("nan")), 1),
            round((total_seconds or {}).get(p.model, float("nan")) / 60.0, 1),
        )
    return t


# --------------------------------------------------------------------------------------
def table_gap_to_design(rows: Sequence[Dict[str, str]]) -> Table:
    """The gap-to-design traceability matrix, exported for the methods section."""
    t = Table(
        "table0_gap_to_design",
        "Traceability from the attached evidence base to every methodological decision "
        "and to the experiment that validates it.",
        ["Evidence from attached documents", "Identified limitation/gap",
         "Scientific implication", "Final design decision", "Validating experiment"],
    )
    for r in rows:
        t.add(r["evidence"], r["gap"], r["implication"], r["decision"], r["experiment"])
    return t


def table_prior_studies() -> Table:
    """Structured comparison against the prior studies identified in the review."""
    from .literature import PRIOR_STUDIES

    t = Table(
        "table9_prior_studies",
        "Prior studies identified in the attached systematic review. Fields reproduce "
        "what the review reports; 'not reported' means the review states the detail was "
        "not disclosed, which is itself one of its findings.",
        ["Study", "Dataset", "Task", "Architecture", "Validation", "Main metric",
         "External validation", "Explainability", "Calibration / uncertainty",
         "Major limitation"],
    )
    for s in PRIOR_STUDIES:
        t.add(s.study, s.dataset, s.task, s.architecture, s.validation, s.main_metric,
              s.external_validation, s.explainability, s.uncertainty, s.limitation)
    return t


def table_gap_responses() -> Table:
    """How the present design answers each recurring limitation of the prior studies."""
    from .literature import GAP_RESPONSES

    t = Table(
        "table10_gap_responses",
        "How the proposed design responds to each recurring limitation of the reviewed "
        "literature, and which experiment demonstrates the response.",
        ["Recurring limitation", "Observed in", "Response in this work"],
    )
    for row in GAP_RESPONSES:
        t.add(row["limitation"], row["seen_in"], row["response"])
    return t


def export_all(tables: Iterable[Table], directory: str) -> Dict[str, Dict[str, str]]:
    """Export a collection of tables and return the written paths."""
    return {t.name: t.export(directory) for t in tables}
