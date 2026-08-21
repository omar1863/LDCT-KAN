#!/usr/bin/env python3
"""Re-run the analysis stage from saved run artefacts, without retraining.

Every run writes a self-describing JSON payload to ``results/`` containing its config
hash, split fingerprint, seed and the full per-slice metric table.  That is deliberately
enough to reproduce every number in the paper, so the statistics, figures and tables can
be rebuilt at any time -- after a change to the analysis code, with different bootstrap
settings, or by a reviewer who has the artefacts but not the GPU.

Examples
--------
::

    python scripts/analyse_results.py
    python scripts/analyse_results.py --results results --experiment pikan_main
    python scripts/analyse_results.py --bootstrap 5000 --metric ssim
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ldctkan.analysis import (  # noqa: E402
    PRIMARY_METRICS, SECONDARY_METRICS, collect_estimates, error_analysis,
    figure_error_analysis, figure_metric_comparison, run_comparisons, subgroup_table,
    summarise_headline, write_interpretation,
)
from ldctkan.env import save_json  # noqa: E402
from ldctkan.models import DISPLAY_NAMES  # noqa: E402
from ldctkan.pipeline import ABLATION_GRID, GAP_TO_DESIGN  # noqa: E402
from ldctkan.tables import (  # noqa: E402
    export_all, table_ablation, table_baseline_comparison, table_gap_to_design,
    table_statistics,
)


def load_runs(results_dir: str, experiment: str | None) -> Dict[str, Dict[str, Any]]:
    """Load every run payload, skipping the pipeline's own summary files."""
    skip = {
        "study_index.json", "environment.json", "config.json", "reproducibility.json",
        "integrity_scan.json", "batch_calibration.json", "error_analysis.json",
        "artifact_manifest.json", "cross_validation.json",
        "reference_complexity_profile.json",
    }
    runs: Dict[str, Dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        name = os.path.basename(path)
        if name in skip:
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except json.JSONDecodeError:
            print(f"  skipping unreadable {name}")
            continue
        if not isinstance(payload, dict) or "evaluation" not in payload:
            continue
        if experiment and not str(payload.get("experiment_id", "")).startswith(experiment):
            continue
        runs[payload["experiment_id"]] = payload
    return runs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results", help="directory of run payloads")
    p.add_argument("--tables", default="tables")
    p.add_argument("--figures", default="figures")
    p.add_argument("--experiment", default=None,
                   help="only load runs whose experiment_id starts with this prefix")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--reference", default="pikan")
    p.add_argument("--metric", default="psnr")
    args = p.parse_args()

    runs = load_runs(args.results, args.experiment)
    if not runs:
        print(f"no run payloads found in {args.results}")
        return 1

    print(f"loaded {len(runs)} runs from {args.results}")
    fingerprints = {r.get("split_fingerprint") for r in runs.values()}
    cohorts = {r.get("cohort") for r in runs.values()}
    print(f"  split fingerprint(s): {sorted(f for f in fingerprints if f)}")
    print(f"  cohort(s):            {sorted(c for c in cohorts if c)}")
    if len(fingerprints) > 1:
        print("  WARNING: runs come from different splits and are NOT comparable; "
              "filter with --experiment before drawing any conclusion")
    for payload in sorted(runs.values(), key=lambda r: r["run_key"]):
        n = payload["evaluation"]["n_patients"]
        print(f"  {payload['run_key']:26s} model={payload['model']:22s} "
              f"seed={payload['seed']} patients={n}")

    # -- estimation and inference -------------------------------------------------------
    estimates = collect_estimates(runs, PRIMARY_METRICS + SECONDARY_METRICS,
                                  n_boot=args.bootstrap, alpha=args.alpha, seed=args.seed)
    comparisons = run_comparisons(runs, args.reference, PRIMARY_METRICS,
                                  n_boot=args.bootstrap, alpha=args.alpha, seed=args.seed)

    print("\n--- test-set performance (patient-level 95 % CI) ---")
    for model in sorted(estimates, key=lambda m: -estimates[m].get(
        "psnr", type("E", (), {"value": -1e9})()).value
    ):
        row = estimates[model]
        print(f"  {DISPLAY_NAMES.get(model, model):32s} "
              f"PSNR {row['psnr'].format(3) if 'psnr' in row else 'n/a':<28s} "
              f"SSIM {row['ssim'].format(4) if 'ssim' in row else 'n/a'}")

    print("\n--- paired comparisons vs the proposed model ---")
    for c in comparisons:
        verdict = "significant" if c.significant else "not significant"
        print(f"  [{c.metric:8s}] vs {DISPLAY_NAMES.get(c.model_b, c.model_b):32s} "
              f"{c.difference:+8.4f} [{c.ci_low:+.4f}, {c.ci_high:+.4f}] "
              f"p_adj={c.p_adjusted:.4g}  {verdict}")

    headlines = [h for h in (summarise_headline(estimates, comparisons, m)
                             for m in PRIMARY_METRICS) if h is not None]
    print("\n--- headline ---")
    for h in headlines:
        print("*", h.sentence())

    # -- ablation -----------------------------------------------------------------------
    key_map = {v: v for v in ABLATION_GRID}
    key_map["full"] = "proposed"
    by_run_key = collect_estimates(runs, PRIMARY_METRICS, n_boot=args.bootstrap,
                                   seed=args.seed, key_fn=lambda r: r["run_key"])
    ablation = {variant: by_run_key.get(run_key, {}) for variant, run_key in key_map.items()}

    # -- error analysis -----------------------------------------------------------------
    proposed = next((r for r in runs.values() if r["run_key"] == "proposed"), None)
    if proposed:
        ea = error_analysis(proposed["evaluation"], args.metric)
        figure_error_analysis(ea, args.figures)
        save_json(ea, os.path.join(args.results, "error_analysis.json"))
        print(f"\n--- error analysis ({args.metric}) ---")
        print(f"  median {ea['distribution']['median']:.3f}  "
              f"5th pct {ea['distribution']['p05']:.3f}  "
              f"95th pct {ea['distribution']['p95']:.3f}")
        print(f"  corr(quality, predicted sigma) = {ea['quality_vs_uncertainty_r']:.3f}")
        for group in ("by_site", "by_anatomy", "by_slice_position"):
            print(f"  {group}: " + "  ".join(
                f"{k}={v['mean']:.3f}(n={v['n']})" for k, v in ea[group].items()))

    print("\n--- subgroup performance by site ---")
    for model, groups in sorted(subgroup_table(runs, "site", args.metric).items()):
        spread = max(groups.values()) - min(groups.values()) if len(groups) > 1 else 0.0
        print(f"  {DISPLAY_NAMES.get(model, model):32s} " +
              "  ".join(f"{k}={v:.3f}" for k, v in groups.items()) +
              f"   spread={spread:.3f}")

    # -- figures and tables -------------------------------------------------------------
    figure_metric_comparison(estimates, args.figures, PRIMARY_METRICS)
    tables = [
        table_gap_to_design(GAP_TO_DESIGN),
        table_baseline_comparison(estimates, PRIMARY_METRICS + SECONDARY_METRICS[:2]),
        table_statistics(comparisons, args.alpha),
        table_ablation(ablation, {}, ABLATION_GRID),
    ]
    written = export_all(tables, args.tables)
    for name, paths in written.items():
        print(f"  {name:30s} -> {', '.join(sorted(paths))}")

    path = write_interpretation(
        headlines, comparisons, os.path.join(args.results, "interpretation.md"),
        [
            f"Re-analysed from {len(runs)} saved run payloads without retraining.",
            f"Cohort(s): {sorted(c for c in cohorts if c)}.",
            f"Split fingerprint(s): {sorted(f for f in fingerprints if f)}.",
            f"Bootstrap {args.bootstrap} resamples, alpha {args.alpha}, seed {args.seed}.",
        ],
    )
    print(f"\ninterpretation -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
