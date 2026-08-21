#!/usr/bin/env python3
"""Headless end-to-end execution of the PIKAN-Net study on one GPU.

Runs the same pipeline as ``notebooks/research_pipeline.ipynb`` without Jupyter:
prepare -> train every model sequentially -> evaluate -> statistics -> calibration ->
robustness -> figures -> tables -> interpretation.

Examples
--------
::

    python scripts/run_study.py --fast                    # quick verification run
    python scripts/run_study.py                           # full study
    python scripts/run_study.py --config config.yaml      # explicit configuration
    python scripts/run_study.py --cohort mayo_dicom --root /data/Mayo-LDCT
    python scripts/run_study.py --tier 1 --skip-robustness
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ldctkan.analysis import (  # noqa: E402
    PRIMARY_METRICS, SECONDARY_METRICS, collect_estimates, comparison_key, error_analysis,
    figure_calibration, figure_efficiency_tradeoff, figure_error_analysis,
    figure_learning_curves, figure_metric_comparison, figure_qualitative,
    figure_robustness, figure_spline_curves, figure_stage_decomposition,
    run_comparisons, subgroup_table, summarise_headline, write_interpretation,
)
from ldctkan.complexity import profile_all  # noqa: E402
from ldctkan.config import ExperimentConfig, scaled_geometry  # noqa: E402
from ldctkan.data import (  # noqa: E402
    class_imbalance_note, cohort_statistics, split_summary,
)
from ldctkan.env import config_hash, save_json  # noqa: E402
from ldctkan.explain import collect_spline_curves, decompose_stages  # noqa: E402
from ldctkan.figures import (  # noqa: E402
    figure_architecture, figure_cohort_flow, figure_evaluation_framework,
    figure_kan_block, figure_workflow,
)
from ldctkan.gpu import release  # noqa: E402
from ldctkan.metrics import circular_fov_mask, full_metric_suite  # noqa: E402
from ldctkan.models import DISPLAY_NAMES, build_model  # noqa: E402
from ldctkan.physics.radon import CTProjector  # noqa: E402
from ldctkan.pipeline import (  # noqa: E402
    ABLATION_GRID, ABLATION_PATH, GAP_TO_DESIGN, experiment_plan, plan_summary,
)
from ldctkan.robustness import (  # noqa: E402
    default_perturbations, kernel_variant_geometry,
)
from ldctkan.runner import prepare_study, run_study  # noqa: E402
from ldctkan.tables import (  # noqa: E402
    export_all, table_ablation, table_architectures, table_baseline_comparison,
    table_calibration, table_cohort, table_computational, table_gap_responses,
    table_gap_to_design, table_prior_studies, table_robustness, table_statistics,
)
from ldctkan.uncertainty import (  # noqa: E402
    VarianceScaler, evaluate_calibration, sparsification_error,
)

BASELINES = ["fbp", "sart_tv", "dncnn", "redcnn", "unet", "edcnn", "ctformer", "wganvgg"]
OPERATOR_CONTROLS = ["unrolled_mlp", "unrolled_cnn", "unrolled_cnn_matched"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None,
                   help="YAML/JSON configuration to load (default: built-in reference)")
    p.add_argument("--fast", action="store_true",
                   help="reduced geometry, cohort and schedule for a verification run")
    p.add_argument("--tier", type=int, default=2, choices=(1, 2, 3),
                   help="highest experiment tier to run (1 = main claim only)")
    p.add_argument("--cohort", type=str, default=None,
                   choices=("synthetic", "mayo_dicom", "npy", "nifti"))
    p.add_argument("--root", type=str, default=None, help="dataset root directory")
    p.add_argument("--output", type=str, default=None, help="results directory")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-calibrate-batch", action="store_true",
                   help="skip the VRAM batch-size probe and use the configured batch")
    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--skip-profile", action="store_true")
    p.add_argument("--baselines", type=str, default=None,
                   help="comma-separated subset of baselines to train")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    cfg.paths.project_root = repo

    if args.fast:
        cfg.experiment_id = "pikan_fast"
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
    for flag, path in (("cohort", "data.cohort"), ("root", "data.root"),
                       ("output", "paths.outputs"), ("epochs", "optim.epochs"),
                       ("seed", "runtime.seed")):
        value = getattr(args, flag)
        if value is not None:
            cfg = cfg.clone(**{path: value})
    return cfg


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    started = time.time()

    problems = cfg.geometry.validate()
    if problems:
        print("invalid geometry:", *problems, sep="\n  - ")
        return 2

    print("=" * 78)
    print(f"PIKAN-Net study  |  experiment_id={cfg.experiment_id}  "
          f"cohort={cfg.data.cohort}  tier<={args.tier}")
    print("=" * 78)

    # -- data ---------------------------------------------------------------------------
    study = prepare_study(cfg, log=print, run_integrity=True, lesion_inserts=True)
    cfg = study.cfg
    stats = cohort_statistics(study.records, study.integrity)
    print(class_imbalance_note(study.records))

    adjoint_err = study.projector.adjoint_error()
    print(f"\nprojector adjoint error: {adjoint_err:.3e} (must be < 1e-5)")
    if adjoint_err >= 1e-5:
        print("ABORT: projector and back-projector are not matched")
        return 3

    # -- architecture figures -----------------------------------------------------------
    probe = build_model("pikan", cfg, study.projector, study.device)
    figure_workflow(cfg.paths.figures)
    figure_cohort_flow(cfg.paths.figures, stats, split_summary(study.records, study.split),
                       study.integrity, cfg.data.cohort)
    figure_architecture(cfg.paths.figures, cfg)
    figure_kan_block(cfg.paths.figures, cfg, collect_spline_curves(probe, 3, 2))
    figure_evaluation_framework(cfg.paths.figures)
    release(probe)

    # -- sequential training ------------------------------------------------------------
    baselines = args.baselines.split(",") if args.baselines else BASELINES
    runs = experiment_plan(cfg, baselines, max_tier=args.tier, seeds=cfg.runtime.seeds)
    print("\n" + plan_summary(runs))
    results = run_study(runs, study, log=print, calibrate=not args.no_calibrate_batch)

    # -- complexity ---------------------------------------------------------------------
    profiles, profile_map = [], {}
    if not args.skip_profile:
        print("\n--- computational profiling (sequential) ---")
        profiles = profile_all(baselines + OPERATOR_CONTROLS + ["pikan"], cfg,
                               study.device, batch_size=1, iters=2, warmup=0, log=print)
        profile_map = {p.model: p for p in profiles}

    # -- statistics ---------------------------------------------------------------------
    estimates = collect_estimates(results, n_boot=cfg.evaluation.bootstrap_n,
                                  alpha=cfg.evaluation.bootstrap_alpha,
                                  seed=cfg.runtime.seed)
    comparisons = run_comparisons(results, "pikan", PRIMARY_METRICS,
                                  n_boot=cfg.evaluation.bootstrap_n,
                                  alpha=cfg.evaluation.bootstrap_alpha,
                                  seed=cfg.runtime.seed)
    headlines = [h for h in (summarise_headline(estimates, comparisons, m)
                             for m in PRIMARY_METRICS) if h is not None]
    print("\n--- headline findings ---")
    for h in headlines:
        print("*", h.sentence())
    save_json([c.to_dict() for c in comparisons],
              os.path.join(cfg.paths.statistical_tests, "model_comparisons.json"))

    # -- calibration --------------------------------------------------------------------
    calibration_reports: Dict[str, Any] = {}
    model = build_model("pikan", cfg, study.projector, study.device)
    best = os.path.join(cfg.paths.checkpoints, f"{cfg.experiment_id}__proposed", "best.pt")
    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=study.device,
                                         weights_only=False)["model"])

    val_err, val_sig = _collect_errors(model, study, "val")
    test_err, test_sig = _collect_errors(model, study, "test")
    if val_err is not None and test_err is not None:
        scaler = VarianceScaler().fit(val_err, val_sig, "val")
        report = evaluate_calibration(test_err, test_sig, scaler)
        report["method"] = "heteroscedastic head"
        report["sparsification"] = sparsification_error(test_err, test_sig)
        calibration_reports["pikan"] = report
        print(f"\ncalibration: ECE {report['ece']:.4f} -> "
              f"{report['recalibrated']['ece']:.4f} after validation-fitted scaling "
              f"(scale {scaler.scale:.3f})")

    # -- explainability -----------------------------------------------------------------
    curves = collect_spline_curves(model, max_modules=4, curves_per_module=4)
    figure_spline_curves(curves, cfg.paths.figures)
    batch = next(iter(study.loaders["test"]))
    data = study.simulators["test"](batch, study.device)
    decomp = decompose_stages(model, data["sino_low"][:1], data["counts"][:1])
    if decomp is not None:
        figure_stage_decomposition(decomp, cfg.paths.figures)
        print("physics share per stage:",
              [round(v, 3) for v in decomp.physics_share()])
    release(model)

    # -- robustness ---------------------------------------------------------------------
    robustness: Dict[str, Dict[str, Dict[str, float]]] = {}
    if not args.skip_robustness:
        print("\n--- robustness battery (inference only) ---")
        robustness = _run_robustness(cfg, study, ["pikan", "redcnn"])

    # -- figures ------------------------------------------------------------------------
    histories = {p["model"]: p["history"] for p in results.values() if p.get("history")}
    if histories:
        figure_learning_curves(histories, cfg.paths.figures)
    figure_metric_comparison(estimates, cfg.paths.figures, PRIMARY_METRICS)
    if profile_map:
        figure_efficiency_tradeoff(estimates, profile_map, cfg.paths.figures, "psnr")
    if calibration_reports:
        figure_calibration(calibration_reports, cfg.paths.figures)
    if robustness:
        figure_robustness(robustness, cfg.paths.figures, "psnr")

    by_run_key = {p["run_key"]: p for p in results.values()}
    if "proposed" in by_run_key:
        ea = error_analysis(by_run_key["proposed"]["evaluation"], "psnr")
        figure_error_analysis(ea, cfg.paths.figures)
        save_json(ea, os.path.join(cfg.paths.outputs, "error_analysis.json"))

    predictions = {}
    for payload in results.values():
        path = payload["evaluation"].get("predictions_file")
        if path and os.path.exists(path) and payload["run_key"] in (
            "proposed", "baseline_redcnn", "baseline_unet", "A1_prox_cnn"
        ):
            predictions[payload["model"]] = torch.load(path, weights_only=False)
    if predictions:
        figure_qualitative(predictions, cfg.paths.figures, case_index=0)

    # -- tables -------------------------------------------------------------------------
    tables = [
        table_gap_to_design(GAP_TO_DESIGN),
        table_prior_studies(),
        table_gap_responses(),
        table_cohort(stats, split_summary(study.records, study.split), cfg.data.cohort,
                     cfg.geometry, cfg.noise),
        table_baseline_comparison(estimates, PRIMARY_METRICS + SECONDARY_METRICS[:2]),
        table_statistics(comparisons, cfg.evaluation.bootstrap_alpha),
    ]
    if profiles:
        tables += [table_architectures(profiles, cfg), table_computational(profiles)]
    if calibration_reports:
        tables.append(table_calibration(calibration_reports))
    if robustness:
        tables.append(table_robustness(robustness, "psnr"))

    abl_key_map = {v: v for v in ABLATION_GRID}
    abl_key_map["full"] = "proposed"
    abl_estimates_raw = collect_estimates(
        {k: v for k, v in results.items() if v["run_key"] in abl_key_map.values()},
        n_boot=cfg.evaluation.bootstrap_n, seed=cfg.runtime.seed,
        key_fn=lambda p: p["run_key"],
    )
    abl_estimates = {v: abl_estimates_raw.get(k, {}) for v, k in abl_key_map.items()}
    tables.append(table_ablation(abl_estimates, {"full": profile_map.get("pikan")},
                                 ABLATION_GRID))

    written = export_all(tables, cfg.paths.tables)
    print(f"\nexported {len(written)} tables to {cfg.paths.tables}")

    # -- interpretation -----------------------------------------------------------------
    notes = [
        f"Cohort: {cfg.data.cohort}." + (
            " SYNTHETIC verification cohort -- these numbers verify that the pipeline "
            "runs correctly and must not be reported as scientific findings."
            if cfg.data.cohort == "synthetic" else
            " Real cohort; numbers are reportable under the stated protocol."),
        f"Split fingerprint {study.split.fingerprint()}; "
        f"{len(study.split.test)} test patients.",
        f"Projector adjoint error {adjoint_err:.2e}: the operator pair is matched, so "
        "the data-consistency step is a true descent direction.",
        "Inference is at the patient level throughout (cluster bootstrap, paired "
        "Wilcoxon, Holm correction within each metric family).",
    ]
    if args.fast:
        notes.append("--fast was used: reduced geometry, cohort and schedule.")
    path = write_interpretation(headlines, comparisons,
                                os.path.join(cfg.paths.outputs, "interpretation.md"), notes)

    save_json({
        "experiment_id": cfg.experiment_id,
        "cohort": cfg.data.cohort,
        "split_fingerprint": study.split.fingerprint(),
        "config_hash": config_hash(cfg.to_dict()),
        "seed": cfg.runtime.seed,
        "n_runs": len(results),
        "adjoint_error": adjoint_err,
        "environment": study.environment,
        "wall_clock_minutes": (time.time() - started) / 60.0,
        "fast": bool(args.fast),
    }, os.path.join(cfg.paths.outputs, "reproducibility.json"))

    print("\n" + "=" * 78)
    print(f"finished in {(time.time() - started) / 60:.1f} min")
    print(f"  results  -> {cfg.paths.outputs}")
    print(f"  figures  -> {cfg.paths.figures}")
    print(f"  tables   -> {cfg.paths.tables}")
    print(f"  summary  -> {path}")
    print("=" * 78)
    return 0


# --------------------------------------------------------------------------------------
def _collect_errors(model, study, partition: str, limit: int = 8):
    """Per-pixel error and predicted sigma over part of a partition."""
    errors, sigmas = [], []
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(study.loaders[partition]):
            if i >= limit:
                break
            data = study.simulators["val"](batch, study.device)
            out = model(data["sino_low"], data["counts"])
            log_var = out.get("log_var")
            if not torch.is_tensor(log_var):
                return None, None
            errors.append((out["output"].float() - data["image"].float()).cpu())
            sigmas.append(torch.exp(0.5 * log_var.float()).cpu())
    if not errors:
        return None, None
    return torch.cat(errors), torch.cat(sigmas)


def _run_robustness(cfg, study, model_names, max_batches: int = 4):
    """Evaluate each model under every perturbation, one model on the GPU at a time."""
    perturbations = default_perturbations(cfg.noise)
    mask = circular_fov_mask(cfg.geometry.image_size,
                             cfg.geometry.resolved_fov_radius(), study.device)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for name in model_names:
        run_key = "proposed" if name == "pikan" else f"baseline_{name}"
        ckpt = os.path.join(cfg.paths.checkpoints, f"{cfg.experiment_id}__{run_key}",
                            "best.pt")
        model = build_model(name, cfg, study.projector, study.device)
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location=study.device,
                                             weights_only=False)["model"])
        model.eval()
        per_condition: Dict[str, Dict[str, float]] = {}

        for pert in perturbations:
            base_projector = model.projector
            if pert.kind == "kernel":
                model.projector = CTProjector(
                    kernel_variant_geometry(cfg.geometry, pert.params["kernel"]),
                    study.device,
                )
            acc: Dict[str, List[float]] = {}
            with torch.no_grad():
                for i, batch in enumerate(study.loaders["test"]):
                    if i >= max_batches:
                        break
                    data = study.simulators["test"](
                        batch, study.device, pert.params.get("dose_fraction")
                    )
                    sino = data["sino_low"]
                    if pert.kind == "sinogram":
                        sino = pert.apply(sino, **pert.params)
                    pred = model(sino, data["counts"])["output"].float().clamp(0, 1)
                    if pert.kind == "image":
                        pred = pert.apply(pred, **pert.params).clamp(0, 1)
                    for k, v in full_metric_suite(pred, data["image"].float(), mask).items():
                        acc.setdefault(k, []).extend(v.tolist())
            model.projector = base_projector
            per_condition[pert.name] = {k: float(np.mean(v)) for k, v in acc.items()}

        out[name] = per_condition
        base = per_condition.get("nominal", {}).get("psnr", float("nan"))
        worst = min(
            ((c, m.get("psnr", float("nan"))) for c, m in per_condition.items()
             if c != "nominal"),
            key=lambda kv: kv[1], default=("n/a", float("nan")),
        )
        print(f"  {DISPLAY_NAMES.get(name, name):28s} nominal {base:.3f} dB | "
              f"worst condition {worst[0]} at {worst[1]:.3f} dB "
              f"(drop {worst[1] - base:+.3f})")
        release(model)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
