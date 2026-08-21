"""Sequential execution of the study: prepare, train, evaluate, persist.

One process, one GPU, one model resident at a time.  Every run writes a self-describing
bundle -- checkpoints, per-slice predictions, per-slice metrics, the split fingerprint,
the config and the environment record -- so that the analysis stage never has to re-run
a model and every reported number can be traced back to the file that produced it.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data.datasets import DoseSimulationBatcher, LDCTDataset, build_datasets, build_loader
from .data.discovery import discover, manifest_summary, save_manifest
from .data.integrity import cohort_statistics, integrity_report, scan_integrity
from .data.datasets import load_slice_hu
from .data.splits import (
    Split, assert_split_valid, build_leave_one_site_out, build_splits, filter_records,
    save_split, split_summary,
)
from .data.synthetic import SITE_PROFILES
from .engine import Trainer, TrainingHistory
from .env import capture_environment, config_hash, save_json, seed_everything
from .gpu import BatchPlan, GPUPlan, calibrate_batch_size, configure_single_gpu, release
from .losses import ReconstructionLoss
from .metrics import circular_fov_mask, full_metric_suite
from .models.registry import (
    ADVERSARIAL_MODELS, UNTRAINED_MODELS, build_critic, build_model,
)
from .physics.radon import CTProjector
from .pipeline import PlannedRun


# --------------------------------------------------------------------------------------
@dataclass
class Study:
    """Everything shared by every run: data, splits, physics and the GPU plan."""

    cfg: ExperimentConfig
    plan: GPUPlan
    records: List[Dict[str, Any]]
    split: Split
    datasets: Dict[str, LDCTDataset]
    loaders: Dict[str, DataLoader]
    projector: CTProjector
    simulators: Dict[str, DoseSimulationBatcher]
    integrity: Dict[str, Any]
    environment: Dict[str, Any]
    loso_splits: List[Split] = field(default_factory=list)

    @property
    def device(self) -> torch.device:
        return self.plan.device


def prepare_study(
    cfg: ExperimentConfig,
    log: Callable[[str], None] = print,
    run_integrity: bool = True,
    lesion_inserts: bool = True,
) -> Study:
    """Discover the cohort, check integrity, build patient-level splits and loaders."""
    cfg.paths.ensure()
    problems = cfg.geometry.validate()
    if problems:
        raise ValueError(
            "geometry is invalid; fix these before training:\n  - " + "\n  - ".join(problems)
        )

    plan = configure_single_gpu(
        reserve_fraction=cfg.runtime.reserve_fraction,
        target_fraction=cfg.runtime.target_fraction,
        enable_bf16=cfg.runtime.enable_bf16,
        enable_tf32=cfg.runtime.enable_tf32,
        activation_checkpointing=cfg.runtime.activation_checkpointing,
        use_torch_compile=cfg.runtime.use_torch_compile,
        benchmark_cudnn=cfg.runtime.benchmark_cudnn,
        deterministic=cfg.runtime.deterministic,
    )
    log(plan.summary())
    seed_everything(cfg.runtime.seed, cfg.runtime.deterministic)

    records = discover(cfg.data, cfg.geometry.image_size)
    log(f"cohort: {manifest_summary(records)}")
    save_manifest(records, os.path.join(cfg.paths.splits, "manifest.json"))

    integrity: Dict[str, Any] = {}
    if run_integrity:
        integrity = scan_integrity(
            records, lambda r: load_slice_hu(r, cfg.geometry.image_size)
        )
        log(integrity_report(integrity))
        save_json(
            {k: v for k, v in integrity.items() if k not in ("stats", "hashes")},
            os.path.join(cfg.paths.outputs, "integrity_scan.json"),
        )

    split = build_splits(
        records, cfg.data.train_frac, cfg.data.val_frac, cfg.data.test_frac,
        seed=cfg.runtime.seed, name="main",
    )
    assert_split_valid(records, split, integrity.get("duplicate_groups"))
    save_split(split, cfg.paths.splits)
    log(f"split {split.fingerprint()}: " + json.dumps(split_summary(records, split)))

    loso = build_leave_one_site_out(records, cfg.data.val_frac, cfg.runtime.seed)
    for s in loso:
        save_split(s, cfg.paths.splits)

    parts = {p: filter_records(records, getattr(split, p)) for p in ("train", "val", "test")}
    datasets = build_datasets(parts, cfg, lesion_inserts=lesion_inserts)
    loaders = {
        "train": build_loader(datasets["train"], cfg.data, shuffle=True, drop_last=True),
        "val": build_loader(datasets["val"], cfg.data, shuffle=False),
        "test": build_loader(datasets["test"], cfg.data, shuffle=False),
    }

    projector = CTProjector(cfg.geometry, plan.device)
    simulators = {
        "train": DoseSimulationBatcher(
            projector, cfg.noise, deterministic=False, site_profiles=SITE_PROFILES
        ).to(plan.device),
        "val": DoseSimulationBatcher(
            projector, cfg.noise, deterministic=True, site_profiles=SITE_PROFILES
        ).to(plan.device),
    }
    simulators["test"] = simulators["val"]

    env = capture_environment(cfg.paths.project_root)
    save_json(env.to_dict(), os.path.join(cfg.paths.outputs, "environment.json"))
    cfg.save(os.path.join(cfg.paths.outputs, "config.json"))

    return Study(
        cfg=cfg, plan=plan, records=records, split=split, datasets=datasets,
        loaders=loaders, projector=projector, simulators=simulators,
        integrity=integrity, environment=env.to_dict(), loso_splits=loso,
    )


# --------------------------------------------------------------------------------------
def calibrate_for_model(
    study: Study, model_name: str, target_effective_batch: int = 8,
    log: Callable[[str], None] = print,
) -> BatchPlan:
    """Run the VRAM probe for one model and return its batch plan.

    ``target_effective_batch`` is the same for every model in the comparison
    (``OptimConfig.effective_batch_size``).  The probe only decides how that batch is
    *split* into physical steps and accumulation, so a model that happens to fit less in
    VRAM is not also handed a different optimisation trajectory.
    """
    cfg = study.cfg
    criterion = ReconstructionLoss(cfg.loss, study.projector, cfg.noise).to(study.device)

    def step(batch_size: int) -> None:
        model = build_model(model_name, cfg, study.projector, study.device)
        model.train()
        sino = torch.randn(
            batch_size, 1, cfg.geometry.n_angles, cfg.geometry.n_detectors,
            device=study.device,
        ).abs() * 0.1
        counts = torch.full_like(sino, 1e4)
        target = torch.rand(
            batch_size, 1, cfg.geometry.image_size, cfg.geometry.image_size,
            device=study.device,
        )
        out = model(sino, counts)
        loss = criterion(out, target, sino, torch.ones_like(sino))["total"]
        if loss.requires_grad:
            loss.backward()
        release(model, out, loss)

    plan = calibrate_batch_size(
        step, study.plan, target_effective_batch=target_effective_batch,
        max_batch=study.cfg.runtime.max_batch_size_probe,
    )
    log(f"[{model_name}] {plan.summary()}")
    return plan


# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    study: Study,
    partition: str = "test",
    dose_fraction: Optional[float] = None,
    save_predictions_to: Optional[str] = None,
    max_saved: int = 24,
    tag: str = "",
) -> Dict[str, Any]:
    """Per-slice evaluation on a partition, returning metrics keyed by patient.

    Predictions are written to disk (capped at ``max_saved`` slices) so that the
    explainability, error-analysis and figure stages never need to re-run a model.
    """
    cfg = study.cfg
    model.eval()
    mask = circular_fov_mask(
        cfg.geometry.image_size, cfg.geometry.resolved_fov_radius(), study.device
    )
    loader = study.loaders[partition]
    simulator = study.simulators["val"]

    rows: List[Dict[str, Any]] = []
    saved: List[Dict[str, torch.Tensor]] = []
    t0 = time.time()

    for batch in loader:
        data = simulator(batch, study.device, dose_fraction)
        out = model(data["sino_low"], data["counts"])
        pred = out["output"].float().clamp(0.0, 1.0)
        target = data["image"].float()
        metrics = full_metric_suite(pred, target, mask)

        log_var = out.get("log_var")
        sigma = (
            torch.exp(0.5 * log_var.float()) if isinstance(log_var, torch.Tensor)
            else torch.zeros_like(pred)
        )

        for i in range(pred.shape[0]):
            row: Dict[str, Any] = {
                "patient_id": batch["patient_id"][i],
                "slice_index": int(batch["slice_index"][i]),
                "site": batch["site"][i],
                "anatomy": batch["anatomy"][i],
                "index": int(batch["index"][i]),
            }
            for key, value in metrics.items():
                row[key] = float(value[i])
            row["mean_sigma"] = float(sigma[i].mean())
            rows.append(row)

            if save_predictions_to is not None and len(saved) < max_saved:
                saved.append(
                    {
                        "index": int(batch["index"][i]),
                        "patient_id": batch["patient_id"][i],
                        "slice_index": int(batch["slice_index"][i]),
                        "pred": pred[i].cpu(),
                        "target": target[i].cpu(),
                        "fbp": data["fbp_low"][i].float().cpu(),
                        "sigma": sigma[i].cpu(),
                    }
                )

    elapsed = time.time() - t0
    result: Dict[str, Any] = {
        "tag": tag,
        "partition": partition,
        "dose_fraction": float(
            dose_fraction if dose_fraction is not None else cfg.noise.primary_dose_fraction
        ),
        "n_slices": len(rows),
        "n_patients": len({r["patient_id"] for r in rows}),
        "seconds": elapsed,
        "slices_per_second": len(rows) / max(elapsed, 1e-9),
        "rows": rows,
        "split_fingerprint": study.split.fingerprint(),
    }
    if save_predictions_to is not None and saved:
        os.makedirs(os.path.dirname(os.path.abspath(save_predictions_to)) or ".",
                    exist_ok=True)
        torch.save(saved, save_predictions_to)
        result["predictions_file"] = save_predictions_to
    return result


# --------------------------------------------------------------------------------------
def run_one(
    run: PlannedRun,
    study: Study,
    log: Callable[[str], None] = print,
    calibrate: bool = True,
    save_predictions: bool = True,
) -> Dict[str, Any]:
    """Train (if needed) and evaluate one planned run, then release the GPU."""
    cfg = study.cfg.clone(**run.overrides) if run.overrides else study.cfg
    seed = int(run.seed if run.seed is not None else cfg.runtime.seed)
    seed_everything(seed, cfg.runtime.deterministic)

    exp_id = run.experiment_id(cfg.experiment_id)
    ckpt_dir = os.path.join(cfg.paths.checkpoints, exp_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    log(f"\n=== {exp_id} | model={run.model} | seed={seed} | tier={run.tier} ===")

    model = build_model(run.model, cfg, study.projector, study.device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"parameters: {n_params:,}")

    history: Optional[TrainingHistory] = None
    batch_plan: Optional[BatchPlan] = None

    if run.model not in UNTRAINED_MODELS:
        if calibrate:
            release(model)
            # The *effective* batch is the fairness invariant, not the physical one: a
            # larger model gets a smaller physical batch and more accumulation steps, so
            # every model sees the same number of samples per optimiser update.
            batch_plan = calibrate_for_model(
                study, run.model, cfg.optim.effective_batch_size, log
            )
            cfg = cfg.clone(**{
                "data.batch_size": batch_plan.physical_batch_size,
                "optim.accum_steps": batch_plan.accumulation_steps,
            })
            study.loaders["train"] = build_loader(
                study.datasets["train"], cfg.data, shuffle=True, drop_last=True
            )
            model = build_model(run.model, cfg, study.projector, study.device)

        criterion = ReconstructionLoss(cfg.loss, study.projector, cfg.noise).to(study.device)
        critic = build_critic(cfg, study.device) if run.model in ADVERSARIAL_MODELS else None
        if critic is not None and cfg.optim.adversarial_weight <= 0:
            cfg = cfg.clone(**{"optim.adversarial_weight": 0.01,
                               "optim.perceptual_weight": 0.05})

        trainer = Trainer(
            model=model, cfg=cfg, plan=study.plan,
            train_loader=study.loaders["train"], val_loader=study.loaders["val"],
            simulators=study.simulators, criterion=criterion, critic=critic,
            checkpoint_dir=ckpt_dir, model_name=run.model, seed=seed, log_fn=log,
        )
        history = trainer.fit(resume=True)
        trainer.load_best()
        model = trainer.model
        release(trainer.optimizer, critic)

    pred_path = (
        os.path.join(cfg.paths.predictions, f"{exp_id}_test.pt") if save_predictions else None
    )
    evaluation = evaluate_model(model, study, "test", None, pred_path, tag=exp_id)

    payload: Dict[str, Any] = {
        "experiment_id": exp_id,
        "run_key": run.key,
        "kind": run.kind,
        "model": run.model,
        "seed": seed,
        "tier": run.tier,
        "parameters": n_params,
        "description": run.description,
        "config_hash": config_hash(cfg.to_dict()),
        "split_fingerprint": study.split.fingerprint(),
        "cohort": cfg.data.cohort,
        "batch_plan": batch_plan.to_dict() if batch_plan is not None else None,
        "history": history.to_dict() if history is not None else None,
        "evaluation": evaluation,
    }
    save_json(payload, os.path.join(cfg.paths.outputs, f"{exp_id}.json"))
    release(model)
    return payload


def run_study(
    runs: Sequence[PlannedRun],
    study: Study,
    log: Callable[[str], None] = print,
    calibrate: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Execute every planned run **sequentially**, freeing the GPU between runs."""
    results: Dict[str, Dict[str, Any]] = {}
    total = len(runs)
    for i, run in enumerate(runs, 1):
        log(f"\n########## run {i}/{total} ##########")
        payload = run_one(run, study, log, calibrate)
        results[payload["experiment_id"]] = payload
        release()
    save_json(
        {k: {kk: vv for kk, vv in v.items() if kk != "evaluation"} for k, v in results.items()},
        os.path.join(study.cfg.paths.outputs, "study_index.json"),
    )
    return results
