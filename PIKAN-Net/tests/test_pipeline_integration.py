"""End-to-end integration tests.

These run the real pipeline at a deliberately tiny scale. They are slower than the unit
tests but they are the ones that catch wiring mistakes: a config key that no longer
exists, a loader that yields the wrong dict, a trainer that never steps the scheduler.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

from ldctkan.analysis import (
    collect_estimates, comparison_key, error_analysis, run_comparisons,
    summarise_headline, write_interpretation,
)
from ldctkan.config import ExperimentConfig, scaled_geometry
from ldctkan.engine import Trainer
from ldctkan.losses import ReconstructionLoss
from ldctkan.models import build_model
from ldctkan.pipeline import ABLATION_GRID, GAP_TO_DESIGN, experiment_plan
from ldctkan.runner import evaluate_model, prepare_study, run_one
from ldctkan.tables import table_baseline_comparison, table_gap_to_design, table_statistics


@pytest.fixture(scope="module")
def tiny_cfg(tmp_path_factory) -> ExperimentConfig:
    root = tmp_path_factory.mktemp("study")
    cfg = ExperimentConfig()
    cfg.experiment_id = "integration"
    cfg.geometry = scaled_geometry(cfg.geometry, 48)
    cfg.paths.project_root = str(root)
    return cfg.clone(**{
        "data.synthetic_patients": 6,
        "data.synthetic_slices_per_patient": 2,
        "data.batch_size": 2,
        "data.num_workers": 0,
        "data.pin_memory": False,
        "data.persistent_workers": False,
        "model.base_channels": 6,
        # 3 stages so the depth and weight-sharing ablations are actually distinguishable
        # from the proposed model; at 1 stage there is nothing to share and E_stages_*
        # would be vacuous.
        "model.n_stages": 3,
        "model.kan_grid_size": 4,
        "optim.epochs": 1,
        "optim.warmup_epochs": 0,
        "evaluation.bootstrap_n": 100,
    })


@pytest.fixture(scope="module")
def study(tiny_cfg):
    return prepare_study(tiny_cfg, log=lambda m: None, run_integrity=True,
                         lesion_inserts=True)


def test_prepare_study_produces_a_valid_leak_free_study(study, tiny_cfg):
    assert set(study.loaders) == {"train", "val", "test"}
    train_ids = set(study.split.train)
    test_ids = set(study.split.test)
    assert train_ids and test_ids and not (train_ids & test_ids)
    assert study.projector.adjoint_error() < 1e-5
    assert os.path.exists(os.path.join(tiny_cfg.paths.splits, "main.json"))
    assert not study.integrity["duplicate_groups_across_patients"]


def test_batch_contains_everything_the_model_needs(study):
    batch = next(iter(study.loaders["train"]))
    data = study.simulators["train"](batch, study.device)
    assert set(data) >= {"image", "sino_low", "counts", "fbp_low", "weights"}
    assert torch.isfinite(data["sino_low"]).all()
    assert float(data["counts"].min()) >= 1.0
    assert data["weights"].mean().item() == pytest.approx(1.0, abs=1e-3)


def test_training_runs_and_writes_a_resumable_checkpoint(study, tiny_cfg, tmp_path):
    model = build_model("pikan", tiny_cfg, study.projector, study.device)
    criterion = ReconstructionLoss(tiny_cfg.loss, study.projector, tiny_cfg.noise)
    ckpt_dir = str(tmp_path / "ckpt")

    trainer = Trainer(
        model=model, cfg=tiny_cfg, plan=study.plan,
        train_loader=study.loaders["train"], val_loader=study.loaders["val"],
        simulators=study.simulators, criterion=criterion,
        checkpoint_dir=ckpt_dir, model_name="pikan", seed=0, log_fn=lambda m: None,
    )
    history = trainer.fit(resume=False)

    assert len(history.epochs) == tiny_cfg.optim.epochs
    row = history.epochs[0]
    assert row["train_loss"] == row["train_loss"]        # not NaN
    assert "psnr" in row["metrics"] and "ssim" in row["metrics"]
    assert os.path.exists(os.path.join(ckpt_dir, "best.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "last.pt"))

    payload = torch.load(os.path.join(ckpt_dir, "last.pt"), map_location="cpu",
                         weights_only=False)
    for key in ("model", "optimizer", "scheduler", "epoch", "config", "seed"):
        assert key in payload, key

    resumed = Trainer(
        model=build_model("pikan", tiny_cfg, study.projector, study.device),
        cfg=tiny_cfg, plan=study.plan, train_loader=study.loaders["train"],
        val_loader=study.loaders["val"], simulators=study.simulators,
        criterion=criterion, checkpoint_dir=ckpt_dir, model_name="pikan", seed=0,
        log_fn=lambda m: None,
    )
    resumed._maybe_resume()
    assert resumed.start_epoch == tiny_cfg.optim.epochs

    # resuming must not erase the record: fit() rewrites history.json on every call, so a
    # resume of an already-finished run would otherwise blank the learning curve and the
    # best metric for precisely the runs that completed.
    assert len(resumed.history.epochs) == len(history.epochs)
    assert resumed.history.best_epoch == history.best_epoch
    assert resumed.history.best_metric == pytest.approx(history.best_metric)

    replayed = resumed.fit(resume=True)
    assert len(replayed.epochs) == len(history.epochs)
    assert replayed.best_epoch == history.best_epoch


def test_evaluation_returns_patient_keyed_rows(study, tiny_cfg, tmp_path):
    model = build_model("fbp", tiny_cfg, study.projector, study.device)
    pred_file = str(tmp_path / "preds.pt")
    evaluation = evaluate_model(model, study, "test", save_predictions_to=pred_file,
                                max_saved=2, tag="fbp")
    assert evaluation["n_slices"] > 0
    assert evaluation["n_patients"] == len(study.split.test)
    assert evaluation["split_fingerprint"] == study.split.fingerprint()
    row = evaluation["rows"][0]
    for key in ("patient_id", "slice_index", "site", "anatomy", "psnr", "ssim", "rmse_hu"):
        assert key in row, key
    saved = torch.load(pred_file, weights_only=False)
    assert len(saved) == 2 and "pred" in saved[0] and "target" in saved[0]


def test_full_run_one_produces_a_traceable_payload(study, tiny_cfg):
    runs = experiment_plan(tiny_cfg, ["fbp"], max_tier=1)
    payload = run_one(runs[0], study, log=lambda m: None, calibrate=False,
                      save_predictions=False)
    for key in ("experiment_id", "model", "seed", "config_hash", "split_fingerprint",
                "cohort", "evaluation"):
        assert key in payload, key
    assert payload["split_fingerprint"] == study.split.fingerprint()
    assert os.path.exists(
        os.path.join(tiny_cfg.paths.outputs, f"{payload['experiment_id']}.json")
    )


def test_analysis_stage_runs_on_two_models(study, tiny_cfg, tmp_path):
    # payloads must carry `kind` and `run_key`: comparison_key() uses them to keep
    # ablation variants from colliding with the proposed model.
    results = {}
    for name in ("fbp", "sart_tv"):
        model = build_model(name, tiny_cfg, study.projector, study.device)
        results[name] = {
            "model": name, "run_key": f"baseline_{name}", "kind": "baseline",
            "evaluation": evaluate_model(model, study, "test", tag=name),
        }
    estimates = collect_estimates(results, n_boot=100, seed=0)
    assert "fbp" in estimates and "psnr" in estimates["fbp"]
    est = estimates["fbp"]["psnr"]
    assert est.ci_low <= est.value <= est.ci_high

    comparisons = run_comparisons(results, "sart_tv", ("psnr",), n_boot=100, seed=0)
    assert comparisons and comparisons[0].n_patients == len(study.split.test)

    headline = summarise_headline(estimates, comparisons, "psnr", proposed="sart_tv")
    assert headline is not None and "PSNR" in headline.sentence().upper()

    ea = error_analysis(results["fbp"]["evaluation"], "psnr")
    assert ea["by_site"] and ea["by_anatomy"] and ea["distribution"]["median"] > 0

    out = write_interpretation([headline], comparisons, str(tmp_path / "interp.md"))
    text = open(out).read()
    assert "Comparison ledger" in text

    for table in (table_gap_to_design(GAP_TO_DESIGN),
                  table_baseline_comparison(estimates, ("psnr", "ssim")),
                  table_statistics(comparisons)):
        paths = table.export(str(tmp_path))
        assert os.path.exists(paths["csv"]) and os.path.exists(paths["tex"])
        assert len(table) > 0


def _fake_rows(psnr: float, n_patients: int = 6):
    return {"rows": [
        {"patient_id": f"P{i}", "slice_index": 0, "site": "SITE_A", "anatomy": "abdomen",
         "psnr": psnr + 0.01 * i, "ssim": 0.9, "rmse_hu": 20.0, "mae_hu": 15.0,
         "gmsd": 0.01, "epi": 0.9, "hfen": 0.1, "mean_sigma": 0.01}
        for i in range(n_patients)
    ]}


def test_ablation_runs_do_not_collide_with_the_proposed_model():
    """Every ablation variant also reports ``model == "pikan"``.

    Keying the comparison by model name alone would collapse ``proposed`` and every
    ablation onto one entry, and whichever was written last would masquerade as the
    proposed model in the baseline table, the statistical tests and the headline claim --
    silently, and in the direction that matters most.
    """
    results = {
        "e__proposed": {"run_key": "proposed", "kind": "proposed", "model": "pikan",
                        "evaluation": _fake_rows(41.0)},
        "e__A1": {"run_key": "A1_prox_cnn", "kind": "ablation", "model": "pikan",
                  "evaluation": _fake_rows(39.0)},
        "e__A2": {"run_key": "A2_prox_mlp", "kind": "ablation", "model": "pikan",
                  "evaluation": _fake_rows(38.0)},
        "e__B": {"run_key": "B_no_data_consistency", "kind": "ablation", "model": "pikan",
                 "evaluation": _fake_rows(37.0)},
        "e__A4": {"run_key": "A4_prox_cnn_matched", "kind": "ablation",
                  "model": "unrolled_cnn_matched", "evaluation": _fake_rows(40.5)},
        "e__redcnn": {"run_key": "baseline_redcnn", "kind": "baseline", "model": "redcnn",
                      "evaluation": _fake_rows(40.0)},
    }
    estimates = collect_estimates(results, ("psnr",), n_boot=200, seed=0)
    assert set(estimates) == {"pikan", "unrolled_cnn_matched", "redcnn"}
    assert estimates["pikan"]["psnr"].value == pytest.approx(41.025, abs=0.01)

    comparisons = run_comparisons(results, "pikan", ("psnr",), n_boot=200, seed=0)
    assert {c.model_b for c in comparisons} == {"unrolled_cnn_matched", "redcnn"}
    assert all(c.difference > 0 for c in comparisons)

    # the ablation table keys by run_key, so every variant gets its own row
    ablation = collect_estimates(results, ("psnr",), n_boot=200, seed=0,
                                 key_fn=lambda p: p["run_key"])
    assert len(ablation) == len(results)

    assert comparison_key({"run_key": "A1_prox_cnn", "kind": "ablation",
                           "model": "pikan"}) is None


def test_every_planned_ablation_actually_differs_from_the_proposed_model(tiny_cfg, study):
    """Walk the real runner path for every planned run and prove the overrides took.

    `run_one` clones the config with the run's overrides and calls `build_model`. This
    test reproduces exactly that and checks the resulting model, rather than checking the
    override dict -- which is what let a discarded `prox_type` reach a live study.
    """
    from ldctkan.models import build_model, count_parameters
    from ldctkan.pipeline import experiment_plan

    runs = experiment_plan(tiny_cfg, ["redcnn"], max_tier=2)
    built: Dict[str, Any] = {}
    for run in runs:
        cfg = tiny_cfg.clone(**run.overrides) if run.overrides else tiny_cfg
        model = build_model(run.model, cfg, study.projector, study.device)
        built[run.key] = {
            "params": count_parameters(model),
            "prox": getattr(getattr(model, "cfg", None), "prox_type", None),
            "dc": getattr(getattr(model, "cfg", None), "use_data_consistency", None),
            "sino": getattr(model, "sino_net", None) is not None,
            "unc": getattr(model, "unc_head", None) is not None,
            "stages": getattr(model, "n_stages", None),
        }

    proposed = built["proposed"]
    assert proposed["prox"] == "kan" and proposed["dc"] is True
    assert proposed["sino"] is True and proposed["unc"] is True

    assert built["A1_prox_cnn"]["prox"] == "cnn"
    assert built["A2_prox_mlp"]["prox"] == "mlp"
    assert built["B_no_data_consistency"]["dc"] is False
    assert built["C_no_sinogram_branch"]["sino"] is False
    assert built["D_no_uncertainty"]["unc"] is False
    assert built["E_stages_2"]["stages"] == 2
    assert built["E_stages_4"]["stages"] == 4

    # every ablation must differ from the proposed model in at least one built property
    for key, spec in built.items():
        if key in ("proposed",) or key.startswith("baseline_"):
            continue
        assert spec != proposed, f"ablation {key} built an identical model to the proposed one"


def test_ablation_variants_all_build_and_run(study, tiny_cfg):
    from ldctkan.models.registry import build_ablation_variant

    batch = next(iter(study.loaders["test"]))
    data = study.simulators["test"](batch, study.device)
    for variant in ABLATION_GRID:
        model = build_ablation_variant(variant, tiny_cfg, study.projector, study.device)
        with torch.no_grad():
            out = model(data["sino_low"], data["counts"])
        assert torch.isfinite(out["output"]).all(), variant
