"""Data-integrity, leakage, metric and statistical-inference tests."""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch

from ldctkan.config import ExperimentConfig, scaled_geometry
from ldctkan.data import (
    DoseSimulationBatcher, LeakageError, SITE_PROFILES, Split, assert_no_duplicate_overlap,
    assert_no_patient_overlap, assert_split_valid, build_cohort_index, build_cv_folds,
    build_datasets, build_leave_one_site_out, build_loader, build_splits, discover,
    filter_records, find_duplicate_groups, load_slice_hu, load_split, make_phantom,
    save_split, scan_integrity, split_summary, SyntheticCohortSpec,
)
from ldctkan.metrics import (
    circular_fov_mask, cnr, full_metric_suite, gmsd, mtf50, noise_power_spectrum,
    npwmf_dprime, psnr, ssim,
)
from ldctkan.physics.radon import CTProjector
from ldctkan.stats import (
    aggregate_by_patient, benjamini_hochberg, bootstrap_ci, cliffs_delta, cohens_dz,
    compare_models, holm_bonferroni, paired_bootstrap_difference, wilcoxon_signed_rank,
)
from ldctkan.uncertainty import VarianceScaler, evaluate_calibration


# --- cohort ---------------------------------------------------------------------------
def test_phantom_has_realistic_hu_and_anatomy():
    for anatomy in ("abdomen", "thorax"):
        img, lesions = make_phantom(128, 4321, 3, 8, anatomy)
        assert img.shape == (128, 128)
        assert float(img.min()) == pytest.approx(-1000.0, abs=1.0)   # air
        assert float(img.max()) > 400.0                              # bone
        soft = img[(img > -50) & (img < 150)]
        assert 0.0 < float(soft.mean()) < 100.0                      # soft tissue window
        assert lesions


def test_slices_of_one_patient_are_correlated():
    """This is what makes patient-level splitting necessary rather than merely tidy."""
    a, _ = make_phantom(128, 999, 3, 12, "abdomen")
    b, _ = make_phantom(128, 999, 4, 12, "abdomen")
    c, _ = make_phantom(128, 1000, 3, 12, "abdomen")
    same = float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])
    other = float(torch.corrcoef(torch.stack([a.flatten(), c.flatten()]))[0, 1])
    assert same > other
    assert same > 0.9


def test_each_patient_belongs_to_one_site():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=10, slices_per_patient=4))
    sites = {}
    for r in records:
        sites.setdefault(r["patient_id"], set()).add(r["site"])
    assert all(len(v) == 1 for v in sites.values())


# --- splits and leakage ---------------------------------------------------------------
@pytest.mark.parametrize("n_patients", [6, 12, 40, 137])
def test_split_fractions_are_honoured_globally(n_patients):
    records = build_cohort_index(
        SyntheticCohortSpec(n_patients=n_patients, slices_per_patient=4)
    )
    split = build_splits(records, 0.6, 0.15, 0.25, seed=1337)
    total = len(split.train) + len(split.val) + len(split.test)
    assert total == n_patients                                  # nobody is dropped
    assert split.train and split.val and split.test             # nothing is empty
    if n_patients >= 20:
        assert abs(len(split.train) / total - 0.60) < 0.06
        assert abs(len(split.val) / total - 0.15) < 0.06
        assert abs(len(split.test) / total - 0.25) < 0.06


def test_split_is_stratified_by_site():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=40, slices_per_patient=6))
    summary = split_summary(records, build_splits(records, 0.6, 0.15, 0.25, seed=1337))
    for part in ("train", "val", "test"):
        assert len(summary[part]["sites"]) > 1, f"{part} saw only one site"


def test_patient_overlap_is_detected():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=12, slices_per_patient=3))
    split = build_splits(records, 0.6, 0.15, 0.25, seed=1)
    leaky = Split(train=split.train + [split.test[0]], val=split.val, test=split.test)
    with pytest.raises(LeakageError):
        assert_no_patient_overlap(leaky)


def test_cross_partition_duplicates_are_detected():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=12, slices_per_patient=3))
    split = build_splits(records, 0.6, 0.15, 0.25, seed=1)
    train_idx = next(i for i, r in enumerate(records) if r["patient_id"] in split.train)
    test_idx = next(i for i, r in enumerate(records) if r["patient_id"] in split.test)
    with pytest.raises(LeakageError):
        assert_no_duplicate_overlap(records, split, [[train_idx, test_idx]])


def test_split_file_tampering_is_detected():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=12, slices_per_patient=3))
    split = build_splits(records, 0.6, 0.15, 0.25, seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = save_split(split, tmp)
        assert load_split(path).fingerprint() == split.fingerprint()
        payload = json.load(open(path))
        payload["train"].append("INJECTED")
        json.dump(payload, open(path, "w"))
        with pytest.raises(LeakageError):
            load_split(path)


def test_cv_folds_test_every_patient_exactly_once():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=20, slices_per_patient=3))
    folds = build_cv_folds(records, n_folds=5, seed=7)
    seen = [p for f in folds for p in f.test]
    assert sorted(seen) == sorted({r["patient_id"] for r in records})
    for fold in folds:
        assert_split_valid(records, fold)


def test_leave_one_site_out_holds_out_a_whole_site():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=16, slices_per_patient=3))
    folds = build_leave_one_site_out(records)
    assert len(folds) == 2
    for fold in folds:
        held = {r["site"] for r in records if r["patient_id"] in set(fold.test)}
        trained = {r["site"] for r in records if r["patient_id"] in set(fold.train)}
        assert held.isdisjoint(trained), "a held-out site appeared in training"


def test_integrity_scan_separates_within_and_cross_patient_duplicates():
    records = build_cohort_index(SyntheticCohortSpec(n_patients=6, slices_per_patient=4))
    scan = scan_integrity(records, lambda r: load_slice_hu(r, 64))
    assert not scan["failed"] and not scan["nan"] and not scan["constant"]
    assert not scan["duplicate_groups_across_patients"], "cross-patient duplicate found"


def test_duplicate_detector_finds_identical_images():
    from ldctkan.data import dhash

    img = torch.rand(32, 32)
    hashes = [dhash(img), dhash(img), dhash(torch.rand(32, 32))]
    groups = find_duplicate_groups(hashes, [img, img, torch.rand(32, 32)])
    assert any(set(g) == {0, 1} for g in groups)


# --- data pipeline --------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_study():
    cfg = ExperimentConfig()
    cfg.geometry = scaled_geometry(cfg.geometry, 64)
    cfg = cfg.clone(**{
        "data.synthetic_patients": 8, "data.synthetic_slices_per_patient": 3,
        "data.num_workers": 0, "data.pin_memory": False,
        "data.persistent_workers": False,
    })
    records = discover(cfg.data, cfg.geometry.image_size)
    split = build_splits(records, 0.5, 0.25, 0.25, seed=3)
    parts = {p: filter_records(records, getattr(split, p)) for p in ("train", "val", "test")}
    datasets = build_datasets(parts, cfg, lesion_inserts=True)
    return cfg, records, split, datasets


def test_evaluation_noise_is_deterministic_and_training_noise_is_not(tiny_study):
    cfg, _, _, datasets = tiny_study
    loader = build_loader(datasets["test"], cfg.data, batch_size=2)
    batch = next(iter(loader))
    projector = CTProjector(cfg.geometry)

    fixed = DoseSimulationBatcher(projector, cfg.noise, deterministic=True,
                                  site_profiles=SITE_PROFILES)
    assert torch.equal(fixed(batch, "cpu")["sino_low"], fixed(batch, "cpu")["sino_low"])

    stochastic = DoseSimulationBatcher(projector, cfg.noise, deterministic=False)
    assert not torch.equal(stochastic(batch, "cpu")["sino_low"],
                           stochastic(batch, "cpu")["sino_low"])


def test_dataset_returns_patient_metadata(tiny_study):
    cfg, _, _, datasets = tiny_study
    batch = next(iter(build_loader(datasets["test"], cfg.data, batch_size=2)))
    for key in ("image", "patient_id", "slice_index", "site", "anatomy", "noise_seed"):
        assert key in batch
    assert batch["image"].shape[-2:] == (cfg.geometry.image_size,) * 2


# --- metrics --------------------------------------------------------------------------
def test_psnr_and_ssim_are_perfect_on_identical_images():
    x = torch.rand(2, 1, 32, 32)
    assert float(ssim(x, x).mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(psnr(x, x).mean()) > 100.0


def test_metrics_move_in_the_expected_direction():
    torch.manual_seed(0)
    target = torch.rand(2, 1, 64, 64)
    mild = (target + 0.01 * torch.randn_like(target)).clamp(0, 1)
    harsh = (target + 0.08 * torch.randn_like(target)).clamp(0, 1)
    a, b = full_metric_suite(mild, target), full_metric_suite(harsh, target)
    assert float(a["psnr"].mean()) > float(b["psnr"].mean())
    assert float(a["ssim"].mean()) > float(b["ssim"].mean())
    assert float(a["rmse_hu"].mean()) < float(b["rmse_hu"].mean())
    assert float(a["gmsd"].mean()) < float(b["gmsd"].mean())
    assert float(a["hfen"].mean()) < float(b["hfen"].mean())


def test_mtf50_of_an_ideal_edge_is_nyquist():
    edge = torch.zeros(32, 64)
    edge[:, 32:] = 1.0
    assert mtf50(edge) == pytest.approx(0.5, abs=0.02)
    blurred = torch.nn.functional.avg_pool2d(edge[None, None], 5, 1, 2)[0, 0]
    assert mtf50(blurred) < mtf50(edge)


def test_cnr_matches_its_definition():
    """Contrast 0.05 over noise sigma 0.01 must give CNR ~= 5."""
    torch.manual_seed(0)
    lesion = circular_fov_mask(64, 6)
    background = (~circular_fov_mask(64, 12)) & circular_fov_mask(64, 28)
    img = 0.05 * lesion.float() + 0.01 * torch.randn(1, 1, 64, 64)
    assert float(cnr(img, lesion, background)) == pytest.approx(5.0, rel=0.15)


def test_dprime_increases_with_contrast():
    torch.manual_seed(0)
    lesion = circular_fov_mask(64, 6)
    background = (~circular_fov_mask(64, 12)) & circular_fov_mask(64, 28)
    noise = 0.01 * torch.randn(1, 1, 64, 64)
    low = npwmf_dprime(0.02 * lesion.float() + noise, lesion.float(), background)
    high = npwmf_dprime(0.08 * lesion.float() + noise, lesion.float(), background)
    assert float(high) > float(low)


def test_nps_detects_correlated_noise():
    """White noise peaks at high frequency; smoothed noise shifts the peak down."""
    torch.manual_seed(0)
    white = torch.randn(1, 1, 128, 128)
    smooth = torch.nn.functional.avg_pool2d(white, 5, 1, 2)
    _, nps_white = noise_power_spectrum(white)
    _, nps_smooth = noise_power_spectrum(smooth)
    centroid = lambda n: float((torch.arange(n.numel()) * n).sum() / n.sum().clamp_min(1e-12))
    assert centroid(nps_smooth) < centroid(nps_white)


# --- statistics -----------------------------------------------------------------------
def test_wilcoxon_matches_the_exact_distribution():
    """n=8, all differences positive -> p = 2 / 2^8."""
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    assert wilcoxon_signed_rank(a, b) == pytest.approx(2.0 / 2 ** 8, rel=1e-9)


def test_wilcoxon_handles_ties_and_identical_samples():
    assert wilcoxon_signed_rank([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0


def test_bootstrap_ci_brackets_the_mean():
    values = [10.0 + 0.1 * i for i in range(30)]
    est = bootstrap_ci(values, n_boot=2000, seed=0)
    assert est.ci_low < est.value < est.ci_high
    assert est.value == pytest.approx(sum(values) / len(values), rel=1e-9)


def test_patient_aggregation_weights_patients_equally():
    """A patient with many slices must not dominate the estimate."""
    values = [10.0] * 100 + [20.0]
    pids = ["A"] * 100 + ["B"]
    ids, means = aggregate_by_patient(values, pids)
    assert ids == ["A", "B"] and means == [10.0, 20.0]
    assert sum(means) / len(means) == 15.0            # not ~10.1


def test_paired_bootstrap_detects_a_real_difference():
    a = [10.0 + 0.01 * i for i in range(25)]
    b = [9.0 + 0.01 * i for i in range(25)]
    diff, lo, hi, p = paired_bootstrap_difference(a, b, n_boot=2000, seed=0)
    assert diff == pytest.approx(1.0, rel=1e-6)
    assert lo > 0 and hi > 0
    assert p < 0.05


def test_holm_and_bh_adjustments():
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_holm_is_monotone_and_bounded():
    ps = [0.001, 0.01, 0.02, 0.2, 0.9]
    adjusted = holm_bonferroni(ps)
    assert all(0.0 <= a <= 1.0 for a in adjusted)
    assert adjusted == sorted(adjusted)


def test_effect_sizes():
    a = [1.0, 2.0, 3.0, 4.0]
    assert cliffs_delta(a, [0.0, 0.0, 0.0, 0.0]) == 1.0
    assert cohens_dz(a, [0.5, 1.5, 2.5, 3.5]) == float("inf")   # zero variance in d


def test_compare_models_flags_only_favourable_significant_results():
    per_patient = {
        "pikan": {f"p{i}": 10.5 + 0.01 * i for i in range(20)},
        "weak": {f"p{i}": 9.5 + 0.01 * i for i in range(20)},
        "strong": {f"p{i}": 11.5 + 0.01 * i for i in range(20)},
    }
    results = {c.model_b: c for c in
               compare_models(per_patient, "pikan", "psnr", higher_is_better=True,
                              n_boot=500, seed=0)}
    assert results["weak"].significant is True
    assert results["strong"].significant is False       # losing must never be "significant"
    assert results["strong"].difference < 0


# --- figure helpers -------------------------------------------------------------------
def test_hu_window_squeezes_batch_and_channel_axes():
    """CT tensors travel as (B,1,H,W) or (1,H,W); imshow only accepts 2-D.

    Leaving the squeeze to call sites is how the qualitative figure came to crash at the
    very end of a completed study run, after every model had already been trained.
    """
    from ldctkan.figures import hu_window

    for shape in ((1, 1, 32, 32), (1, 32, 32), (32, 32)):
        assert hu_window(torch.rand(*shape)).shape == (32, 32)
    with pytest.raises(ValueError):
        hu_window(torch.rand(2, 1, 32, 32))       # ambiguous: which sample?


def test_hu_window_maps_the_display_window_to_unit_range():
    from ldctkan.figures import hu_window

    lo, hi = -160.0, 240.0
    hu_min, hu_max = -1024.0, 3071.0
    norm = lambda hu: (hu - hu_min) / (hu_max - hu_min)  # noqa: E731
    img = torch.tensor([[norm(lo), norm(hi)], [norm(-1000.0), norm(2000.0)]])
    out = hu_window(img, hu_min, hu_max, (lo, hi))
    assert out[0, 0] == pytest.approx(0.0, abs=1e-5)
    assert out[0, 1] == pytest.approx(1.0, abs=1e-5)
    assert out[1, 0] == 0.0 and out[1, 1] == 1.0        # clipped outside the window


def test_headline_states_metric_polarity_correctly():
    """A max-metric headline must read 'Higher is better', a min-metric one 'Lower'."""
    from ldctkan.analysis import Headline

    up = Headline("psnr", "pikan", "redcnn", 41.0, 40.0, 1.0, 2.5, (0.5, 1.5),
                  0.01, True, "max", 10)
    down = Headline("rmse_hu", "pikan", "redcnn", 20.0, 25.0, -5.0, -20.0, (-6.0, -4.0),
                    0.01, True, "min", 10)
    assert "Higher is better for psnr" in up.sentence()
    assert "the proposed model is better" in up.sentence()
    assert "Lower is better for rmse_hu" in down.sentence()
    assert "the proposed model is better" in down.sentence()

    # a loss must be reported as a loss, on both polarities
    lost_up = Headline("psnr", "pikan", "redcnn", 40.0, 41.0, -1.0, -2.4, (-1.5, -0.5),
                       1.0, False, "max", 10)
    lost_down = Headline("rmse_hu", "pikan", "redcnn", 25.0, 20.0, 5.0, 25.0, (4.0, 6.0),
                         1.0, False, "min", 10)
    for h in (lost_up, lost_down):
        assert "the proposed model is worse" in h.sentence()
        assert "NOT statistically significant" in h.sentence()


# --- calibration ----------------------------------------------------------------------
def test_calibration_detects_and_repairs_overconfidence():
    torch.manual_seed(0)
    sigma = torch.rand(1, 1, 64, 64) * 0.02 + 0.005
    error = 3.0 * torch.randn_like(sigma) * sigma          # 3x under-estimated sigma
    scaler = VarianceScaler().fit(error, sigma)
    report = evaluate_calibration(error, sigma, scaler)
    assert report["coverage"]["picp@0.95"] < 0.7           # badly over-confident
    assert scaler.scale == pytest.approx(3.0, rel=0.1)     # recovers the true factor
    assert report["recalibrated"]["coverage"]["picp@0.95"] == pytest.approx(0.95, abs=0.03)
    assert report["recalibrated"]["ece"] < report["ece"]


def test_calibration_is_clean_on_well_calibrated_data():
    torch.manual_seed(1)
    sigma = torch.rand(1, 1, 64, 64) * 0.02 + 0.005
    error = torch.randn_like(sigma) * sigma
    report = evaluate_calibration(error, sigma)
    assert report["ece"] < 0.02
    assert report["coverage"]["picp@0.95"] == pytest.approx(0.95, abs=0.02)
