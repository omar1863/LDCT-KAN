"""Model, KAN-primitive and complexity tests."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from ldctkan.config import ExperimentConfig, scaled_geometry
from ldctkan.complexity import count_macs, projector_macs
from ldctkan.models.kan import (
    KANConv2d, KANLinear, SplineActivation2d, bspline_basis, bspline_basis_dense,
    bspline_compact, make_knots,
)
from ldctkan.models.registry import (
    DISPLAY_NAMES, build_model, count_parameters, matched_base_channels,
)
from ldctkan.physics.radon import CTProjector


@pytest.fixture(scope="module")
def small_cfg() -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.geometry = scaled_geometry(cfg.geometry, 64)
    return cfg.clone(**{
        "model.base_channels": 8, "model.n_stages": 2, "model.kan_grid_size": 5,
    })


@pytest.fixture(scope="module")
def projector(small_cfg) -> CTProjector:
    return CTProjector(small_cfg.geometry)


# --- KAN primitives -------------------------------------------------------------------
def test_bspline_partition_of_unity():
    """Inside the grid range the bases must sum to exactly 1 and stay non-negative."""
    knots = make_knots(8, 3, (-2.0, 2.0))
    x = torch.linspace(-1.99, 1.99, 97)
    basis = bspline_basis(x, knots, 3)
    assert basis.shape == (97, 11)                # G + k
    assert torch.allclose(basis.sum(-1), torch.ones(97), atol=1e-5)
    assert bool((basis >= -1e-6).all())


def test_bspline_is_exactly_zero_outside_grid():
    """Outside the range the spline branch vanishes and the SiLU branch takes over."""
    knots = make_knots(8, 3, (-2.0, 2.0))
    outside = bspline_basis(torch.tensor([-10.0, -2.5, 2.5, 10.0]), knots, 3)
    assert float(outside.abs().max()) == 0.0


@pytest.mark.parametrize("grid_size,order", [(4, 1), (5, 3), (8, 3), (12, 2), (6, 4)])
def test_compact_support_path_equals_the_reference(grid_size, order):
    """The fast compact-support evaluation must be numerically identical to the dense one.

    This is the test that lets the network use the fast path: the reference recursion is
    obviously correct and slow, the compact one is subtle and 17-34x faster, and they
    must agree everywhere -- inside the grid, outside it, and at the boundaries.
    """
    grid_range = (-2.0, 2.0)
    knots = make_knots(grid_size, order, grid_range)
    torch.manual_seed(0)
    x = torch.cat([
        torch.randn(4, 9, 13).flatten() * 2.5,                       # random, mostly inside
        torch.tensor([-2.0, 2.0, -1e-7, 0.0, 1.999999, -100.0, 100.0]),   # boundaries
    ])
    reference = bspline_basis(x, knots, order)
    fast = bspline_basis_dense(x, grid_size, order, grid_range)
    assert torch.allclose(reference, fast, atol=1e-5)

    start, values, in_range = bspline_compact(x, grid_size, order, grid_range)
    assert values.shape == (x.numel(), order + 1)
    assert bool((values[in_range].sum(-1) - 1.0).abs().max() < 1e-5)   # partition of unity
    assert float(values[~in_range].abs().max()) == 0.0
    assert bool(((start >= 0) & (start <= grid_size - 1)).all())


def test_spline_activation_matches_a_dense_reference_evaluation():
    """The gather-based activation must equal the explicit basis contraction."""
    torch.manual_seed(0)
    act = SplineActivation2d(5, grid_size=6, spline_order=3, grid_range=(-2.0, 2.0))
    with torch.no_grad():
        act.spline_weight.normal_(0.0, 0.5)
        act.base_weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 5, 9, 7) * 2.0

    fast = act(x)
    basis = bspline_basis(x, act.knots, act.spline_order)
    dense = torch.einsum("bchwm,cm->bchw", basis, act.spline_weight)
    dense = dense + act.base_weight.view(1, -1, 1, 1) * torch.nn.functional.silu(x)
    assert torch.allclose(fast, dense, atol=1e-5)


def test_spline_activation_gradients_flow_to_coefficients():
    act = SplineActivation2d(4, grid_size=5, spline_order=3)
    x = (torch.randn(2, 4, 8, 8) * 1.5).requires_grad_(True)
    act(x).pow(2).mean().backward()
    assert act.spline_weight.grad is not None
    assert float(act.spline_weight.grad.abs().sum()) > 0
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())


def test_kan_conv_parameter_count_is_analytic():
    """C_out*C_in*k^2*M spline weights + C_out*C_in*k^2 base weights + C_out biases."""
    conv = KANConv2d(4, 6, 3, grid_size=8, spline_order=3)
    expected = 6 * 4 * 9 * 11 + 6 * 4 * 9 + 6
    assert count_parameters(conv) == expected


def test_kan_conv_shapes_and_gradients():
    conv = KANConv2d(4, 6, 3, grid_size=5, spline_order=3)
    x = torch.randn(2, 4, 16, 16, requires_grad=True)
    y = conv(x)
    assert y.shape == (2, 6, 16, 16)
    y.pow(2).mean().backward()
    assert x.grad is not None and bool(torch.isfinite(x.grad).all())
    for name, p in conv.named_parameters():
        assert p.grad is not None, name


def test_spline_activation_is_learnable_and_plottable():
    act = SplineActivation2d(8, 6, 3, (-2.0, 2.0))
    x = torch.randn(2, 8, 12, 12)
    assert act(x).shape == x.shape
    xs, ys = act.curve(0, 64)
    assert xs.shape == ys.shape == (64,)
    with torch.no_grad():
        act.spline_weight.normal_(0.0, 1.0)
    _, ys2 = act.curve(0, 64)
    assert not torch.allclose(ys, ys2)            # the curve really is parameterised


def test_kan_linear_shapes():
    layer = KANLinear(5, 3, grid_size=5)
    assert layer(torch.randn(7, 5)).shape == (7, 3)


# --- models ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(DISPLAY_NAMES))
def test_every_model_runs_and_matches_the_interface(name, small_cfg, projector):
    """Every model must accept the same inputs and return the same dict contract."""
    torch.manual_seed(0)
    model = build_model(name, small_cfg, projector)
    n = small_cfg.geometry
    sino = torch.rand(1, 1, n.n_angles, n.n_detectors) * 0.5
    counts = torch.full_like(sino, 1e4)

    out = model(sino, counts)
    assert set(out) >= {"output", "stages", "log_var"}
    assert out["output"].shape == (1, 1, n.image_size, n.image_size)
    assert bool(torch.isfinite(out["output"]).all()), f"{name} produced non-finite output"
    assert len(out["stages"]) >= 1


def test_unrolled_stage_count_matches_config(small_cfg, projector):
    model = build_model("pikan", small_cfg, projector)
    n = small_cfg.geometry
    out = model(torch.rand(1, 1, n.n_angles, n.n_detectors) * 0.5,
                torch.full((1, 1, n.n_angles, n.n_detectors), 1e4))
    assert len(out["stages"]) == small_cfg.model.n_stages


def test_proposed_model_is_trainable(small_cfg, projector):
    """Gradients must reach the spline coefficients, the step sizes and the gates."""
    model = build_model("pikan", small_cfg, projector)
    n = small_cfg.geometry
    sino = torch.rand(1, 1, n.n_angles, n.n_detectors) * 0.5
    counts = torch.full_like(sino, 1e4)
    target = torch.rand(1, 1, n.image_size, n.image_size)

    model.train()
    out = model(sino, counts)
    loss = (out["output"] - target).pow(2).mean()
    if isinstance(out["log_var"], torch.Tensor):
        loss = loss + out["log_var"].mean() * 0.0
    loss.backward()

    named = dict(model.named_parameters())
    assert named["step_raw"].grad is not None
    assert named["stage_gate"].grad is not None
    spline = [n_ for n_ in named if "spline" in n_]
    assert spline, "no spline parameters found in the KAN variant"
    assert any(named[n_].grad is not None and float(named[n_].grad.abs().sum()) > 0
               for n_ in spline), "no gradient reached any spline coefficient"


def test_ablation_overrides_reach_the_built_model(small_cfg, projector):
    """`build_model("pikan", cfg)` must honour `model.prox_type` from the config.

    The ablation grid switches the proximal operator through the configuration, so a
    registry that derived the operator from the model *name* would rebuild the proposed
    model for A1_prox_cnn and A2_prox_mlp and report its own numbers as the control.
    That failure is invisible in the logs except as suspiciously identical metrics, which
    is exactly how it was found.
    """
    for prox in ("kan", "cnn", "mlp"):
        cfg = small_cfg.clone(**{"model.prox_type": prox})
        model = build_model("pikan", cfg, projector)
        assert model.cfg.prox_type == prox, f"override to {prox} was discarded"

    counts = {
        prox: count_parameters(
            build_model("pikan", small_cfg.clone(**{"model.prox_type": prox}), projector)
        )
        for prox in ("kan", "cnn", "mlp")
    }
    assert counts["kan"] > counts["cnn"] > counts["mlp"], counts

    # the explicit unrolled_* names pin their operator regardless of the config
    for name, expected in (("unrolled_cnn", "cnn"), ("unrolled_mlp", "mlp")):
        pinned = build_model(name, small_cfg.clone(**{"model.prox_type": "kan"}), projector)
        assert pinned.cfg.prox_type == expected


def test_ablation_switches_change_the_model(small_cfg, projector):
    base = count_parameters(build_model("pikan", small_cfg, projector))
    no_sino = count_parameters(
        build_model("pikan", small_cfg.clone(**{"model.use_sinogram_branch": False}),
                    projector)
    )
    no_unc = count_parameters(
        build_model("pikan", small_cfg.clone(**{"model.use_uncertainty": False}), projector)
    )
    shared = count_parameters(
        build_model("pikan", small_cfg.clone(**{"model.share_stage_weights": True}),
                    projector)
    )
    assert no_sino < base and no_unc < base and shared < base


def test_data_consistency_reduces_measurement_residual(small_cfg, projector):
    """One physics step must move the iterate towards the measurement."""
    model = build_model("pikan", small_cfg, projector)
    n = small_cfg.geometry
    torch.manual_seed(0)
    truth = torch.rand(1, 1, n.image_size, n.image_size) * 0.4 + 0.3
    mu = model.hu_a * truth + model.hu_b
    sino = projector.project(mu)
    weights = torch.ones_like(sino)

    x = truth + 0.05 * torch.randn_like(truth)
    before = float((projector.project(model.hu_a * x + model.hu_b) - sino).pow(2).mean())
    step = torch.tensor([0.9])
    x1 = model.data_consistency(x, sino, weights, step)
    after = float((projector.project(model.hu_a * x1 + model.hu_b) - sino).pow(2).mean())
    assert after < before, "the data-consistency step increased the measurement residual"


def test_parameter_matched_control_is_actually_matched(small_cfg, projector):
    width = matched_base_channels(small_cfg, "cnn")
    kan = count_parameters(build_model("pikan", small_cfg, projector))
    cnn = count_parameters(build_model("unrolled_cnn_matched", small_cfg, projector))
    assert abs(cnn - kan) / kan < 0.15, (kan, cnn, width)


# --- complexity -----------------------------------------------------------------------
def test_mac_counter_matches_hand_arithmetic():
    conv = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    report = count_macs(conv, (torch.randn(1, 3, 16, 16),))
    assert report.total == 16 * 16 * 8 * 3 * 9


def test_mac_counter_handles_kan_operators():
    kan = KANConv2d(4, 6, 3, grid_size=8, spline_order=3)
    report = count_macs(kan, (torch.randn(1, 4, 16, 16),))
    spline_conv = 16 * 16 * 6 * (4 * 11) * 9
    base_conv = 16 * 16 * 6 * 4 * 9
    basis = 16 * 16 * 4 * 3 * 11
    assert report.total == spline_conv + base_conv + basis
    assert report.by_type["KANConv2d_basis"] == basis


def test_projector_macs_scale_with_views():
    cfg = scaled_geometry(ExperimentConfig().geometry, 64)
    one = projector_macs(cfg, n_pairs=1, n_fbp=0)
    two = projector_macs(cfg, n_pairs=2, n_fbp=0)
    assert two == 2 * one


def test_unrolled_model_reports_physics_cost(small_cfg, projector):
    model = build_model("pikan", small_cfg, projector)
    n = small_cfg.geometry
    report = count_macs(
        model,
        (torch.rand(1, 1, n.n_angles, n.n_detectors) * 0.5,
         torch.full((1, 1, n.n_angles, n.n_detectors), 1e4)),
        geometry=n,
    )
    assert report.physics > 0, "the projector cost must appear in the MAC breakdown"
    assert report.gflops == pytest.approx(2.0 * report.total / 1e9)
