"""Physics correctness tests.

These are the tests that matter most: if the projector, its adjoint or the FBP are
wrong, every downstream number is wrong in a way no amount of training will reveal.
"""

from __future__ import annotations

import math

import pytest
import torch

from ldctkan.config import GeometryConfig, NoiseConfig, scaled_geometry
from ldctkan.physics.noise import LowDoseSimulator, hu_to_mu, mu_to_hu
from ldctkan.physics.radon import CTProjector, ramp_filter_kernel


def disk(n: int, r: float, value: float = 1.0) -> torch.Tensor:
    coords = torch.arange(n, dtype=torch.float32) - (n - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return ((xx ** 2 + yy ** 2) <= r * r).float() * value


@pytest.fixture(params=["fan", "parallel"])
def projector(request) -> CTProjector:
    mode = request.param
    cfg = GeometryConfig(
        mode=mode, image_size=128, n_angles=256,
        angle_range=360.0 if mode == "fan" else 180.0,
        n_detectors=224, det_spacing=1.2 if mode == "fan" else 0.65,
        dso=300.0, dsd=550.0, angle_chunk=64, filter_name="ramlak",
    )
    assert cfg.validate() == [], cfg.validate()
    return CTProjector(cfg)


def test_forward_projection_matches_analytic_chord(projector):
    """The central ray through a disc of radius r must integrate to exactly 2r."""
    x = disk(128, 30.0)[None, None]
    sino = projector.project(x)
    centre = projector.n_detectors // 2
    assert float(sino[0, 0, 0, centre]) == pytest.approx(60.0, abs=0.15)


def test_adjoint_is_exact(projector):
    """<Ax, y> == <x, A^T y> to floating-point precision."""
    assert projector.adjoint_error() < 1e-5


def test_autograd_gradient_equals_adjoint(projector):
    """d/dx sum(Ax) must equal A^T 1 exactly -- the hand-written backward is the adjoint."""
    x = torch.rand(1, 1, 128, 128, requires_grad=True)
    projector.project(x).sum().backward()
    ones = torch.ones(1, 1, projector.n_angles, projector.n_detectors)
    analytic = projector.backproject(ones, 128, 128)
    assert torch.allclose(x.grad, analytic, atol=1e-5)


def test_fbp_recovers_attenuation(projector):
    """FBP of a noiseless projection must recover the attenuation value quantitatively."""
    value = 0.019
    x = disk(128, 30.0, value)[None, None]
    recon = projector.fbp(projector.project(x))
    inner = disk(128, 20.0).bool()
    assert float(recon[0, 0][inner].mean()) == pytest.approx(value, rel=0.02)


def test_fbp_background_is_unbiased(projector):
    """No DC offset inside the scan FOV -- the reason the exact Ram-Lak kernel is used."""
    x = disk(128, 30.0, 1.0)[None, None]
    recon = projector.fbp(projector.project(x))
    coords = torch.arange(128, dtype=torch.float32) - 63.5
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    radius = (xx ** 2 + yy ** 2).sqrt()
    annulus = (radius > 40) & (radius < 60)
    assert abs(float(recon[0, 0][annulus].mean())) < 0.01


def test_ramp_filter_response_matches_analytic_ramp():
    """The apodised kernel must track |nu| in cycles per unit length.

    The DC bin is *not* asserted to be exactly zero: the truncated Ram-Lak series leaves
    a residual there (~2e-4 of the Nyquist response) which compensates for the finite
    kernel support. Forcing it to zero shifts reconstructed attenuation by ~1.6 %.
    Unbiasedness is therefore asserted on the reconstruction
    (`test_fbp_background_is_unbiased`), which is what actually matters.
    """
    kernel = ramp_filter_kernel(1024, 1.0, "ramlak", 1.0)
    assert float(kernel[0]) < 1e-3                              # near-zero DC response
    assert float(kernel[-1]) == pytest.approx(0.5, rel=0.05)    # |nu| at Nyquist, du=1
    assert torch.all(kernel[1:] >= kernel[:-1] - 1e-6)          # monotone ramp

    # halving the sample spacing must double the Nyquist response
    fine = ramp_filter_kernel(1024, 0.5, "ramlak", 1.0)
    assert float(fine[-1]) == pytest.approx(2.0 * float(kernel[-1]), rel=0.05)

    # apodisation must attenuate high frequencies without touching the low end
    hann = ramp_filter_kernel(1024, 1.0, "hann", 1.0)
    assert float(hann[-1]) < float(kernel[-1])
    assert float(hann[10]) == pytest.approx(float(kernel[10]), rel=0.05)


def test_lipschitz_bounds_data_consistency_step(projector):
    """The power-method estimate must upper-bound ||A x|| / ||x|| on random probes."""
    sigma = projector.power_method_lipschitz(n_iter=20)
    for seed in range(3):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(1, 1, 128, 128, generator=g)
        ratio = float(projector.project(x).norm() / x.norm())
        assert ratio <= sigma * 1.05


def test_geometry_validation_catches_truncation():
    """A detector too small for the FOV must be reported, not silently accepted."""
    bad = GeometryConfig(image_size=256, n_detectors=64, det_spacing=1.0)
    problems = bad.validate()
    assert any("detector covers only" in p for p in problems)


def test_scaled_geometry_preserves_coverage():
    base = GeometryConfig()
    for size in (64, 128, 256, 384):
        scaled = scaled_geometry(base, size)
        assert scaled.validate() == [], (size, scaled.validate())


def test_hu_conversion_roundtrip():
    mu_water = 0.019
    hu = torch.tensor([-1000.0, -100.0, 0.0, 60.0, 800.0])
    assert torch.allclose(mu_to_hu(hu_to_mu(hu, mu_water), mu_water), hu, atol=1e-3)
    assert float(hu_to_mu(torch.tensor(0.0), mu_water)) == pytest.approx(mu_water)


def test_low_dose_simulation_degrades_with_dose():
    """Lower dose must mean fewer photons, noisier sinograms and worse FBP."""
    cfg = scaled_geometry(GeometryConfig(), 128)
    projector = CTProjector(cfg)
    sim = LowDoseSimulator(projector, NoiseConfig())
    torch.manual_seed(0)
    image = torch.rand(1, 1, 128, 128) * 0.3 + 0.25

    errors = {}
    for dose in (1.0, 0.5, 0.25, 0.10):
        out = sim.simulate(image, dose)
        errors[dose] = float((out["fbp_low"] - out["fbp_full"]).pow(2).mean())
    doses = sorted(errors, reverse=True)
    for a, b in zip(doses, doses[1:]):
        assert errors[a] < errors[b], f"dose {a} should be cleaner than {b}"


def test_pwls_weights_are_normalised():
    counts = torch.rand(2, 1, 16, 16) * 1e4 + 1.0
    w = LowDoseSimulator.pwls_weights(counts)
    assert torch.allclose(w.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-4)


def test_deterministic_simulation_is_reproducible():
    cfg = scaled_geometry(GeometryConfig(), 64)
    sim = LowDoseSimulator(CTProjector(cfg), NoiseConfig())
    image = torch.rand(1, 1, 64, 64) * 0.3 + 0.25
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    a = sim.simulate(image, 0.25, generator=g1)["sino_low"]
    b = sim.simulate(image, 0.25, generator=g2)["sino_low"]
    assert torch.equal(a, b)
