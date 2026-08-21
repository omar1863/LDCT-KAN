r"""Computational complexity: analytic cost model plus measured cost.

Two things are reported for every model, and they answer different questions.

**Analytic complexity** (:func:`analytic_complexity`) gives the asymptotic cost in terms
of the quantities a reader can vary -- grid size :math:`n`, views :math:`A`, detector
bins :math:`S`, samples per ray :math:`N_t`, unrolled stages :math:`T`, prox width
:math:`C`, spline size :math:`M=G+k`.  It is what lets someone predict the cost at a
resolution this study did not run.

**Measured complexity** (:func:`profile_model`) gives parameters, multiply-accumulates,
on-disk size, peak VRAM, latency and throughput on the actual single RTX 5090.  It is
what goes in Table 8.

MAC counting is done with forward hooks and closed-form per-layer formulas rather than a
third-party profiler, for three reasons: the KAN operators are custom and no external
counter knows their cost; the projector is an ``autograd.Function`` that most counters
skip entirely (and it is a large share of an unrolled model's cost); and a hand-written
counter can be checked against arithmetic, which is done in the unit tests.

Cost model
----------

======================  ==========================================================
Component               MACs per forward
======================  ==========================================================
``Conv2d``              :math:`H_{out}W_{out}\,C_{out}C_{in}k_hk_w/g`
``ConvTranspose2d``     :math:`H_{in}W_{in}\,C_{in}C_{out}k_hk_w/g`
``Linear``              :math:`N\,C_{in}C_{out}`
``SplineActivation2d``  :math:`HWC(3M + 1)` (Cox--de Boor recursion + contraction)
``KANConv2d``           two convolutions above + :math:`HWC_{in}\cdot 3M` for the basis
attention (window)      :math:`2\,HW\,d\,w^2` for the QK and AV products
``project``/``adjoint`` :math:`\approx 4\,A S N_t` (bilinear gather/scatter)
``fbp``                 :math:`A S\log_2 S + 4\,A n^2`
======================  ==========================================================

An unrolled model with data consistency pays :math:`2ASN_t` per stage (one projection and
one back-projection), which for the reference geometry is comparable to the prox network
itself -- so the physics is not free, and the tables say so.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import ExperimentConfig, GeometryConfig, ModelConfig
from .gpu import BYTES_PER_GB, peak_memory_gb, release


# --------------------------------------------------------------------------------------
# MAC counting
# --------------------------------------------------------------------------------------
def _conv_macs(module: nn.Conv2d, out_shape: Tuple[int, ...]) -> int:
    _, c_out, h, w = out_shape
    kh, kw = module.kernel_size
    return int(h * w * c_out * (module.in_channels // module.groups) * kh * kw)


def _deconv_macs(module: nn.ConvTranspose2d, in_shape: Tuple[int, ...]) -> int:
    _, c_in, h, w = in_shape
    kh, kw = module.kernel_size
    return int(h * w * c_in * (module.out_channels // module.groups) * kh * kw)


def _linear_macs(module: nn.Linear, in_shape: Tuple[int, ...]) -> int:
    tokens = 1
    for d in in_shape[:-1]:
        tokens *= d
    return int(tokens * module.in_features * module.out_features)


def _spline_activation_macs(module: nn.Module, in_shape: Tuple[int, ...]) -> int:
    """Cox--de Boor recursion (~3 ops per basis per order) plus the linear contraction."""
    b, c, h, w = in_shape
    m = int(getattr(module, "n_basis", 0))
    return int(b * c * h * w * (3 * m + 1))


def _kan_basis_macs(module: nn.Module, in_shape: Tuple[int, ...]) -> int:
    """Basis-expansion cost of a KAN convolution (its two convs are counted separately)."""
    b, c, h, w = in_shape
    m = int(getattr(module, "n_basis", 0))
    return int(b * c * h * w * 3 * m)


@dataclass
class MACReport:
    """MAC breakdown of one forward pass."""

    total: int
    by_type: Dict[str, int] = field(default_factory=dict)
    physics: int = 0

    @property
    def gmacs(self) -> float:
        return self.total / 1e9

    @property
    def gflops(self) -> float:
        """FLOPs counted as 2 per MAC, the convention used in the architecture tables."""
        return 2.0 * self.total / 1e9

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_macs": self.total, "gmacs": self.gmacs, "gflops": self.gflops,
            "physics_macs": self.physics, "by_type": self.by_type,
        }


@torch.no_grad()
def count_macs(
    model: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    geometry: Optional[GeometryConfig] = None,
    n_projector_calls: Optional[int] = None,
) -> MACReport:
    """Count multiply-accumulates of one forward pass.

    ``n_projector_calls`` overrides the automatic estimate of how many
    projection/back-projection pairs the model performs (an unrolled model with ``T``
    stages performs ``T`` of each plus one FBP).
    """
    from .models.kan import KANConv2d, SplineActivation2d

    totals: Dict[str, int] = {}
    handles: List[Any] = []

    def hook(name: str, fn: Callable[[nn.Module, Any, Any], int]):
        def _inner(module: nn.Module, args: Any, output: Any) -> None:
            try:
                value = fn(module, args, output)
            except Exception:  # noqa: BLE001 - never let profiling break a forward pass
                value = 0
            totals[name] = totals.get(name, 0) + int(value)
        return _inner

    for module in model.modules():
        if isinstance(module, nn.ConvTranspose2d):
            handles.append(module.register_forward_hook(
                hook("ConvTranspose2d", lambda m, a, o: _deconv_macs(m, tuple(a[0].shape)))
            ))
        elif isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(
                hook("Conv2d", lambda m, a, o: _conv_macs(m, tuple(o.shape)))
            ))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(
                hook("Linear", lambda m, a, o: _linear_macs(m, tuple(a[0].shape)))
            ))
        elif isinstance(module, SplineActivation2d):
            handles.append(module.register_forward_hook(
                hook("SplineActivation2d",
                     lambda m, a, o: _spline_activation_macs(m, tuple(a[0].shape)))
            ))
        elif isinstance(module, KANConv2d):
            handles.append(module.register_forward_hook(
                hook("KANConv2d_basis",
                     lambda m, a, o: _kan_basis_macs(m, tuple(a[0].shape)))
            ))

    was_training = model.training
    model.eval()
    try:
        model(*inputs)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
        if not was_training:
            model.eval()

    physics = 0
    if geometry is not None:
        calls = n_projector_calls
        if calls is None:
            calls = int(getattr(model, "n_stages", 0)) if getattr(
                getattr(model, "cfg", None), "use_data_consistency", False
            ) else 0
        physics = projector_macs(geometry, n_pairs=calls, n_fbp=1)
        totals["physics(A,A^T,FBP)"] = physics

    return MACReport(total=sum(totals.values()), by_type=dict(totals), physics=physics)


def projector_macs(geom: GeometryConfig, n_pairs: int = 1, n_fbp: int = 1) -> int:
    r"""Analytic MAC cost of ``n_pairs`` projection/back-projection pairs and ``n_fbp`` FBPs.

    Bilinear gather and scatter each touch four neighbours, hence the factor 4; the ramp
    filter contributes :math:`A S\log_2 S` for the FFT pair.
    """
    a, s = int(geom.n_angles), int(geom.n_detectors)
    nt = int(geom.resolved_samples_per_ray())
    n = int(geom.image_size)
    per_pair = 2 * 4 * a * s * nt
    per_fbp = int(a * s * math.log2(max(s, 2))) + 4 * a * n * n
    return int(n_pairs * per_pair + n_fbp * per_fbp)


# --------------------------------------------------------------------------------------
# analytic model
# --------------------------------------------------------------------------------------
def analytic_complexity(cfg: ExperimentConfig, model_name: str = "pikan") -> Dict[str, Any]:
    """Closed-form time and memory complexity for one model in the comparison."""
    g = cfg.geometry
    m = cfg.model
    n = int(g.image_size)
    a, s = int(g.n_angles), int(g.n_detectors)
    nt = int(g.resolved_samples_per_ray())
    t = int(m.n_stages)
    c = int(m.base_channels)
    mm = int(m.kan_grid_size + m.kan_spline_order)
    ac = int(g.angle_chunk)

    unrolled = model_name in ("pikan", "unrolled_cnn", "unrolled_cnn_matched", "unrolled_mlp")
    kan = model_name == "pikan"

    entry: Dict[str, Any] = {
        "model": model_name,
        "symbols": {
            "n": n, "A": a, "S": s, "N_t": nt, "T": t if unrolled else 1,
            "C": c, "M=G+k": mm, "A_c": ac,
        },
    }
    if unrolled:
        entry["time"] = (
            r"O\big(T\,(A S N_t + n^2 C^2)\big)"
            + (r" with an (M{+}1) factor on the coarse KAN levels" if kan else "")
        )
        entry["memory_activations"] = (
            r"O(A_c S N_t + n^2 C)  [activation checkpointing makes it O(1) in T]"
            if m.checkpoint_stages else r"O(T n^2 C + A_c S N_t)"
        )
        entry["physics_share"] = "one A and one A^T per stage, plus one FBP at stage 0"
    else:
        entry["time"] = r"O(n^2 C^2 D)  for a depth-D image-domain network, plus one FBP"
        entry["memory_activations"] = r"O(D n^2 C)"
        entry["physics_share"] = "one FBP only (image-domain method)"

    entry["projector_macs"] = projector_macs(g, n_pairs=t if unrolled else 0, n_fbp=1)
    entry["scaling_notes"] = [
        "Doubling the grid n quadruples both the FBP and the prox cost; "
        "the projection cost grows as ~n^2 too because N_t and S scale with n.",
        "Doubling the views A doubles the projection cost and leaves the prox unchanged.",
        f"Raising the spline grid G multiplies the KAN levels' cost by (G+k+1)/{mm + 1}; "
        "this is the knob measured in the sensitivity analysis.",
        f"The angle chunk A_c={ac} trades peak activation memory against kernel-launch "
        "overhead and does not change the arithmetic cost.",
    ]
    return entry


# --------------------------------------------------------------------------------------
# measured profile
# --------------------------------------------------------------------------------------
@dataclass
class ComplexityProfile:
    """Everything Table 8 (computational analysis) reports for one model."""

    model: str
    parameters: int
    trainable_parameters: int
    disk_size_mb: float
    macs: int
    gflops: float
    macs_by_type: Dict[str, int]
    physics_macs: int
    peak_vram_gb: float
    peak_vram_train_gb: float
    latency_ms_mean: float
    latency_ms_std: float
    throughput_slices_per_s: float
    batch_size: int
    image_size: int
    device: str
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def model_disk_size_mb(model: nn.Module) -> float:
    """Size of the serialised ``state_dict`` in megabytes."""
    total = 0
    for tensor in list(model.state_dict().values()):
        if isinstance(tensor, torch.Tensor):
            total += tensor.numel() * tensor.element_size()
    return total / (1024 ** 2)


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[float, float]:
    """Mean and standard deviation of inference latency in milliseconds.

    CUDA is synchronised around every timed iteration -- without it the measurement times
    kernel *launches*, not kernel execution, and understates cost by an order of
    magnitude on a fast GPU.
    """
    model.eval()
    cuda = inputs[0].is_cuda
    for _ in range(max(0, warmup)):
        model(*inputs)
    if cuda:
        torch.cuda.synchronize()

    samples: List[float] = []
    for _ in range(max(1, iters)):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(*inputs)
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)

    tensor = torch.tensor(samples, dtype=torch.float64)
    return float(tensor.mean()), float(tensor.std(unbiased=len(samples) > 1))


def profile_model(
    model: nn.Module,
    cfg: ExperimentConfig,
    model_name: str,
    device: torch.device | str = "cpu",
    batch_size: int = 1,
    measure_training_memory: bool = True,
    criterion: Optional[nn.Module] = None,
    iters: int = 20,
    warmup: int = 3,
) -> ComplexityProfile:
    """Full computational profile of one model on the current device."""
    device = torch.device(device)
    model = model.to(device)
    g = cfg.geometry
    sino = torch.randn(
        batch_size, 1, g.n_angles, g.n_detectors, device=device
    ).abs() * 0.1
    counts = torch.full_like(sino, 1e4)
    inputs = (sino, counts)

    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    macs = count_macs(model, inputs, geometry=g)

    release()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model.eval()
        model(*inputs)
    infer_peak, _ = peak_memory_gb()

    train_peak = 0.0
    if measure_training_memory and trainable > 0:
        release()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        out = model(*inputs)
        target = torch.rand_like(out["output"])
        loss = (
            criterion(out, target)["total"] if criterion is not None
            else (out["output"] - target).pow(2).mean()
        )
        loss.backward()
        train_peak, _ = peak_memory_gb()
        model.zero_grad(set_to_none=True)
        release(out, loss)

    mean_ms, std_ms = measure_latency(model, inputs, warmup=warmup, iters=iters)
    throughput = batch_size / max(mean_ms / 1000.0, 1e-9)

    return ComplexityProfile(
        model=model_name,
        parameters=params,
        trainable_parameters=trainable,
        disk_size_mb=model_disk_size_mb(model),
        macs=macs.total,
        gflops=macs.gflops,
        macs_by_type=macs.by_type,
        physics_macs=macs.physics,
        peak_vram_gb=infer_peak,
        peak_vram_train_gb=train_peak,
        latency_ms_mean=mean_ms,
        latency_ms_std=std_ms,
        throughput_slices_per_s=throughput,
        batch_size=batch_size,
        image_size=g.image_size,
        device=str(device),
        notes=(
            "MACs include the CT projector; FLOPs = 2 x MACs. "
            "VRAM figures are 0 on CPU."
        ),
    )


def profile_all(
    model_names: Sequence[str],
    cfg: ExperimentConfig,
    device: torch.device | str = "cpu",
    batch_size: int = 1,
    iters: int = 10,
    warmup: int = 3,
    log: Optional[Callable[[str], None]] = None,
) -> List[ComplexityProfile]:
    """Profile every model **sequentially**, releasing each before building the next."""
    from .models.registry import build_model
    from .physics.radon import CTProjector

    projector = CTProjector(cfg.geometry, device)
    profiles: List[ComplexityProfile] = []
    for name in model_names:
        started = time.time()
        model = build_model(name, cfg, projector, device)
        profiles.append(
            profile_model(model, cfg, name, device, batch_size, iters=iters, warmup=warmup)
        )
        release(model)
        if log is not None:
            log(f"  profiled {name} in {time.time() - started:.1f}s")
    return profiles
