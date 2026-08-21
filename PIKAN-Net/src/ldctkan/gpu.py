"""Single-GPU resource management for one NVIDIA RTX 5090 (32 GB).

Hard constraint of this project: **one GPU, no exceptions.**  Nothing in this codebase
imports ``DistributedDataParallel``, ``DataParallel``, ``torchrun``, DeepSpeed, FSDP or
Horovod, and no experiment is ever sharded across devices.  Cross-validation folds,
ablation variants, seeds and ensemble members all run *sequentially*, with the GPU
released between runs (:func:`release`).

Memory policy: 30 % of VRAM is reserved and never allocated, so the working budget on a
32 GB card is

.. math:: 32\\,\\text{GB} \\times 0.68 \\approx 21.8\\,\\text{GB},

with a hard design ceiling of 22.4 GB.  :func:`calibrate_batch_size` measures the real
peak allocation of a forward+backward step and picks the largest batch that stays inside
that budget, then derives the gradient-accumulation factor needed to reach the target
effective batch size.
"""

from __future__ import annotations

import gc
import math
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, asdict, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

BYTES_PER_GB = 1024 ** 3


# --------------------------------------------------------------------------------------
# hardware inspection
# --------------------------------------------------------------------------------------
@dataclass
class GPUInfo:
    """Everything the reproducibility section needs to record about the device."""

    available: bool
    name: str = "cpu"
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    compute_capability: str = ""
    cuda_runtime: str = ""
    torch_cuda: str = ""
    cudnn_version: str = ""
    bf16_supported: bool = False
    tf32_supported: bool = False
    driver: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        if not self.available:
            return (
                "No CUDA device visible -- running on CPU. The pipeline is functionally "
                "identical but the VRAM budget and timing numbers do not apply."
            )
        return (
            f"{self.name} | {self.total_vram_gb:.1f} GB total, {self.free_vram_gb:.1f} GB free | "
            f"sm_{self.compute_capability} | CUDA {self.torch_cuda} | cuDNN {self.cudnn_version} | "
            f"BF16 {'yes' if self.bf16_supported else 'no'} | TF32 "
            f"{'yes' if self.tf32_supported else 'no'}"
        )


def inspect_gpu(device_index: int = 0) -> GPUInfo:
    """Query the CUDA device without assuming one exists."""
    if not torch.cuda.is_available():
        return GPUInfo(available=False, torch_cuda=str(torch.version.cuda or ""))

    props = torch.cuda.get_device_properties(device_index)
    free_b, total_b = torch.cuda.mem_get_info(device_index)
    cc = f"{props.major}{props.minor}"
    bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: props.major >= 8)())
    driver = ""
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip().splitlines()[0]
    except Exception:  # noqa: BLE001 - nvidia-smi is optional
        driver = "unknown"

    return GPUInfo(
        available=True,
        name=props.name,
        total_vram_gb=total_b / BYTES_PER_GB,
        free_vram_gb=free_b / BYTES_PER_GB,
        compute_capability=cc,
        cuda_runtime=str(torch.version.cuda or ""),
        torch_cuda=str(torch.version.cuda or ""),
        cudnn_version=str(torch.backends.cudnn.version() or ""),
        bf16_supported=bf16,
        tf32_supported=props.major >= 8,
        driver=driver,
    )


# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------
@dataclass
class GPUPlan:
    """The memory budget and precision policy chosen for this run."""

    device: torch.device
    info: GPUInfo
    reserve_fraction: float
    target_fraction: float
    budget_gb: float
    ceiling_gb: float
    amp_dtype: Optional[torch.dtype]
    amp_enabled: bool
    activation_checkpointing: bool
    tf32: bool
    torch_compile: bool

    def summary(self) -> str:
        dtype = "off" if not self.amp_enabled else str(self.amp_dtype).replace("torch.", "")
        return (
            f"device={self.device} | budget={self.budget_gb:.2f} GB "
            f"(ceiling {self.ceiling_gb:.2f} GB, {self.reserve_fraction:.0%} reserved) | "
            f"autocast={dtype} | checkpointing={self.activation_checkpointing} | "
            f"tf32={self.tf32} | compile={self.torch_compile}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "gpu": self.info.to_dict(),
            "reserve_fraction": self.reserve_fraction,
            "target_fraction": self.target_fraction,
            "budget_gb": self.budget_gb,
            "ceiling_gb": self.ceiling_gb,
            "amp_dtype": str(self.amp_dtype),
            "amp_enabled": self.amp_enabled,
            "activation_checkpointing": self.activation_checkpointing,
            "tf32": self.tf32,
            "torch_compile": self.torch_compile,
        }


def configure_single_gpu(
    reserve_fraction: float = 0.30,
    target_fraction: float = 0.68,
    enable_bf16: bool = True,
    enable_tf32: bool = True,
    activation_checkpointing: bool = True,
    use_torch_compile: bool = False,
    device_index: int = 0,
    benchmark_cudnn: bool = True,
    deterministic: bool = False,
) -> GPUPlan:
    """Set up the process for single-GPU execution and return the memory plan.

    ``target_fraction`` must not exceed ``1 - reserve_fraction``; it is clamped if it
    does, because the reserve is the binding constraint, not a suggestion.

    BF16 is preferred over FP16: it has the same exponent range as FP32, so the physics
    residuals ``A x - y`` (which span several orders of magnitude across a sinogram)
    cannot overflow, and no gradient scaler is required.  FP16 with a
    :class:`torch.amp.GradScaler` is the automatic fallback on pre-Ampere hardware.
    """
    info = inspect_gpu(device_index)
    reserve = min(max(float(reserve_fraction), 0.0), 0.9)
    target = min(float(target_fraction), 1.0 - reserve)

    if not info.available:
        return GPUPlan(
            device=torch.device("cpu"), info=info, reserve_fraction=reserve,
            target_fraction=target, budget_gb=0.0, ceiling_gb=0.0,
            amp_dtype=None, amp_enabled=False,
            activation_checkpointing=activation_checkpointing, tf32=False,
            torch_compile=False,
        )

    device = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(device)

    if enable_tf32 and info.tf32_supported:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    torch.backends.cudnn.benchmark = bool(benchmark_cudnn) and not deterministic
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    amp_dtype: Optional[torch.dtype] = None
    if enable_bf16 and info.bf16_supported:
        amp_dtype = torch.bfloat16
    elif enable_bf16:
        amp_dtype = torch.float16       # documented fallback on pre-Ampere devices

    budget = info.total_vram_gb * target
    ceiling = info.total_vram_gb * (1.0 - reserve)

    # Cap the caching allocator so a runaway experiment fails fast instead of
    # crowding out the reserved fraction.
    try:
        torch.cuda.set_per_process_memory_fraction(min(1.0 - reserve, 0.999), device_index)
    except Exception:  # noqa: BLE001 - not fatal, the budget is still enforced by probing
        pass

    return GPUPlan(
        device=device, info=info, reserve_fraction=reserve, target_fraction=target,
        budget_gb=budget, ceiling_gb=ceiling, amp_dtype=amp_dtype,
        amp_enabled=amp_dtype is not None,
        activation_checkpointing=activation_checkpointing,
        tf32=bool(enable_tf32 and info.tf32_supported),
        torch_compile=bool(use_torch_compile),
    )


# --------------------------------------------------------------------------------------
# memory hygiene
# --------------------------------------------------------------------------------------
def release(*objects: Any) -> None:
    """Delete objects, collect garbage and empty the CUDA cache.

    Called between every sequential experiment so that a baseline, an ablation variant
    and an ensemble member never occupy the GPU at the same time.
    """
    for obj in objects:
        try:
            del obj
        except Exception:  # noqa: BLE001
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> Tuple[float, float]:
    """``(peak_allocated, peak_reserved)`` in GB since the last reset."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    return (
        torch.cuda.max_memory_allocated() / BYTES_PER_GB,
        torch.cuda.max_memory_reserved() / BYTES_PER_GB,
    )


# --------------------------------------------------------------------------------------
# batch-size calibration
# --------------------------------------------------------------------------------------
@dataclass
class BatchPlan:
    """Result of the calibration probe."""

    physical_batch_size: int
    accumulation_steps: int
    effective_batch_size: int
    peak_allocated_gb: float
    peak_reserved_gb: float
    budget_gb: float
    safety_margin_gb: float
    trials: List[Dict[str, Any]] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"physical batch {self.physical_batch_size} x {self.accumulation_steps} accum "
            f"= effective {self.effective_batch_size} | peak {self.peak_allocated_gb:.2f} GB "
            f"allocated / {self.peak_reserved_gb:.2f} GB reserved | budget "
            f"{self.budget_gb:.2f} GB | margin {self.safety_margin_gb:.2f} GB"
        )


def calibrate_batch_size(
    step_fn: Callable[[int], None],
    plan: GPUPlan,
    target_effective_batch: int = 8,
    max_batch: int = 16,
    min_batch: int = 1,
) -> BatchPlan:
    """Find the largest batch whose forward+backward peak stays inside the budget.

    ``step_fn(batch_size)`` must run one complete training step (forward, loss, backward)
    on synthetic data of that batch size.  The probe doubles the batch while it fits,
    stops before the budget is exceeded, and handles ``torch.cuda.OutOfMemoryError`` by
    treating that size as a failure and keeping the last success.

    Gradient accumulation then makes up the difference to ``target_effective_batch``, so
    the optimisation trajectory is independent of how much VRAM happened to be free.
    """
    trials: List[Dict[str, Any]] = []
    best = min_batch
    best_alloc = 0.0
    best_reserved = 0.0

    if not torch.cuda.is_available():
        return BatchPlan(
            physical_batch_size=min_batch,
            accumulation_steps=max(1, math.ceil(target_effective_batch / max(min_batch, 1))),
            effective_batch_size=target_effective_batch,
            peak_allocated_gb=0.0, peak_reserved_gb=0.0, budget_gb=0.0,
            safety_margin_gb=0.0, trials=trials,
            note="CPU run: calibration skipped, batch size taken from the configuration.",
        )

    size = max(1, int(min_batch))
    while size <= max_batch:
        release()
        torch.cuda.reset_peak_memory_stats()
        status = "ok"
        try:
            step_fn(size)
            torch.cuda.synchronize()
            alloc, reserved = peak_memory_gb()
        except torch.cuda.OutOfMemoryError:
            status, alloc, reserved = "oom", float("inf"), float("inf")
        except RuntimeError as exc:  # some drivers raise a plain RuntimeError
            if "out of memory" not in str(exc).lower():
                raise
            status, alloc, reserved = "oom", float("inf"), float("inf")

        trials.append(
            {"batch": size, "status": status,
             "peak_allocated_gb": alloc, "peak_reserved_gb": reserved}
        )
        if status == "oom" or reserved > plan.budget_gb:
            release()
            break
        best, best_alloc, best_reserved = size, alloc, reserved
        size *= 2

    release()
    accum = max(1, math.ceil(target_effective_batch / max(best, 1)))
    return BatchPlan(
        physical_batch_size=best,
        accumulation_steps=accum,
        effective_batch_size=best * accum,
        peak_allocated_gb=best_alloc,
        peak_reserved_gb=best_reserved,
        budget_gb=plan.budget_gb,
        safety_margin_gb=max(plan.budget_gb - best_reserved, 0.0),
        trials=trials,
        note=(
            f"largest batch inside the {plan.budget_gb:.2f} GB budget; accumulation makes "
            f"the effective batch {best * accum}"
        ),
    )


# --------------------------------------------------------------------------------------
# guard against accidental multi-GPU code
# --------------------------------------------------------------------------------------
FORBIDDEN_PARALLEL = (
    "torch.nn.DataParallel",
    "torch.nn.parallel.DistributedDataParallel",
    "torch.distributed",
    "deepspeed",
    "fairscale",
    "horovod",
)


def assert_single_gpu() -> None:
    """Fail loudly if a distributed process group was initialised anywhere.

    A guard, not a formality: an inherited ``WORLD_SIZE`` from a scheduler is the usual
    way a "single GPU" experiment quietly becomes a multi-GPU one and stops being
    reproducible on the stated hardware.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "a torch.distributed process group is initialised; this project is "
            "single-GPU only and must not be launched with torchrun/DDP"
        )
    world = os.environ.get("WORLD_SIZE")
    if world is not None and int(world) > 1:
        raise RuntimeError(
            f"WORLD_SIZE={world} indicates a multi-process launch; run this pipeline "
            "as a single process on one GPU"
        )
