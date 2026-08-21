"""Reproducibility: seeding, environment capture and experiment identity.

Every artefact this pipeline writes -- checkpoint, prediction file, result table -- is
accompanied by the record produced here, so any number can be traced to the exact
software stack, hardware, configuration and seed that produced it.
"""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import torch

_PACKAGES = (
    "torch", "torchvision", "numpy", "scipy", "pandas", "matplotlib",
    "scikit-image", "scikit-learn", "pydicom", "nibabel", "optuna", "PyYAML", "tqdm",
)


def seed_everything(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy and torch (CPU + CUDA) and return the seed.

    ``deterministic=True`` additionally forces deterministic cuDNN kernels.  It is off by
    default because it costs roughly 10-25 % throughput on convolutional workloads; the
    seeds alone already make runs reproducible up to kernel-level non-determinism, and
    the multi-seed protocol reports the spread that remains.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker a distinct, reproducible stream."""
    base = torch.initial_seed() % (2 ** 31)
    seed = (base + worker_id) % (2 ** 31)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass


def _package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover
        return versions
    for name in _PACKAGES:
        try:
            versions[name] = version(name)
        except Exception:  # noqa: BLE001 - absent packages are simply not recorded
            continue
    return versions


def git_hash(repo_root: str = ".") -> str:
    """Current commit hash, with a ``-dirty`` suffix when the tree has changes."""
    try:
        head = subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip()
        dirty = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain"],
            stderr=subprocess.DEVNULL, timeout=5,
        ).decode().strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001 - not every deployment is a git checkout
        return "unavailable"


@dataclass
class EnvironmentRecord:
    """Immutable description of the run environment."""

    timestamp_utc: str
    python: str
    platform: str
    processor: str
    torch: str
    cuda_available: bool
    cuda_version: str
    cudnn_version: str
    gpu_name: str
    gpu_total_gb: float
    packages: Dict[str, str]
    git_hash: str
    command: str
    env_flags: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"timestamp (UTC) : {self.timestamp_utc}",
            f"python          : {self.python}",
            f"platform        : {self.platform}",
            f"torch           : {self.torch} (CUDA {self.cuda_version}, cuDNN {self.cudnn_version})",
            f"GPU             : {self.gpu_name} ({self.gpu_total_gb:.1f} GB)",
            f"git             : {self.git_hash}",
        ]
        pkgs = ", ".join(f"{k}=={v}" for k, v in sorted(self.packages.items()))
        lines.append(f"packages        : {pkgs}")
        return "\n".join(lines)


def capture_environment(repo_root: str = ".") -> EnvironmentRecord:
    """Snapshot the full software/hardware environment."""
    gpu_name, gpu_total = "none", 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_total = props.total_memory / (1024 ** 3)

    flags = {
        k: v for k, v in os.environ.items()
        if k.startswith(("CUDA_", "TORCH_", "PYTORCH_", "OMP_", "MKL_", "WORLD_", "NCCL_"))
    }

    return EnvironmentRecord(
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        processor=platform.processor() or platform.machine(),
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_version=str(torch.version.cuda or "none"),
        cudnn_version=str(torch.backends.cudnn.version() or "none"),
        gpu_name=gpu_name,
        gpu_total_gb=gpu_total,
        packages=_package_versions(),
        git_hash=git_hash(repo_root),
        command=" ".join(sys.argv) or "interactive",
        env_flags=flags,
    )


@dataclass
class ExperimentIdentity:
    """The identity stamped on every file an experiment produces."""

    experiment_id: str
    model: str
    seed: int
    split_fingerprint: str
    cohort: str
    config_hash: str
    environment: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def config_hash(payload: Dict[str, Any]) -> str:
    """Stable 16-character hash of a configuration dictionary."""
    import hashlib

    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def save_json(payload: Any, path: str) -> str:
    """Write JSON, creating parent directories as needed."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def load_json(path: str) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
