"""Typed configuration objects for the PIKAN-Net LDCT reconstruction pipeline.

Every experiment in this repository is fully described by a :class:`ExperimentConfig`
instance.  The object is serialised next to every checkpoint and every result file so
that any number reported by the pipeline can be traced back to the exact configuration
that produced it (reproducibility requirement, Sec. 23 of the master prompt).
"""

from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # PyYAML is a hard requirement of requirements.txt but keep the import defensive
    import yaml
except Exception:  # pragma: no cover - only hit when PyYAML is missing
    yaml = None  # type: ignore[assignment]


# --------------------------------------------------------------------------------------
# Geometry / physics
# --------------------------------------------------------------------------------------
@dataclass
class GeometryConfig:
    """CT acquisition geometry used by the differentiable forward model.

    Distances and detector spacing are expressed in *pixel units* of the reconstruction
    grid, which keeps the projector scale-free and numerically well conditioned.
    """

    mode: str = "fan"                      # {"fan", "parallel"}
    image_size: int = 256                  # reconstruction grid is image_size x image_size
    n_angles: int = 512                    # projection views over `angle_range`
    angle_range: float = 360.0             # degrees; 360 for fan beam, 180 for parallel
    n_detectors: int = 448                 # detector bins
    det_spacing: float = 1.2               # detector bin width (pixel units)
    dso: float = 600.0                     # distance source -> iso-center (pixel units)
    dsd: float = 1100.0                    # distance source -> detector (pixel units)
    fov_radius: Optional[float] = None     # default: 0.525 * image_size (circular scan FOV)
    n_samples_per_ray: Optional[int] = None  # default: ceil(2 * fov_radius)
    angle_chunk: int = 64                  # views processed per grid_sample call (VRAM knob)
    filter_name: str = "hann"              # {"ramlak", "shepp", "hann", "cosine"}
    filter_cutoff: float = 1.0             # fraction of Nyquist retained by the apodiser

    def resolved_fov_radius(self) -> float:
        """Radius of the *scan* field of view, in pixels.

        Clinical CT reconstructs a circular FOV; image corners outside it are not
        measured.  The default inscribes the grid with a 5 % margin, which keeps the
        detector small without truncating anatomy.
        """
        if self.fov_radius is not None:
            return float(self.fov_radius)
        return 0.525 * float(self.image_size)

    def resolved_samples_per_ray(self) -> int:
        if self.n_samples_per_ray is not None:
            return int(self.n_samples_per_ray)
        return int(2.0 * self.resolved_fov_radius()) + 1

    def detector_half_width_at_iso(self) -> float:
        """Half-width of the detector projected back to the iso-centre plane."""
        half = 0.5 * (self.n_detectors - 1) * self.det_spacing
        if self.mode == "fan":
            return half * self.dso / self.dsd
        return half

    def validate(self) -> List[str]:
        """Return a list of geometry problems (empty == valid).

        The dominant silent failure mode of a CT pipeline is a detector that does not
        span the scan FOV: projections are truncated, FBP acquires a DC bias, and every
        downstream metric is quietly wrong.  This check runs in the EDA section before
        any training starts.
        """
        problems: List[str] = []
        if self.mode not in ("fan", "parallel"):
            problems.append(f"unsupported geometry mode {self.mode!r}")
        if self.mode == "fan" and self.dsd <= self.dso:
            problems.append("fan-beam geometry requires dsd > dso")
        if self.mode == "parallel" and self.angle_range > 180.0 + 1e-6:
            problems.append("parallel-beam angle_range should be 180 deg (rays repeat above)")
        cover = self.detector_half_width_at_iso()
        need = self.resolved_fov_radius()
        if cover < need:
            iso_spacing = cover / max(0.5 * (self.n_detectors - 1), 1e-6)
            suggested = int(2.0 * need / max(iso_spacing, 1e-6)) + 2
            problems.append(
                f"detector covers only +/-{cover:.1f} px at iso-centre but the scan FOV "
                f"radius is {need:.1f} px -> truncated projections; set n_detectors "
                f">= {suggested} or reduce fov_radius"
            )
        if self.n_angles < self.image_size:
            problems.append(
                f"{self.n_angles} views for a {self.image_size}px grid is below the "
                f"Nyquist view count (~{int(0.5 * 3.14159 * self.image_size)}); expect "
                f"streak artefacts in the FBP reference"
            )
        return problems


def scaled_geometry(base: "GeometryConfig", image_size: int) -> "GeometryConfig":
    """Rescale a geometry to a different reconstruction grid, preserving coverage.

    Every length in :class:`GeometryConfig` is in pixel units, so changing
    ``image_size`` without rescaling the detector and the source distances silently
    truncates the field of view.  This helper scales them together, which is what the
    resolution sensitivity analysis and the fast smoke configuration both need.
    """
    ratio = float(image_size) / float(base.image_size)
    payload = dict(base.__dict__)
    payload.update(
        image_size=int(image_size),
        n_detectors=int(round(base.n_detectors * ratio / 2) * 2),
        dso=base.dso * ratio,
        dsd=base.dsd * ratio,
        n_angles=max(32, int(round(base.n_angles * ratio))),
        fov_radius=None if base.fov_radius is None else base.fov_radius * ratio,
        n_samples_per_ray=None,
    )
    return GeometryConfig(**payload)


@dataclass
class NoiseConfig:
    """Physics-based low-dose simulation (Poisson photon statistics + electronic noise)."""

    blank_photons_full: float = 1.0e5      # I0 at routine (full) dose
    dose_fractions: Tuple[float, ...] = (0.50, 0.25, 0.10)  # levels required by the review
    primary_dose_fraction: float = 0.25    # quarter dose == AAPM Mayo Grand Challenge
    electronic_sigma: float = 10.0         # std of readout noise in photon units
    min_counts: float = 1.0                # clamp before the log transform
    mu_water: float = 0.019               # 1/mm at ~70 keV, used for HU <-> mu conversion
    hu_min: float = -1024.0
    hu_max: float = 3071.0
    hu_window: Tuple[float, float] = (-160.0, 240.0)   # abdomen display/evaluation window


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class DataConfig:
    root: str = "data"
    cohort: str = "synthetic"              # {"synthetic", "mayo_dicom", "npy", "nifti"}
    synthetic_patients: int = 40
    synthetic_slices_per_patient: int = 12
    synthetic_sites: Tuple[str, ...] = ("SITE_A", "SITE_B")
    patch_size: int = 256                  # training crop (== image_size keeps sinogram valid)
    train_frac: float = 0.6
    val_frac: float = 0.15
    test_frac: float = 0.25
    batch_size: int = 2                    # overridden by the VRAM calibrator
    num_workers: int = 4
    prefetch_factor: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    cache_sinograms: bool = True
    augment: bool = True
    max_train_slices: Optional[int] = None
    max_eval_slices: Optional[int] = None


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
@dataclass
class ModelConfig:
    name: str = "pikan"
    base_channels: int = 32
    n_stages: int = 6                      # unrolled iterations T
    prox_type: str = "kan"                 # {"kan", "cnn", "mlp"} -> controlled comparison
    use_data_consistency: bool = True      # physics module on/off (ablation)
    use_sinogram_branch: bool = True       # dual-domain module on/off (ablation)
    use_uncertainty: bool = True           # heteroscedastic aleatoric head (ablation)
    share_stage_weights: bool = False
    kan_grid_size: int = 8                 # G   (sensitivity analysis variable)
    kan_spline_order: int = 3              # k   (sensitivity analysis variable)
    kan_grid_range: Tuple[float, float] = (-2.0, 2.0)
    dropout: float = 0.10                  # enables MC-dropout epistemic uncertainty
    norm: str = "group"                    # {"group", "instance", "none"}
    checkpoint_stages: bool = True         # activation checkpointing per unrolled stage


# --------------------------------------------------------------------------------------
# Loss / optimisation
# --------------------------------------------------------------------------------------
@dataclass
class LossConfig:
    w_charbonnier: float = 1.0
    w_ssim: float = 0.10
    w_gradient: float = 0.05               # anatomical-detail (edge) preservation term
    w_pwls: float = 0.02                   # statistically weighted measurement consistency
    w_nll: float = 0.05                    # heteroscedastic Gaussian NLL
    deep_supervision_gamma: float = 0.7    # weight decay across unrolled stages
    charbonnier_eps: float = 1.0e-3


@dataclass
class OptimConfig:
    epochs: int = 60
    lr: float = 2.0e-4
    min_lr: float = 1.0e-6
    weight_decay: float = 1.0e-5
    betas: Tuple[float, float] = (0.9, 0.99)
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    accum_steps: int = 1                   # overridden by the VRAM calibrator
    effective_batch_size: int = 8          # held FIXED across every model (fairness)
    ema_decay: float = 0.0                 # 0 disables EMA
    early_stop_patience: int = 12
    monitor: str = "psnr"
    monitor_mode: str = "max"
    adversarial_weight: float = 0.0        # >0 only for the GAN baseline
    perceptual_weight: float = 0.0


# --------------------------------------------------------------------------------------
# Hardware / runtime
# --------------------------------------------------------------------------------------
@dataclass
class RuntimeConfig:
    device: str = "cuda"
    seed: int = 1337
    seeds: Tuple[int, ...] = (1337, 2024, 7)   # sequential multi-seed runs
    reserve_fraction: float = 0.30             # 30 % of VRAM stays unallocated
    target_fraction: float = 0.68              # <= 0.70 -> ~21.8 GB on a 32 GB RTX 5090
    enable_bf16: bool = True
    enable_tf32: bool = True
    activation_checkpointing: bool = True
    use_torch_compile: bool = False            # opt-in: compile is validated, not assumed
    deterministic: bool = False                # cuDNN determinism (slower); seeds always set
    benchmark_cudnn: bool = True
    max_batch_size_probe: int = 16
    channels_last: bool = False


@dataclass
class EvalConfig:
    bootstrap_n: int = 2000
    bootstrap_alpha: float = 0.05
    mc_dropout_samples: int = 16
    ensemble_members: int = 3
    tta: bool = True
    lesion_contrasts_hu: Tuple[float, ...] = (30.0, 20.0, 10.0)
    lesion_radii_px: Tuple[int, ...] = (10, 7, 4)
    robustness_noise_sigmas: Tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)
    robustness_blur_sigmas: Tuple[float, ...] = (0.0, 0.5, 1.0)


@dataclass
class PathsConfig:
    project_root: str = "."
    outputs: str = "results"
    checkpoints: str = "checkpoints"
    logs: str = "logs"
    splits: str = "splits"
    figures: str = "figures"
    tables: str = "tables"
    predictions: str = "predictions"
    statistical_tests: str = "statistical_tests"

    _SUBDIRS = (
        "outputs", "checkpoints", "logs", "splits", "figures", "tables",
        "predictions", "statistical_tests",
    )

    def resolve(self) -> "PathsConfig":
        """Make every output directory absolute, relative to ``project_root``.

        Called by :meth:`ensure` and idempotent.  Without it a relative default such as
        ``"results"`` silently resolves against the *current working directory*, so an
        experiment configured to write into a temporary directory would scatter files
        into the repository instead -- which is exactly the kind of quiet
        cross-contamination that makes a result file untraceable.
        """
        root = os.path.abspath(self.project_root)
        for name in self._SUBDIRS:
            value = getattr(self, name)
            if not os.path.isabs(value):
                setattr(self, name, os.path.join(root, value))
        self.project_root = root
        return self

    def all_dirs(self) -> List[str]:
        self.resolve()
        return [getattr(self, name) for name in self._SUBDIRS]

    def ensure(self) -> None:
        for d in self.all_dirs():
            os.makedirs(d, exist_ok=True)


# --------------------------------------------------------------------------------------
# Top-level experiment configuration
# --------------------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    experiment_id: str = "pikan_main"
    tier: int = 1                          # 1 = required for the main claim, 2/3 = supporting
    notes: str = ""
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # -- (de)serialisation -------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        text = self.to_json()
        if path.endswith((".yaml", ".yml")) and yaml is not None:
            text = yaml.safe_dump(json.loads(text), sort_keys=False)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ExperimentConfig":
        """Rebuild a config from a (possibly partial) nested dictionary."""
        kwargs: Dict[str, Any] = {}
        fields = {f.name: f for f in dataclasses.fields(cls)}
        for key, value in payload.items():
            if key not in fields:
                continue
            ftype = fields[key].type
            if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
                kwargs[key] = _build_dataclass(ftype, value)  # type: ignore[arg-type]
            elif isinstance(value, dict) and key in _SUBCONFIGS:
                kwargs[key] = _build_dataclass(_SUBCONFIGS[key], value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        if path.endswith((".yaml", ".yml")):
            if yaml is None:
                raise RuntimeError("PyYAML is required to read YAML configuration files")
            payload = yaml.safe_load(text)
        else:
            payload = json.loads(text)
        return cls.from_dict(payload)

    def clone(self, **overrides: Any) -> "ExperimentConfig":
        """Deep-copy the config and apply ``dotted.key=value`` overrides.

        Example
        -------
        >>> cfg = ExperimentConfig().clone(experiment_id="abl_nokan",
        ...                                **{"model.prox_type": "cnn"})
        """
        payload = json.loads(self.to_json())
        new = ExperimentConfig.from_dict(payload)
        for key, value in overrides.items():
            _set_dotted(new, key, value)
        return new


_SUBCONFIGS: Dict[str, Any] = {
    "geometry": GeometryConfig,
    "noise": NoiseConfig,
    "data": DataConfig,
    "model": ModelConfig,
    "loss": LossConfig,
    "optim": OptimConfig,
    "runtime": RuntimeConfig,
    "evaluation": EvalConfig,
    "paths": PathsConfig,
}


def _build_dataclass(cls: Any, payload: Dict[str, Any]) -> Any:
    valid = {f.name for f in dataclasses.fields(cls)}
    clean = {}
    for k, v in payload.items():
        if k not in valid:
            continue
        if isinstance(v, list):
            v = tuple(v)
        clean[k] = v
    return cls(**clean)


def _set_dotted(obj: Any, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    target = obj
    for part in parts[:-1]:
        target = getattr(target, part)
    if not hasattr(target, parts[-1]):
        raise KeyError(f"unknown configuration key: {dotted}")
    setattr(target, parts[-1], value)


def default_config() -> ExperimentConfig:
    """Return the reference configuration used for the main scientific claim."""
    return ExperimentConfig()
