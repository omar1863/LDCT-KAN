"""Training and validation engine for a single RTX 5090.

Everything the master protocol asks for is here and nothing that assumes a second GPU
is: AdamW with a warmup + cosine schedule, gradient accumulation, BF16 autocast (FP16 +
GradScaler as the documented fallback), gradient clipping, activation checkpointing,
best/last checkpointing with full optimiser and scheduler state, resume, early stopping,
per-epoch metric logging and a JSON training history.

The adversarial path (used only by the WGAN-VGG baseline) shares the same loop so that
the baseline receives an identical schedule, identical early stopping and an identical
data pipeline -- the fair-comparison requirement.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data.datasets import DoseSimulationBatcher
from .gpu import GPUPlan, peak_memory_gb, release
from .losses import GradientPenalty, ReconstructionLoss, SelfSupervisedPerceptual
from .metrics import circular_fov_mask, full_metric_suite


# --------------------------------------------------------------------------------------
@dataclass
class EpochResult:
    """One row of the training history."""

    epoch: int
    train_loss: float
    val_loss: float
    metrics: Dict[str, float]
    lr: float
    seconds: float
    peak_alloc_gb: float
    peak_reserved_gb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingHistory:
    """Full training record, serialised next to the checkpoints."""

    experiment_id: str
    model: str
    seed: int
    epochs: List[Dict[str, Any]] = field(default_factory=list)
    best_epoch: int = -1
    best_metric: float = float("nan")
    monitor: str = "psnr"
    monitor_mode: str = "max"
    stopped_early: bool = False
    total_seconds: float = 0.0
    config: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)
        return path


# --------------------------------------------------------------------------------------
def build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """AdamW with weight decay disabled on norms, biases and spline coefficients.

    Spline coefficients are excluded from decay deliberately: they parameterise the shape
    of a learned activation, and shrinking them towards zero would bias every KAN edge
    back to its SiLU base branch, quietly undoing the contribution under test.
    """
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or "spline" in name or "step_raw" in name or "gate" in name:
            no_decay.append(param)
        else:
            decay.append(param)

    groups = [
        {"params": decay, "weight_decay": cfg.optim.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    fused = torch.cuda.is_available()
    try:
        return torch.optim.AdamW(
            groups, lr=cfg.optim.lr, betas=tuple(cfg.optim.betas), fused=fused
        )
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(groups, lr=cfg.optim.lr, betas=tuple(cfg.optim.betas))


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: ExperimentConfig, steps_per_epoch: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to ``optim.min_lr``, stepped per update."""
    total = max(1, cfg.optim.epochs * max(1, steps_per_epoch))
    warmup = max(0, cfg.optim.warmup_epochs * max(1, steps_per_epoch))
    floor = cfg.optim.min_lr / max(cfg.optim.lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = (step - warmup) / max(total - warmup, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# --------------------------------------------------------------------------------------
class Trainer:
    """Sequential single-GPU trainer shared by every model in the comparison.

    Parameters
    ----------
    model
        Any model from :func:`ldctkan.models.registry.build_model`.
    cfg
        Experiment configuration.
    plan
        Memory/precision plan from :func:`ldctkan.gpu.configure_single_gpu`.
    train_loader, val_loader
        Loaders over patient-disjoint partitions.
    simulators
        ``{"train": DoseSimulationBatcher, "val": DoseSimulationBatcher}`` -- the training
        one stochastic, the validation one deterministic.
    criterion
        The composite reconstruction objective.
    critic
        Optional critic; when supplied the adversarial path is enabled.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: ExperimentConfig,
        plan: GPUPlan,
        train_loader: DataLoader,
        val_loader: DataLoader,
        simulators: Dict[str, DoseSimulationBatcher],
        criterion: ReconstructionLoss,
        critic: Optional[nn.Module] = None,
        checkpoint_dir: str = "checkpoints/run",
        model_name: str = "model",
        seed: int = 0,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.plan = plan
        self.device = plan.device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.simulators = simulators
        self.criterion = criterion
        self.critic = critic
        self.checkpoint_dir = checkpoint_dir
        self.model_name = model_name
        self.seed = int(seed)
        self.log_fn = log_fn or (lambda msg: print(msg, flush=True))

        os.makedirs(checkpoint_dir, exist_ok=True)
        self.accum = max(1, int(cfg.optim.accum_steps))
        self.steps_per_epoch = max(1, math.ceil(len(train_loader) / self.accum))
        self.optimizer = build_optimizer(model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg, self.steps_per_epoch)

        self.use_fp16 = plan.amp_enabled and plan.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        self.critic_opt: Optional[torch.optim.Optimizer] = None
        self.gp: Optional[GradientPenalty] = None
        self.perceptual: Optional[SelfSupervisedPerceptual] = None
        if critic is not None:
            self.critic_opt = torch.optim.Adam(
                critic.parameters(), lr=cfg.optim.lr, betas=(0.5, 0.9)
            )
            self.gp = GradientPenalty(10.0).to(self.device)
            self.perceptual = SelfSupervisedPerceptual().to(self.device)

        self.fov_mask = circular_fov_mask(
            cfg.geometry.image_size, cfg.geometry.resolved_fov_radius(), self.device
        )
        self.history = TrainingHistory(
            experiment_id=cfg.experiment_id, model=model_name, seed=self.seed,
            monitor=cfg.optim.monitor, monitor_mode=cfg.optim.monitor_mode,
            config=cfg.to_dict(),
        )
        self.best_metric = -float("inf") if cfg.optim.monitor_mode == "max" else float("inf")
        self.best_epoch = -1
        self.start_epoch = 0
        self._bad_epochs = 0

    # ---------------------------------------------------------------------------------
    def _autocast(self):
        if not self.plan.amp_enabled or self.device.type != "cuda":
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.plan.amp_dtype)

    def _is_better(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        return (
            value > self.best_metric if self.cfg.optim.monitor_mode == "max"
            else value < self.best_metric
        )

    # ---------------------------------------------------------------------------------
    def train_one_epoch(self, epoch: int) -> float:
        """One pass over the training loader with gradient accumulation."""
        self.model.train()
        if self.critic is not None:
            self.critic.train()
        total, n_batches = 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(self.train_loader):
            data = self.simulators["train"](batch, self.device)
            target = data["image"]

            if self.critic is not None:
                self._critic_step(data, target)

            with self._autocast():
                outputs = self.model(data["sino_low"], data["counts"])
                parts = self.criterion(outputs, target, data["sino_low"], data["weights"])
                loss = parts["total"]
                if self.critic is not None and self.cfg.optim.adversarial_weight > 0:
                    adv = -self.critic(outputs["output"]).mean()
                    loss = loss + self.cfg.optim.adversarial_weight * adv
                if self.perceptual is not None and self.cfg.optim.perceptual_weight > 0:
                    loss = loss + self.cfg.optim.perceptual_weight * self.perceptual(
                        outputs["output"], target
                    )
                loss = loss / self.accum

            if self.use_fp16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % self.accum == 0 or (step + 1) == len(self.train_loader):
                if self.cfg.optim.grad_clip > 0:
                    if self.use_fp16:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.optim.grad_clip
                    )
                if self.use_fp16:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()

            total += float(loss.detach()) * self.accum
            n_batches += 1

        return total / max(n_batches, 1)

    def _critic_step(self, data: Dict[str, torch.Tensor], target: torch.Tensor) -> None:
        """One WGAN-GP critic update (adversarial baseline only)."""
        assert self.critic is not None and self.critic_opt is not None and self.gp is not None
        with torch.no_grad():
            fake = self.model(data["sino_low"], data["counts"])["output"]
        self.critic_opt.zero_grad(set_to_none=True)
        loss = (
            self.critic(fake.detach()).mean()
            - self.critic(target).mean()
            + self.gp(self.critic, target, fake)
        )
        loss.backward()
        self.critic_opt.step()

    # ---------------------------------------------------------------------------------
    @torch.no_grad()
    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Deterministic validation pass returning ``(loss, metrics)``."""
        self.model.eval()
        losses: List[float] = []
        accum: Dict[str, List[float]] = {}

        for batch in self.val_loader:
            data = self.simulators["val"](batch, self.device)
            target = data["image"]
            with self._autocast():
                outputs = self.model(data["sino_low"], data["counts"])
                parts = self.criterion(outputs, target, data["sino_low"], data["weights"])
            losses.append(float(parts["total"]))
            pred = outputs["output"].float().clamp(0.0, 1.0)
            for key, value in full_metric_suite(pred, target.float(), self.fov_mask).items():
                accum.setdefault(key, []).extend(value.tolist())

        metrics = {k: float(sum(v) / max(len(v), 1)) for k, v in accum.items()}
        return float(sum(losses) / max(len(losses), 1)), metrics

    # ---------------------------------------------------------------------------------
    def fit(self, resume: bool = True) -> TrainingHistory:
        """Run the full schedule with early stopping; returns the training history."""
        if resume:
            self._maybe_resume()

        start = time.time()
        for epoch in range(self.start_epoch, self.cfg.optim.epochs):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            train_loss = self.train_one_epoch(epoch)
            val_loss, metrics = self.validate()
            alloc, reserved = peak_memory_gb()
            lr = self.optimizer.param_groups[0]["lr"]

            row = EpochResult(
                epoch=epoch, train_loss=train_loss, val_loss=val_loss, metrics=metrics,
                lr=lr, seconds=time.time() - t0,
                peak_alloc_gb=alloc, peak_reserved_gb=reserved,
            )
            self.history.epochs.append(row.to_dict())

            monitored = metrics.get(self.cfg.optim.monitor, -val_loss)
            improved = self._is_better(monitored)
            if improved:
                self.best_metric = monitored
                self.best_epoch = epoch
                self.history.best_epoch = epoch
                self.history.best_metric = monitored
                self._bad_epochs = 0
                self.save_checkpoint("best.pt", epoch)
            else:
                self._bad_epochs += 1

            self.save_checkpoint("last.pt", epoch)
            self.log_fn(
                f"[{self.model_name}] epoch {epoch + 1}/{self.cfg.optim.epochs} "
                f"train={train_loss:.5f} val={val_loss:.5f} "
                f"psnr={metrics.get('psnr', float('nan')):.3f} "
                f"ssim={metrics.get('ssim', float('nan')):.4f} "
                f"rmse={metrics.get('rmse_hu', float('nan')):.2f}HU "
                f"lr={lr:.2e} {row.seconds:.1f}s "
                f"peak={reserved:.2f}GB{'  *best*' if improved else ''}"
            )

            if self._bad_epochs >= self.cfg.optim.early_stop_patience:
                self.history.stopped_early = True
                self.log_fn(
                    f"[{self.model_name}] early stop at epoch {epoch + 1} "
                    f"({self._bad_epochs} epochs without improvement)"
                )
                break

        self.history.total_seconds = time.time() - start
        self.history.save(os.path.join(self.checkpoint_dir, "history.json"))
        return self.history

    # ---------------------------------------------------------------------------------
    def save_checkpoint(self, filename: str, epoch: int) -> str:
        """Persist model, optimiser, scheduler, scaler, epoch, metric, config and seed."""
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict() if self.use_fp16 else None,
            "critic": self.critic.state_dict() if self.critic is not None else None,
            "critic_optimizer": (
                self.critic_opt.state_dict() if self.critic_opt is not None else None
            ),
            "epoch": epoch,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "bad_epochs": self._bad_epochs,
            "config": self.cfg.to_dict(),
            "seed": self.seed,
            "model_name": self.model_name,
        }
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(payload, path)
        return path

    def _maybe_resume(self) -> None:
        path = os.path.join(self.checkpoint_dir, "last.pt")
        if not os.path.exists(path):
            return
        self._restore_history()
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        if payload.get("scaler") is not None and self.use_fp16:
            self.scaler.load_state_dict(payload["scaler"])
        if self.critic is not None and payload.get("critic") is not None:
            self.critic.load_state_dict(payload["critic"])
            if self.critic_opt is not None and payload.get("critic_optimizer") is not None:
                self.critic_opt.load_state_dict(payload["critic_optimizer"])
        self.best_metric = payload.get("best_metric", self.best_metric)
        self.best_epoch = payload.get("best_epoch", -1)
        self._bad_epochs = payload.get("bad_epochs", 0)
        self.start_epoch = int(payload["epoch"]) + 1
        self.log_fn(f"[{self.model_name}] resumed from epoch {self.start_epoch}")

    def _restore_history(self) -> None:
        """Reload a previous ``history.json`` so resuming does not erase the record.

        :meth:`fit` writes the history at the end of every call.  Without this, resuming a
        run that had already finished would rewrite its history with an empty one --
        losing every epoch, the best epoch and the best metric, and leaving the learning
        curve blank for exactly the runs that completed successfully.  Observed in a live
        study: the proposed model came back with ``best_epoch=-1`` and ``best_metric=nan``
        after a resume, even though its checkpoints were intact.
        """
        path = os.path.join(self.checkpoint_dir, "history.json")
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return
        epochs = payload.get("epochs") or []
        if not epochs:
            return
        self.history.epochs = list(epochs)
        self.history.best_epoch = int(payload.get("best_epoch", -1))
        best = payload.get("best_metric")
        if best is not None and isinstance(best, (int, float)) and math.isfinite(best):
            self.history.best_metric = float(best)
        self.history.stopped_early = bool(payload.get("stopped_early", False))
        self.history.total_seconds = float(payload.get("total_seconds", 0.0))

    def load_best(self) -> None:
        """Restore the best checkpoint (called before every evaluation)."""
        path = os.path.join(self.checkpoint_dir, "best.pt")
        if os.path.exists(path):
            payload = torch.load(path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(payload["model"])
