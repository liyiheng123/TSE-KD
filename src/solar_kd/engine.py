"""Training, checkpointing and evaluation without import-time side effects."""

from __future__ import annotations

import csv
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .data import (
    IrradianceDensityRatio,
    LoaderBundle,
    build_loader,
    build_loaders,
    build_validation_density_ratio,
)
from .losses import (
    HomoscedasticUncertaintyWeighting,
    MultimodalRegressionKDLoss,
)
from .metrics import compute_forecast_metrics, write_evaluation_artifacts
from .models import MobileNetV3GatedStudent, MultiExpertTeacher, TenMinuteTeacher
from .outputs import RunLayout


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(config: dict[str, Any]) -> torch.device:
    requested = str(config["training"].get("device", "auto"))
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def build_model(
    config: dict[str, Any],
    role: str,
    *,
    model_config: dict[str, Any] | None = None,
) -> nn.Module:
    if role == "teacher":
        settings = dict(model_config or config["models"]["teacher"])
        model_type = settings.pop("model_type", "multi_expert")
        if model_type == "ten_minute":
            return TenMinuteTeacher(**settings)
        if model_type == "multi_expert":
            return MultiExpertTeacher(**settings)
        raise ValueError(f"unsupported teacher model_type: {model_type}")
    if role in ("student-supervised", "student-kd", "student"):
        return MobileNetV3GatedStudent(**(model_config or config["models"]["student"]))
    raise ValueError(f"unsupported model role: {role}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _prepare_model(model: nn.Module, device: torch.device, gpus: int) -> nn.Module:
    model = model.to(device)
    if device.type == "cuda" and gpus > 1:
        available = torch.cuda.device_count()
        if available < gpus:
            raise RuntimeError(
                f"training.gpus={gpus}, but only {available} CUDA devices found"
            )
        model = nn.DataParallel(model, device_ids=list(range(gpus)))
    return model


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


class ExponentialMovingAverage:
    """Track a weight-averaged student without changing its training graph."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be between zero and one")
        self.decay = float(decay)
        self.shadow = {
            name: value.detach().clone()
            for name, value in _unwrap(model).state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        current = _unwrap(model).state_dict()
        if current.keys() != self.shadow.keys():
            raise ValueError("EMA model structure changed during training")
        for name, value in current.items():
            shadow = self.shadow[name]
            if torch.is_floating_point(shadow):
                shadow.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(value.detach())

    @contextmanager
    def average_parameters(self, model: nn.Module):
        """Temporarily apply averaged parameters for validation/checkpointing."""

        unwrapped = _unwrap(model)
        current = {
            name: value.detach().clone()
            for name, value in unwrapped.state_dict().items()
        }
        unwrapped.load_state_dict(self.shadow, strict=True)
        try:
            yield
        finally:
            unwrapped.load_state_dict(current, strict=True)


def _move_batch(
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images, irradiance, target = batch
    images = images.to(device, non_blocking=True)
    if images.dtype == torch.uint8:
        images = images.to(dtype=torch.float32).mul_(1.0 / 255.0)
    else:
        images = images.to(dtype=torch.float32)
    return (
        images,
        irradiance.to(device, dtype=torch.float32, non_blocking=True),
        target.to(device, dtype=torch.float32, non_blocking=True),
    )


def _autocast(config: dict[str, Any], device: torch.device):
    enabled = bool(config["training"].get("use_bf16", False)) and device.type == "cuda"
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _optimizer(
    model: nn.Module,
    config: dict[str, Any],
    extra_parameters: list[nn.Parameter] | None = None,
    *,
    role: str | None = None,
    learning_rate: float | None = None,
) -> Optimizer:
    settings = config["training"]["optimizer"]
    effective_learning_rate = float(
        settings["learning_rate"] if learning_rate is None else learning_rate
    )
    kwargs = {
        "lr": effective_learning_rate,
        "weight_decay": float(settings.get("weight_decay", 0.0)),
    }
    optimizer_name = settings.get("name", "Adam")
    parameters: list[Any]
    backbone_learning_rate = (
        settings.get("backbone_learning_rate")
        if role == "teacher"
        else settings.get("student_backbone_learning_rate")
    )
    if (
        role in ("teacher", "student-supervised", "student-kd")
        and backbone_learning_rate is not None
    ):
        backbone_parameters = []
        head_parameters = []
        for parameter_name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter_name.removeprefix("module.").startswith("image_encoder."):
                backbone_parameters.append(parameter)
            else:
                head_parameters.append(parameter)
        parameters = []
        if backbone_parameters:
            parameters.append(
                {
                    "params": backbone_parameters,
                    "lr": float(backbone_learning_rate),
                    "name": "backbone",
                }
            )
        if head_parameters:
            parameters.append(
                {
                    "params": head_parameters,
                    "lr": effective_learning_rate,
                    "name": "heads",
                }
            )
    else:
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
    if extra_parameters:
        trainable_extra = [
            parameter for parameter in extra_parameters if parameter.requires_grad
        ]
        if parameters and isinstance(parameters[0], dict):
            parameters.append(
                {
                    "params": trainable_extra,
                    "lr": effective_learning_rate,
                    "name": "auxiliary",
                }
            )
        else:
            parameters.extend(trainable_extra)
    if optimizer_name in ("Adam", "AdamW"):
        kwargs["betas"] = tuple(settings.get("betas", (0.9, 0.999)))
        kwargs["eps"] = float(settings.get("eps", 1e-8))
    if optimizer_name == "Adam":
        return torch.optim.Adam(parameters, **kwargs)
    if optimizer_name == "AdamW":
        return torch.optim.AdamW(parameters, **kwargs)
    if optimizer_name == "SGD":
        kwargs["momentum"] = float(settings.get("momentum", 0.9))
        return torch.optim.SGD(parameters, **kwargs)
    raise ValueError(f"unsupported optimizer: {optimizer_name}")


def _scheduler(
    optimizer: Optimizer, config: dict[str, Any], *, total_epochs: int | None = None
):
    settings = config["training"]["scheduler"]
    name = settings.get("name", "ReduceLROnPlateau")
    if name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=settings.get("mode", "min"),
            factor=float(settings.get("factor", 0.5)),
            patience=int(settings.get("patience", 4)),
        )
    if name == "StepLR":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(settings.get("step_size", 10)),
            gamma=float(settings.get("gamma", 0.1)),
        )
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(settings.get("t_max", 30))
        )
    if name == "WarmupCosineAnnealingLR":
        if total_epochs is None:
            raise ValueError("total_epochs is required for WarmupCosineAnnealingLR")
        warmup_epochs = int(settings.get("warmup_epochs", 3))
        if warmup_epochs <= 0 or warmup_epochs >= total_epochs:
            raise ValueError(
                "scheduler warmup_epochs must be between 1 and total_epochs - 1"
            )
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=float(settings.get("warmup_start_factor", 0.1)),
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=float(settings.get("eta_min", 0.0)),
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, cosine], milestones=[warmup_epochs]
        )
    raise ValueError(f"unsupported scheduler: {name}")


def _step_scheduler(scheduler: Any, validation_loss: float) -> None:
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(validation_loss)
    else:
        scheduler.step()


def _supervised_criterion(config: dict[str, Any]) -> nn.Module:
    settings = config["training"]["supervised_loss"]
    name = settings.get("name", "HuberLoss")
    if name == "HuberLoss":
        return nn.HuberLoss(delta=float(settings.get("delta", 1.0)), reduction="none")
    if name == "MSELoss":
        return nn.MSELoss(reduction="none")
    if name in ("L1Loss", "MAELoss"):
        return nn.L1Loss(reduction="none")
    raise ValueError(f"unsupported supervised loss: {name}")


def _prediction_and_features(
    output: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(output, tuple):
        return output[0], output[1]
    return output, {}


def _horizon_weighter(
    config: dict[str, Any], device: torch.device
) -> HomoscedasticUncertaintyWeighting:
    settings = config["training"]["horizon_weighting"]
    return HomoscedasticUncertaintyWeighting(
        num_horizons=int(config["models"]["teacher"]["num_outputs"]),
        initial_log_variance=settings["initial_log_variance"],
        min_log_variance=float(settings.get("min_log_variance", -5.0)),
        max_log_variance=float(settings.get("max_log_variance", 5.0)),
    ).to(device)


def _targets(target: torch.Tensor, config: dict[str, Any]) -> torch.Tensor:
    indices = config["data"]["target_indices"]
    if target.ndim != 2 or max(indices) >= target.size(1):
        raise ValueError(
            f"target shape {tuple(target.shape)} cannot provide configured indices {indices}"
        )
    index_tensor = torch.tensor(indices, dtype=torch.long, device=target.device)
    return target.index_select(1, index_tensor)


def _supervised_loss(
    output: Any,
    target: torch.Tensor,
    criterion: nn.Module,
    auxiliary_weight: float,
    horizon_weighter: HomoscedasticUncertaintyWeighting | None,
    config: dict[str, Any],
    *,
    ramp_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    prediction, features = _prediction_and_features(output)
    target = _targets(target, config)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and selected target shapes differ: "
            f"{tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    per_horizon_loss = criterion(prediction, target).mean(dim=0)
    experts = features.get("expert_predictions")
    if auxiliary_weight > 0.0 and experts is not None:
        expert_loss = criterion(experts, target.unsqueeze(-1).expand_as(experts)).mean(
            dim=(0, 2)
        )
        per_horizon_loss = per_horizon_loss + auxiliary_weight * expert_loss
    loss = (
        horizon_weighter.reduce(per_horizon_loss, regularize=True)
        if horizon_weighter is not None
        else per_horizon_loss.mean()
    )
    if ramp_weight > 0.0 and prediction.size(1) > 1:
        horizon_minutes = prediction.new_tensor(config["evaluation"]["horizon_minutes"])
        intervals = (horizon_minutes[1:] - horizon_minutes[:-1]).clamp_min(1.0)
        prediction_ramp = (prediction[:, 1:] - prediction[:, :-1]) / intervals
        target_ramp = (target[:, 1:] - target[:, :-1]) / intervals
        loss = loss + ramp_weight * criterion(prediction_ramp, target_ramp).mean()
    return prediction, loss


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    role: str,
    epoch: int,
    validation_loss: float,
    best_validation_loss: float,
    epochs_without_improvement: int,
    config: dict[str, Any],
    horizon_weighter: HomoscedasticUncertaintyWeighting | None = None,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
    model_variant: str = "raw",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "artifact_version": "SOLAR_KD_CLEAN_V3_TEACHER",
        "role": role,
        "epoch": epoch,
        "validation_loss": validation_loss,
        "best_validation_loss": best_validation_loss,
        "epochs_without_improvement": epochs_without_improvement,
        "model_variant": model_variant,
        "model_state_dict": _unwrap(model).state_dict(),
        "model_config": config["models"]["teacher" if role == "teacher" else "student"],
        "data_history_order": config.get("data", {}).get("history_order", "oldest_first"),
        "target_indices": config.get("data", {}).get("target_indices"),
    }
    if horizon_weighter is not None:
        payload["horizon_weighting_state_dict"] = horizon_weighter.state_dict()
        payload["horizon_weights"] = (
            horizon_weighter.normalized_weights().detach().cpu().tolist()
        )
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, temporary)
    temporary.replace(path)


def _optimizer_parameters(optimizer: Optimizer) -> list[nn.Parameter]:
    """Return each trainable optimizer parameter once, preserving group order."""

    parameters = []
    seen = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.requires_grad and id(parameter) not in seen:
                parameters.append(parameter)
                seen.add(id(parameter))
    return parameters


def _backward_primary_preserving_pcgrad(
    primary_loss: torch.Tensor,
    auxiliary_loss: torch.Tensor,
    parameters: list[nn.Parameter],
) -> tuple[float, bool]:
    """Project a conflicting auxiliary gradient away from the primary one.

    This is a deterministic, primary-task-preserving specialization of PCGrad:
    the primary gradient is never altered, while a negatively aligned
    auxiliary gradient is projected onto its normal plane.
    """

    primary_gradients = torch.autograd.grad(
        primary_loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    auxiliary_gradients = torch.autograd.grad(
        auxiliary_loss,
        parameters,
        allow_unused=True,
    )
    reference = primary_loss.detach().float()
    dot_product = reference.new_zeros(())
    primary_norm_squared = reference.new_zeros(())
    auxiliary_norm_squared = reference.new_zeros(())
    for primary_gradient, auxiliary_gradient in zip(
        primary_gradients, auxiliary_gradients
    ):
        if primary_gradient is not None:
            primary_norm_squared += primary_gradient.detach().float().square().sum()
        if auxiliary_gradient is not None:
            auxiliary_norm_squared += auxiliary_gradient.detach().float().square().sum()
        if primary_gradient is not None and auxiliary_gradient is not None:
            dot_product += (
                primary_gradient.detach().float() * auxiliary_gradient.detach().float()
            ).sum()

    denominator = (primary_norm_squared * auxiliary_norm_squared).sqrt()
    cosine = (
        float((dot_product / denominator).item())
        if float(denominator.item()) > 0.0
        else 0.0
    )
    projected = bool(
        float(dot_product.item()) < 0.0 and float(primary_norm_squared.item()) > 0.0
    )
    coefficient = (
        dot_product / primary_norm_squared.clamp_min(torch.finfo(torch.float32).eps)
        if projected
        else dot_product.new_zeros(())
    )
    for parameter, primary_gradient, auxiliary_gradient in zip(
        parameters, primary_gradients, auxiliary_gradients
    ):
        if primary_gradient is None and auxiliary_gradient is None:
            parameter.grad = None
            continue
        combined = (
            torch.zeros_like(parameter)
            if primary_gradient is None
            else primary_gradient.detach().clone()
        )
        if auxiliary_gradient is not None:
            combined.add_(auxiliary_gradient.detach())
        if projected and primary_gradient is not None:
            combined.add_(primary_gradient.detach(), alpha=-float(coefficient.item()))
        parameter.grad = combined
    return cosine, projected


def _interpolate_model_states(
    primary: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
    primary_weight: float,
) -> dict[str, torch.Tensor]:
    """Interpolate compatible checkpoints for validation-selected model soup."""

    if not 0.0 <= primary_weight <= 1.0:
        raise ValueError("model interpolation weight must be between zero and one")
    if primary.keys() != reference.keys():
        raise ValueError("model interpolation checkpoints have different state keys")
    result = {}
    for name, primary_value in primary.items():
        reference_value = reference[name]
        if primary_value.shape != reference_value.shape:
            raise ValueError(f"model interpolation shape mismatch for {name}")
        if torch.is_floating_point(primary_value):
            result[name] = primary_value.lerp(reference_value, 1.0 - primary_weight)
        else:
            result[name] = primary_value.clone()
    return result


def _load_checkpoint_payload(
    path: str | Path, map_location: torch.device | str
) -> tuple[Path, Any]:
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"model checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    except TypeError:
        payload = torch.load(checkpoint_path, map_location=map_location)
    return checkpoint_path, payload


def checkpoint_model_config(path: str | Path) -> dict[str, Any] | None:
    """Read model construction settings without instantiating the model."""
    _, payload = _load_checkpoint_payload(path, "cpu")
    if not isinstance(payload, dict):
        return None
    model_config = payload.get("model_config")
    if model_config is None:
        return None
    if not isinstance(model_config, dict):
        raise ValueError("checkpoint model_config must be a mapping")
    return model_config


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    device: torch.device,
    horizon_weighter: HomoscedasticUncertaintyWeighting | None = None,
    optimizer: Optimizer | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    checkpoint_path, payload = _load_checkpoint_payload(path, device)
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
        metadata = {
            key: value
            for key, value in payload.items()
            if not key.endswith("state_dict")
        }
        if horizon_weighter is not None and "horizon_weighting_state_dict" in payload:
            horizon_weighter.load_state_dict(payload["horizon_weighting_state_dict"])
        if optimizer is not None:
            if "optimizer_state_dict" not in payload:
                raise ValueError(
                    f"checkpoint has no optimizer state for resume: {checkpoint_path}"
                )
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            if "scheduler_state_dict" not in payload:
                raise ValueError(
                    f"checkpoint has no scheduler state for resume: {checkpoint_path}"
                )
            scheduler.load_state_dict(payload["scheduler_state_dict"])
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
        metadata = {key: value for key, value in payload.items() if key != "state_dict"}
    elif isinstance(payload, dict):
        state = payload
    else:
        raise ValueError(f"unsupported checkpoint format: {checkpoint_path}")
    state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    try:
        _unwrap(model).load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "checkpoint is incompatible with the configured model: "
            f"{checkpoint_path}\n{error}"
        ) from error
    return metadata


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_history(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _set_image_backbone_trainable(model: nn.Module, trainable: bool) -> bool:
    unwrapped = _unwrap(model)
    image_encoder = getattr(unwrapped, "image_encoder", None)
    if image_encoder is None:
        return False
    # DINOv2 is a fixed teacher feature extractor. Temporary epoch-based
    # unfreezing must never override its permanent freeze policy.
    trainable = trainable and not bool(getattr(unwrapped, "freeze_backbone", False))
    for parameter in image_encoder.parameters():
        parameter.requires_grad_(trainable)
    if not trainable:
        image_encoder.eval()
    return trainable


def _optimizer_group_learning_rate(
    optimizer: Optimizer, name: str, default: float = 0.0
) -> float:
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return float(group["lr"])
    return default


def _ensure_nonempty(loader: DataLoader, name: str) -> None:
    if len(loader) == 0:
        raise ValueError(
            f"{name} loader has zero batches; reduce data.batch_size or disable train_drop_last"
        )


def _run_supervised_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    config: dict[str, Any],
    device: torch.device,
    *,
    optimizer: Optimizer | None,
    auxiliary_weight: float,
    ramp_weight: float,
    horizon_weighter: HomoscedasticUncertaintyWeighting,
    freeze_image_backbone: bool = False,
    metrics: dict[str, float] | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    if training and freeze_image_backbone:
        _unwrap(model).image_encoder.eval()
    total = 0.0
    samples = 0
    squared_error = absolute_error = 0.0
    elements = 0
    grad_context = nullcontext() if training else torch.no_grad()
    with grad_context:
        for batch in loader:
            images, irradiance, target = _move_batch(batch, device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with _autocast(config, device):
                output = model(images, irradiance)
                prediction, loss = _supervised_loss(
                    output,
                    target,
                    criterion,
                    auxiliary_weight,
                    horizon_weighter,
                    config,
                    ramp_weight=ramp_weight,
                )
            if optimizer is not None:
                loss.backward()
                clip = config["training"].get("gradient_clip_norm")
                if clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), float(clip))
                optimizer.step()
            batch_size = images.size(0)
            total += float(loss.detach()) * batch_size
            samples += batch_size
            if metrics is not None:
                error = prediction.detach().float() - _targets(target, config)
                squared_error += float(error.square().sum())
                absolute_error += float(error.abs().sum())
                elements += error.numel()
    if samples == 0:
        raise ValueError("loader produced no samples")
    if metrics is not None:
        metrics.update(ground_truth_rmse=(squared_error / elements) ** 0.5,
                       ground_truth_mae=absolute_error / elements)
    return total / samples


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    stage_dir: Path,
) -> dict[str, Any]:
    model.eval()
    predictions = []
    targets = []
    persistence_values = []
    horizons = int(config["models"]["teacher"]["num_outputs"])
    with torch.no_grad():
        for batch in loader:
            images, irradiance, target = _move_batch(batch, device)
            with _autocast(config, device):
                prediction, _ = _prediction_and_features(model(images, irradiance))
            target = _targets(target, config)
            history = irradiance.squeeze(-1) if irradiance.ndim == 3 else irradiance
            persistence = history[:, -1:].expand(-1, horizons)
            predictions.append(prediction.detach().float().cpu().numpy())
            targets.append(target.detach().float().cpu().numpy())
            persistence_values.append(persistence.detach().float().cpu().numpy())
    if not predictions:
        raise ValueError("test loader produced no samples")
    prediction_array = np.concatenate(predictions)
    target_array = np.concatenate(targets)
    persistence_array = np.concatenate(persistence_values)
    metrics = compute_forecast_metrics(
        prediction_array,
        target_array,
        persistence_array,
        horizon_minutes=config["evaluation"]["horizon_minutes"],
    )
    write_evaluation_artifacts(
        stage_dir, prediction_array, target_array, persistence_array, metrics,
        target_indices=config["data"]["target_indices"],
    )
    return metrics


def train_supervised(
    config: dict[str, Any],
    layout: RunLayout,
    stage: str,
    resume_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    if stage not in ("teacher", "student-supervised"):
        raise ValueError(f"unsupported supervised stage: {stage}")
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(config)
    role = "teacher" if stage == "teacher" else "student-supervised"
    model = _prepare_model(
        build_model(config, role), device, int(config["training"].get("gpus", 1))
    )
    stage_key = "teacher" if stage == "teacher" else "student_supervised"
    stage_config = config["training"][stage_key]
    selection_metric = stage_config.get("selection_metric", "loss")
    if selection_metric not in ("loss", "ground_truth_rmse"):
        raise ValueError(f"unsupported supervised selection metric: {selection_metric}")
    total_epochs = int(stage_config["epochs"])
    criterion = _supervised_criterion(config)
    horizon_weighter = _horizon_weighter(config, device)
    optimizer = _optimizer(
        model,
        config,
        list(horizon_weighter.parameters()),
        role=role,
    )
    scheduler = _scheduler(optimizer, config, total_epochs=total_epochs)
    auxiliary_weight = (
        float(stage_config.get("auxiliary_expert_weight", 0.0))
        if stage == "teacher"
        else 0.0
    )
    ramp_weight = (
        float(stage_config.get("ramp_weight", 0.0)) if stage == "teacher" else 0.0
    )
    freeze_backbone_epochs = (
        int(stage_config.get("freeze_backbone_epochs", 0)) if stage == "teacher" else 0
    )
    early_stopping_patience = int(stage_config.get("early_stopping_patience", 0))
    minimum_improvement = float(stage_config.get("minimum_improvement", 0.0))
    loaders: LoaderBundle | None = None
    history_path = layout.stage_dir(stage) / "history.csv"
    history: list[dict[str, Any]] = _read_history(history_path)
    best = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1
    checkpoint = layout.checkpoint_path(stage)
    last_checkpoint = layout.last_checkpoint_path(stage)
    if resume_checkpoint is not None:
        saved_model_config = checkpoint_model_config(resume_checkpoint)
        configured_model = config["models"][
            "teacher" if role == "teacher" else "student"
        ]
        if saved_model_config is not None and saved_model_config != configured_model:
            raise ValueError(
                "resume checkpoint model_config differs from the current configuration"
            )
        metadata = load_checkpoint(
            model,
            resume_checkpoint,
            device,
            horizon_weighter,
            optimizer,
            scheduler,
        )
        start_epoch = int(metadata.get("epoch", 0)) + 1
        best = float(
            metadata.get(
                "best_validation_loss", metadata.get("validation_loss", float("inf"))
            )
        )
        epochs_without_improvement = int(metadata.get("epochs_without_improvement", 0))
        if start_epoch > total_epochs:
            raise ValueError(
                f"resume checkpoint is already at epoch {start_epoch - 1}, "
                f"but configured epochs={total_epochs}"
            )
        print(
            f"Resuming {stage} from epoch {start_epoch} using {resume_checkpoint}",
            flush=True,
        )
    try:
        loaders = build_loaders(config)
        _ensure_nonempty(loaders.train, "train")
        _ensure_nonempty(loaders.val, "validation")
        for epoch in range(start_epoch, total_epochs + 1):
            temporary_freeze = stage == "teacher" and epoch <= freeze_backbone_epochs
            backbone_trainable = _set_image_backbone_trainable(
                model, not temporary_freeze
            )
            freeze_image_backbone = stage == "teacher" and not backbone_trainable
            train_loss = _run_supervised_epoch(
                model,
                loaders.train,
                criterion,
                config,
                device,
                optimizer=optimizer,
                auxiliary_weight=auxiliary_weight,
                ramp_weight=ramp_weight,
                horizon_weighter=horizon_weighter,
                freeze_image_backbone=freeze_image_backbone,
            )
            validation_metrics: dict[str, float] = {}
            val_loss = _run_supervised_epoch(
                model,
                loaders.val,
                criterion,
                config,
                device,
                optimizer=None,
                auxiliary_weight=auxiliary_weight,
                ramp_weight=ramp_weight,
                horizon_weighter=horizon_weighter,
                metrics=validation_metrics if selection_metric != "loss" else None,
            )
            selection_value = val_loss if selection_metric == "loss" else validation_metrics[selection_metric]
            _step_scheduler(scheduler, selection_value)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": _optimizer_group_learning_rate(
                    optimizer, "heads", float(optimizer.param_groups[-1]["lr"])
                ),
                "backbone_learning_rate": _optimizer_group_learning_rate(
                    optimizer, "backbone"
                ),
                "backbone_frozen": freeze_image_backbone,
            }
            if validation_metrics:
                row.update({f"val_{key}": value for key, value in validation_metrics.items()})
                row["selection_value"] = selection_value
            for minute, weight in zip(
                config["evaluation"]["horizon_minutes"],
                horizon_weighter.normalized_weights().detach().cpu().tolist(),
            ):
                row[f"horizon_weight_{minute}min"] = weight
            history.append(row)
            _write_history(history_path, history)
            print(
                f"[{stage}] epoch {epoch}/{total_epochs} "
                f"train={train_loss:.6f} val={val_loss:.6f} "
                f"{selection_metric}={selection_value:.6f}",
                flush=True,
            )
            improved = selection_value < best - minimum_improvement
            if improved:
                best = selection_value
                epochs_without_improvement = 0
                _save_checkpoint(
                    checkpoint,
                    model,
                    role=role,
                    epoch=epoch,
                    validation_loss=selection_value,
                    best_validation_loss=best,
                    epochs_without_improvement=epochs_without_improvement,
                    config=config,
                    horizon_weighter=horizon_weighter,
                    optimizer=optimizer,
                    scheduler=scheduler,
                )
            else:
                epochs_without_improvement += 1
            _save_checkpoint(
                last_checkpoint,
                model,
                role=role,
                epoch=epoch,
                validation_loss=selection_value,
                best_validation_loss=best,
                epochs_without_improvement=epochs_without_improvement,
                config=config,
                horizon_weighter=horizon_weighter,
                optimizer=optimizer,
                scheduler=scheduler,
            )
            if (
                early_stopping_patience > 0
                and epochs_without_improvement >= early_stopping_patience
            ):
                print(
                    f"[{stage}] early stopping after {epoch} epochs; "
                    f"best validation loss={best:.6f}",
                    flush=True,
                )
                break
        load_checkpoint(model, checkpoint, device, horizon_weighter)
        deferred_test = not config["evaluation"].get("evaluate_test_after_training", True)
        metrics = {} if deferred_test else evaluate_model(
            model, loaders.test, config, device, layout.stage_dir(stage)
        )
    finally:
        if loaders is not None:
            loaders.close()
    return {
        "checkpoint": str(checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "best_validation_loss": best,
        "metrics": metrics,
        "selection_metric": selection_metric,
        "test_evaluation_deferred": deferred_test,
        "horizon_weights": {
            f"{minute}min": weight
            for minute, weight in zip(
                config["evaluation"]["horizon_minutes"],
                horizon_weighter.normalized_weights().detach().cpu().tolist(),
            )
        },
        "parameters": count_parameters(_unwrap(model)),
        "device": str(device),
    }


def _kd_criterion(
    config: dict[str, Any],
    horizon_weighter: HomoscedasticUncertaintyWeighting,
) -> MultimodalRegressionKDLoss:
    settings = config["training"]["distill"]
    return MultimodalRegressionKDLoss(
        ground_truth_weight=float(settings.get("ground_truth_weight", 1.0)),
        prediction_weight=float(settings.get("prediction_weight", 0.5)),
        ramp_weight=float(settings.get("ramp_weight", 0.2)),
        image_feature_weight=float(settings.get("image_feature_weight", 0.1)),
        temporal_feature_weight=float(settings.get("temporal_feature_weight", 0.1)),
        fusion_feature_weight=float(settings.get("fusion_feature_weight", 0.2)),
        relation_weight=float(settings.get("relation_weight", 0.1)),
        forecast_loss_scale=float(settings.get("forecast_loss_scale", 1.0)),
        ramp_loss_scale=float(settings.get("ramp_loss_scale", 1.0)),
        huber_delta=float(config["training"]["supervised_loss"].get("delta", 1.0)),
        horizon_weighter=horizon_weighter,
        horizon_minutes=config["evaluation"]["horizon_minutes"],
    )


def _run_ground_truth_metrics(
    model: nn.Module,
    loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    selection_weighter: IrradianceDensityRatio | None = None,
) -> dict[str, float]:
    """Evaluate label metrics without the expensive teacher forward pass."""

    model.eval()
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    prediction_elements = 0
    weighted_absolute_error_sum = 0.0
    weighted_squared_error_sum = 0.0
    weighted_prediction_elements = 0.0
    with torch.no_grad():
        for batch in loader:
            images, irradiance, target = _move_batch(batch, device)
            with _autocast(config, device):
                prediction, _ = _prediction_and_features(model(images, irradiance))
            error = (
                prediction.detach().float() - _targets(target, config).detach().float()
            )
            absolute_error_sum += float(error.abs().sum())
            squared_error_sum += float(error.square().sum())
            prediction_elements += error.numel()
            if selection_weighter is not None:
                weights = selection_weighter.batch_weights(irradiance).unsqueeze(1)
                weighted_absolute_error_sum += float((error.abs() * weights).sum())
                weighted_squared_error_sum += float((error.square() * weights).sum())
                weighted_prediction_elements += float(weights.sum()) * error.size(1)
    if prediction_elements == 0:
        raise ValueError("loader produced no prediction elements")
    result = {
        "ground_truth_mae": absolute_error_sum / prediction_elements,
        "ground_truth_rmse": (squared_error_sum / prediction_elements) ** 0.5,
    }
    if selection_weighter is not None:
        result["importance_weighted_ground_truth_mae"] = (
            weighted_absolute_error_sum / weighted_prediction_elements
        )
        result["importance_weighted_ground_truth_rmse"] = (
            weighted_squared_error_sum / weighted_prediction_elements
        ) ** 0.5
    return result


def _run_distill_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    criterion: MultimodalRegressionKDLoss,
    config: dict[str, Any],
    device: torch.device,
    *,
    student_optimizer: Optimizer | None,
    teacher_optimizer: Optimizer | None,
    teacher_criterion: nn.Module,
    student_ema: ExponentialMovingAverage | None = None,
    selection_weighter: IrradianceDensityRatio | None = None,
) -> dict[str, float]:
    training = student_optimizer is not None
    student.train(training)
    co_evolution = training and teacher_optimizer is not None
    teacher.train(bool(co_evolution))
    totals: dict[str, float] = {}
    samples = 0
    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    teacher_squared_error_sum = 0.0
    prediction_elements = 0
    weighted_absolute_error_sum = 0.0
    weighted_squared_error_sum = 0.0
    weighted_prediction_elements = 0.0

    for batch in loader:
        images, irradiance, target = _move_batch(batch, device)
        if co_evolution:
            assert teacher_optimizer is not None
            teacher_optimizer.zero_grad(set_to_none=True)
            with _autocast(config, device):
                teacher_training_output = teacher(images, irradiance)
                _, teacher_loss = _supervised_loss(
                    teacher_training_output,
                    target,
                    teacher_criterion,
                    float(
                        config["training"]["teacher"].get(
                            "auxiliary_expert_weight", 0.0
                        )
                    ),
                    None,
                    config,
                )
            teacher_loss.backward()
            teacher_optimizer.step()

        with torch.no_grad():
            with _autocast(config, device):
                teacher_prediction, teacher_features = _prediction_and_features(
                    teacher(images, irradiance)
                )
        grad_context = nullcontext() if training else torch.no_grad()
        with grad_context:
            if student_optimizer is not None:
                student_optimizer.zero_grad(set_to_none=True)
            with _autocast(config, device):
                student_prediction, student_features = _prediction_and_features(
                    student(images, irradiance)
                )
                selected_target = _targets(target, config)
                components = criterion(
                    student_prediction,
                    teacher_prediction,
                    selected_target,
                    student_features,
                    teacher_features,
                )
            if student_optimizer is not None:
                gradient_surgery = str(
                    config["training"]["distill"].get("gradient_surgery", "none")
                )
                if gradient_surgery == "pcgrad_ramp":
                    ramp_objective = (
                        float(config["training"]["distill"].get("ramp_weight", 0.2))
                        * components["normalized_ramp_loss"]
                    )
                    primary_objective = components["total_loss"] - ramp_objective
                    gradient_cosine, projected = _backward_primary_preserving_pcgrad(
                        primary_objective,
                        ramp_objective,
                        _optimizer_parameters(student_optimizer),
                    )
                    components["gradient_cosine"] = components["total_loss"].new_tensor(
                        gradient_cosine
                    )
                    components["gradient_projection_rate"] = components[
                        "total_loss"
                    ].new_tensor(float(projected))
                else:
                    components["total_loss"].backward()
                clip = config["training"].get("gradient_clip_norm")
                if clip is not None:
                    nn.utils.clip_grad_norm_(student.parameters(), float(clip))
                student_optimizer.step()
                if student_ema is not None:
                    student_ema.update(student)
        ground_truth_error = (
            student_prediction.detach().float() - selected_target.detach().float()
        )
        teacher_error = (
            student_prediction.detach().float() - teacher_prediction.detach().float()
        )
        absolute_error_sum += float(ground_truth_error.abs().sum())
        squared_error_sum += float(ground_truth_error.square().sum())
        teacher_squared_error_sum += float(teacher_error.square().sum())
        prediction_elements += ground_truth_error.numel()
        if selection_weighter is not None:
            weights = selection_weighter.batch_weights(irradiance).unsqueeze(1)
            weighted_absolute_error_sum += float(
                (ground_truth_error.abs() * weights).sum()
            )
            weighted_squared_error_sum += float(
                (ground_truth_error.square() * weights).sum()
            )
            weighted_prediction_elements += (
                float(weights.sum()) * ground_truth_error.size(1)
            )
        batch_size = images.size(0)
        samples += batch_size
        for name, value in components.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
    if samples == 0:
        raise ValueError("loader produced no samples")
    result = {name: value / samples for name, value in totals.items()}
    result["ground_truth_mae"] = absolute_error_sum / prediction_elements
    result["ground_truth_rmse"] = (squared_error_sum / prediction_elements) ** 0.5
    result["teacher_alignment_rmse"] = (
        teacher_squared_error_sum / prediction_elements
    ) ** 0.5
    if selection_weighter is not None:
        result["importance_weighted_ground_truth_mae"] = (
            weighted_absolute_error_sum / weighted_prediction_elements
        )
        result["importance_weighted_ground_truth_rmse"] = (
            weighted_squared_error_sum / weighted_prediction_elements
        ) ** 0.5
    return result


def train_distill(
    config: dict[str, Any],
    layout: RunLayout,
    teacher_checkpoint: str | Path,
    student_checkpoint: str | Path,
) -> dict[str, Any]:
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(config)
    gpus = int(config["training"].get("gpus", 1))
    saved_teacher_config = checkpoint_model_config(teacher_checkpoint)
    saved_student_config = checkpoint_model_config(student_checkpoint)
    configured_student = config["models"]["student"]
    if saved_student_config is not None and saved_student_config != configured_student:
        raise ValueError(
            "student initialization checkpoint model_config differs from the "
            "current student configuration"
        )
    teacher = _prepare_model(
        build_model(config, "teacher", model_config=saved_teacher_config),
        device,
        gpus,
    )
    student = _prepare_model(build_model(config, "student-kd"), device, gpus)
    horizon_weighter = _horizon_weighter(config, device)
    load_checkpoint(teacher, teacher_checkpoint, device)
    student_metadata = load_checkpoint(
        student, student_checkpoint, device, horizon_weighter
    )
    student_role = student_metadata.get("role")
    if student_role not in (None, "student-supervised", "student-kd"):
        raise ValueError(
            f"student initialization checkpoint has unsupported role: {student_role}"
        )
    print(
        f"Initialized distillation student from: {Path(student_checkpoint).resolve()}",
        flush=True,
    )
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()

    settings = config["training"]["distill"]
    criterion = _kd_criterion(config, horizon_weighter).to(device)
    distill_epochs = int(settings["epochs"])
    distill_learning_rate = float(
        settings.get("learning_rate", config["training"]["optimizer"]["learning_rate"])
    )
    student_optimizer = _optimizer(
        student,
        config,
        list(criterion.parameters()),
        role="student-kd",
        learning_rate=distill_learning_rate,
    )
    student_scheduler = _scheduler(
        student_optimizer, config, total_epochs=distill_epochs
    )
    teacher_optimizer = None
    teacher_scheduler = None
    if bool(settings.get("co_evolution", False)):
        for parameter in teacher.parameters():
            parameter.requires_grad_(True)
        teacher_optimizer = _optimizer(teacher, config, role="teacher")
        teacher_scheduler = _scheduler(
            teacher_optimizer, config, total_epochs=distill_epochs
        )
    teacher_criterion = _supervised_criterion(config)
    loaders: LoaderBundle | None = None
    history: list[dict[str, Any]] = []
    best = float("inf")
    epochs_without_improvement = 0
    early_stopping_patience = int(settings.get("early_stopping_patience", 0))
    minimum_improvement = float(settings.get("minimum_improvement", 0.0))
    selection_metric = str(settings.get("selection_metric", "ground_truth_rmse"))
    ema_decay = float(settings.get("ema_decay", 0.0))
    student_ema: ExponentialMovingAverage | None = None
    reference_checkpoint_value = settings.get("initialization_reference_checkpoint")
    reference_checkpoint = (
        Path(reference_checkpoint_value).resolve()
        if reference_checkpoint_value is not None
        else None
    )
    primary_state: dict[str, torch.Tensor] | None = None
    reference_state: dict[str, torch.Tensor] | None = None
    selected_initialization_weight = 1.0
    if reference_checkpoint is not None:
        reference_model_config = checkpoint_model_config(reference_checkpoint)
        if (
            reference_model_config is not None
            and reference_model_config != configured_student
        ):
            raise ValueError(
                "student reference checkpoint model_config differs from the "
                "current student configuration"
            )
        primary_state = {
            name: value.detach().clone()
            for name, value in _unwrap(student).state_dict().items()
        }
        reference_model = build_model(
            config, "student-kd", model_config=reference_model_config
        ).to(device)
        load_checkpoint(reference_model, reference_checkpoint, device)
        reference_state = {
            name: value.detach().clone()
            for name, value in reference_model.state_dict().items()
        }
        del reference_model
    checkpoint = layout.checkpoint_path("distill")
    last_checkpoint = layout.last_checkpoint_path("distill")
    best_model_variant = "raw"
    selection_weighter: IrradianceDensityRatio | None = None
    try:
        loaders = build_loaders(config)
        _ensure_nonempty(loaders.train, "train")
        _ensure_nonempty(loaders.val, "validation")
        if selection_metric.startswith("importance_weighted_"):
            selection_weighter = build_validation_density_ratio(config)
            print(
                "[distill] validation density-ratio boundaries="
                f"{selection_weighter.boundaries.tolist()} ratios="
                f"{selection_weighter.ratios.tolist()}",
                flush=True,
            )
        if primary_state is not None and reference_state is not None:
            mix_weights = [
                float(weight) for weight in settings["initialization_mix_weights"]
            ]
            mix_results = []
            for primary_weight in mix_weights:
                mixed_state = _interpolate_model_states(
                    primary_state, reference_state, primary_weight
                )
                _unwrap(student).load_state_dict(mixed_state, strict=True)
                candidate_values = _run_ground_truth_metrics(
                    student,
                    loaders.val,
                    config,
                    device,
                    selection_weighter,
                )
                candidate_score = candidate_values[selection_metric]
                mix_results.append((candidate_score, primary_weight))
                print(
                    "[distill] initialization soup "
                    f"primary_weight={primary_weight:.3f} "
                    f"{selection_metric}={candidate_score:.6f}",
                    flush=True,
                )
            _, selected_initialization_weight = min(mix_results)
            selected_state = _interpolate_model_states(
                primary_state, reference_state, selected_initialization_weight
            )
            _unwrap(student).load_state_dict(selected_state, strict=True)
            best_model_variant = f"soup-{selected_initialization_weight:.3f}"
            del primary_state, reference_state
        student_ema = (
            ExponentialMovingAverage(student, ema_decay) if ema_decay else None
        )
        initial_values = _run_distill_epoch(
            student,
            teacher,
            loaders.val,
            criterion,
            config,
            device,
            student_optimizer=None,
            teacher_optimizer=None,
            teacher_criterion=teacher_criterion,
            selection_weighter=selection_weighter,
        )
        best = initial_values[selection_metric]
        initial_row: dict[str, Any] = {
            "epoch": 0,
            "learning_rate": student_optimizer.param_groups[0]["lr"],
            "validation_model": best_model_variant,
            "initialization_primary_weight": selected_initialization_weight,
        }
        initial_row.update(
            {f"val_{key}": value for key, value in initial_values.items()}
        )
        history.append(initial_row)
        _write_history(layout.stage_dir("distill") / "history.csv", history)
        _save_checkpoint(
            checkpoint,
            student,
            role="student-kd",
            epoch=0,
            validation_loss=best,
            best_validation_loss=best,
            epochs_without_improvement=0,
            config=config,
            horizon_weighter=horizon_weighter,
            optimizer=student_optimizer,
            scheduler=student_scheduler,
            model_variant=best_model_variant,
        )
        print(
            f"[distill] epoch 0 baseline {selection_metric}={best:.6f}",
            flush=True,
        )
        for epoch in range(1, distill_epochs + 1):
            train_values = _run_distill_epoch(
                student,
                teacher,
                loaders.train,
                criterion,
                config,
                device,
                student_optimizer=student_optimizer,
                teacher_optimizer=teacher_optimizer,
                teacher_criterion=teacher_criterion,
                student_ema=student_ema,
            )
            select_raw_and_ema = bool(settings.get("select_raw_and_ema", False))
            raw_selection_values = (
                _run_ground_truth_metrics(
                    student, loaders.val, config, device, selection_weighter
                )
                if student_ema is not None and select_raw_and_ema
                else None
            )
            validation_context = (
                student_ema.average_parameters(student)
                if student_ema is not None
                else nullcontext()
            )
            with validation_context:
                val_values = _run_distill_epoch(
                    student,
                    teacher,
                    loaders.val,
                    criterion,
                    config,
                    device,
                    student_optimizer=None,
                    teacher_optimizer=None,
                    teacher_criterion=teacher_criterion,
                    selection_weighter=selection_weighter,
                )
            if selection_metric not in val_values:
                raise ValueError(
                    f"unsupported distillation selection metric: {selection_metric}"
                )
            ema_selection_value = val_values[selection_metric]
            if (
                raw_selection_values is not None
                and raw_selection_values[selection_metric] < ema_selection_value
            ):
                selection_value = raw_selection_values[selection_metric]
                candidate_model_variant = "raw"
            else:
                selection_value = ema_selection_value
                candidate_model_variant = "ema" if student_ema is not None else "raw"
            _step_scheduler(student_scheduler, selection_value)
            if teacher_scheduler is not None:
                _step_scheduler(teacher_scheduler, selection_value)
            row: dict[str, Any] = {
                "epoch": epoch,
                "learning_rate": student_optimizer.param_groups[0]["lr"],
                "validation_model": candidate_model_variant,
                "selection_value": selection_value,
            }
            if raw_selection_values is not None:
                row.update(
                    {
                        f"raw_val_{key}": value
                        for key, value in raw_selection_values.items()
                    }
                )
                row["ema_val_ground_truth_mae"] = val_values["ground_truth_mae"]
                row["ema_val_ground_truth_rmse"] = val_values["ground_truth_rmse"]
            row.update({f"train_{key}": value for key, value in train_values.items()})
            row.update({f"val_{key}": value for key, value in val_values.items()})
            history.append(row)
            _write_history(layout.stage_dir("distill") / "history.csv", history)
            print(
                f"[distill] epoch {epoch}/{settings['epochs']} "
                f"train={train_values['total_loss']:.6f} "
                f"val={val_values['total_loss']:.6f} "
                f"{selection_metric}={selection_value:.6f} "
                f"weights={candidate_model_variant}",
                flush=True,
            )
            improved = selection_value < best - minimum_improvement
            if improved:
                best = selection_value
                epochs_without_improvement = 0
                best_model_variant = candidate_model_variant
                checkpoint_context = (
                    student_ema.average_parameters(student)
                    if student_ema is not None and best_model_variant == "ema"
                    else nullcontext()
                )
                with checkpoint_context:
                    _save_checkpoint(
                        checkpoint,
                        student,
                        role="student-kd",
                        epoch=epoch,
                        validation_loss=selection_value,
                        best_validation_loss=best,
                        epochs_without_improvement=epochs_without_improvement,
                        config=config,
                        horizon_weighter=horizon_weighter,
                        optimizer=student_optimizer,
                        scheduler=student_scheduler,
                        model_variant=best_model_variant,
                    )
            else:
                epochs_without_improvement += 1
            _save_checkpoint(
                last_checkpoint,
                student,
                role="student-kd",
                epoch=epoch,
                validation_loss=selection_value,
                best_validation_loss=best,
                epochs_without_improvement=epochs_without_improvement,
                config=config,
                horizon_weighter=horizon_weighter,
                optimizer=student_optimizer,
                scheduler=student_scheduler,
                model_variant="raw",
            )
            if (
                early_stopping_patience > 0
                and epochs_without_improvement >= early_stopping_patience
            ):
                print(
                    f"[distill] early stopping after {epoch} epochs; "
                    f"best {selection_metric}={best:.6f}",
                    flush=True,
                )
                break
        load_checkpoint(student, checkpoint, device, horizon_weighter)
        deferred_test = not config["evaluation"].get("evaluate_test_after_training", True)
        metrics = {} if deferred_test else evaluate_model(
            student, loaders.test, config, device, layout.stage_dir("distill")
        )
    finally:
        if loaders is not None:
            loaders.close()
    return {
        "checkpoint": str(checkpoint),
        "last_checkpoint": str(last_checkpoint),
        "teacher_checkpoint": str(Path(teacher_checkpoint).resolve()),
        "student_initial_checkpoint": str(Path(student_checkpoint).resolve()),
        "student_reference_checkpoint": (
            str(reference_checkpoint) if reference_checkpoint is not None else None
        ),
        "initialization_primary_weight": selected_initialization_weight,
        "best_validation_loss": best,
        "selection_metric": selection_metric,
        "checkpoint_weights": best_model_variant,
        "test_evaluation_deferred": deferred_test,
        "validation_density_ratio": (
            {
                "boundaries": selection_weighter.boundaries.tolist(),
                "ratios": selection_weighter.ratios.tolist(),
            }
            if selection_weighter is not None
            else None
        ),
        "metrics": metrics,
        "horizon_weights": {
            f"{minute}min": weight
            for minute, weight in zip(
                config["evaluation"]["horizon_minutes"],
                horizon_weighter.normalized_weights().detach().cpu().tolist(),
            )
        },
        "parameters": count_parameters(_unwrap(student)),
        "device": str(device),
    }


def evaluate_checkpoint(
    config: dict[str, Any],
    layout: RunLayout,
    role: str,
    checkpoint: str | Path,
) -> dict[str, Any]:
    stage = {
        "teacher": "teacher",
        "student-supervised": "student-supervised",
        "student-kd": "distill",
    }.get(role)
    if stage is None:
        raise ValueError(f"unsupported evaluation role: {role}")
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(config)
    saved_model_config = checkpoint_model_config(checkpoint)
    model = _prepare_model(
        build_model(config, role, model_config=saved_model_config),
        device,
        int(config["training"].get("gpus", 1)),
    )
    metadata = load_checkpoint(model, checkpoint, device)
    loader = build_loader(config, "test")
    try:
        metrics = evaluate_model(model, loader, config, device, layout.stage_dir(stage))
    finally:
        dataset = loader.dataset
        if hasattr(dataset, "close"):
            dataset.close()
    return {
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_metadata": metadata,
        "metrics": metrics,
        "parameters": count_parameters(_unwrap(model)),
        "device": str(device),
    }
