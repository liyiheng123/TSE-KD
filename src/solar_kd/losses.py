"""Regression-specific distillation objectives for multimodal forecasting."""

from typing import Dict, Iterable, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


FeatureInput = Union[torch.Tensor, Dict[str, torch.Tensor]]


def physical_ramps(values: torch.Tensor, horizon_minutes: torch.Tensor,
                   valid: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Adjacent future-output slopes only, in W/m2/min; supports missing endpoints."""
    times = torch.as_tensor(horizon_minutes, dtype=values.dtype, device=values.device)
    if times.ndim == 1:
        times = times.expand_as(values)
    if times.shape != values.shape or values.ndim != 2:
        raise ValueError('values and timestamps must have matching [batch,horizon] shapes')
    gaps = times[:, 1:] - times[:, :-1]
    if not torch.isfinite(gaps).all() or (gaps <= 0).any():
        raise ValueError('future target time gaps must be finite and positive')
    valid = torch.isfinite(values) if valid is None else valid & torch.isfinite(values)
    cleaned = torch.where(valid, values, torch.zeros_like(values))
    return (cleaned[:, 1:] - cleaned[:, :-1]) / gaps, valid[:, 1:] & valid[:, :-1]


class RampSourceLoss(nn.Module):
    """Controlled A/B/C/D losses; no confidence, features, affinity or PCGrad.

    Huber arguments retain physical units. Positive scales are frozen from
    training-only persistence errors and shared by every experimental group.
    """
    GROUPS = ('S_SUP', 'S_KD', 'S_KD_GT_RAMP', 'S_KD_TEACHER_RAMP')

    def __init__(self, group: str, point_scale: float, ramp_scales: Sequence[float],
                 horizon_minutes: Sequence[float] = (10, 30, 60),
                 prediction_weight: float = 1.0, ramp_weight: float = 0.2,
                 point_delta: float = 25.0, ramp_delta: float = 1.0):
        super().__init__()
        if group not in self.GROUPS or point_scale <= 0 or any(s <= 0 for s in ramp_scales):
            raise ValueError('invalid RampSourceLoss group or scales')
        self.group, self.point_scale = group, point_scale
        self.prediction_weight, self.ramp_weight = prediction_weight, ramp_weight
        self.point_delta, self.ramp_delta = point_delta, ramp_delta
        self.register_buffer('times', torch.tensor(horizon_minutes, dtype=torch.float32))
        self.register_buffer('ramp_scales', torch.tensor(ramp_scales, dtype=torch.float32))
        if len(ramp_scales) != len(horizon_minutes) - 1:
            raise ValueError('one ramp scale is required per adjacent future interval')

    @staticmethod
    def masked_huber(prediction, target, mask, delta):
        cleaned = torch.where(mask, target, prediction.detach())
        error = F.huber_loss(prediction, cleaned, delta=delta, reduction='none')
        counts = mask.sum(dim=0)
        losses = (error * mask).sum(dim=0) / counts.clamp_min(1)
        return losses, counts > 0

    def forward(self, student, target, teacher=None, valid=None, times=None):
        if student.shape != target.shape or student.ndim != 2:
            raise ValueError('student and target must have matching [batch,horizon] shapes')
        mask = torch.isfinite(target) if valid is None else valid & torch.isfinite(target)
        def average(values, present):
            return (values * present).sum() / present.sum().clamp_min(1)
        point, present = self.masked_huber(student, target, mask, self.point_delta)
        true = average(point, present) / self.point_scale
        pred = ramp = student.sum() * 0
        if self.group != 'S_SUP':
            if teacher is None or teacher.shape != student.shape:
                raise ValueError('a matching fixed teacher forecast is required')
            teacher = teacher.detach()
            matching, matching_present = self.masked_huber(student, teacher, mask & torch.isfinite(teacher), self.point_delta)
            pred = average(matching, matching_present) / self.point_scale
        if self.group in ('S_KD_GT_RAMP', 'S_KD_TEACHER_RAMP'):
            ramp_times = self.times if times is None else times
            student_ramp, endpoint_mask = physical_ramps(student, ramp_times, mask)
            source = target if self.group == 'S_KD_GT_RAMP' else teacher
            source_ramp, source_mask = physical_ramps(source.detach(), ramp_times, mask)
            terms, available = self.masked_huber(student_ramp, source_ramp,
                                                  endpoint_mask & source_mask, self.ramp_delta)
            ramp = average(terms / self.ramp_scales, available)
        return {'loss': true + self.prediction_weight * pred + self.ramp_weight * ramp,
                'true': true, 'prediction': pred, 'ramp': ramp}


class HomoscedasticUncertaintyWeighting(nn.Module):
    """Learn stable task weights from one log variance per forecast horizon.

    The objective follows uncertainty-based multi-task learning. At zero log
    variance it is exactly the ordinary mean across horizons; during training,
    noisier horizons receive lower precision while the log-variance penalty
    prevents a trivial all-zero weighting solution.
    """

    def __init__(
        self,
        num_horizons: int,
        initial_log_variance: Sequence[float] | None = None,
        min_log_variance: float = -5.0,
        max_log_variance: float = 5.0,
    ) -> None:
        super().__init__()
        if num_horizons <= 0:
            raise ValueError("num_horizons must be positive")
        initial = list(initial_log_variance or [0.0] * num_horizons)
        if len(initial) != num_horizons:
            raise ValueError("initial_log_variance must match num_horizons")
        if min_log_variance >= max_log_variance:
            raise ValueError("min_log_variance must be smaller than max_log_variance")
        self.num_horizons = num_horizons
        self.min_log_variance = float(min_log_variance)
        self.max_log_variance = float(max_log_variance)
        self.log_variances = nn.Parameter(torch.tensor(initial, dtype=torch.float32))

    def bounded_log_variances(self) -> torch.Tensor:
        return self.log_variances.clamp(
            min=self.min_log_variance, max=self.max_log_variance
        )

    def normalized_weights(self) -> torch.Tensor:
        """Return positive precision weights normalized to sum to one."""
        return torch.softmax(-self.bounded_log_variances(), dim=0)

    def reduce(
        self, per_horizon_losses: torch.Tensor, *, regularize: bool
    ) -> torch.Tensor:
        if (
            per_horizon_losses.ndim != 1
            or per_horizon_losses.numel() != self.num_horizons
        ):
            raise ValueError(
                "per_horizon_losses must have one scalar per horizon, got "
                f"{tuple(per_horizon_losses.shape)}"
            )
        if regularize:
            log_variances = self.bounded_log_variances()
            return (
                torch.exp(-log_variances) * per_horizon_losses + log_variances
            ).mean()
        return torch.sum(self.normalized_weights() * per_horizon_losses)


def _as_feature_dict(features: FeatureInput) -> Dict[str, torch.Tensor]:
    if isinstance(features, dict):
        return features
    return {"fusion": features}


def _cosine_distance(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    teacher = teacher.detach()
    return 1.0 - F.cosine_similarity(student, teacher, dim=-1).mean()


def _zero_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def compute_multimodal_feature_similarity(
    student_features: FeatureInput,
    teacher_features: FeatureInput,
    keys: Iterable[str] = ("image", "temporal", "fusion"),
) -> torch.Tensor:
    """Mean cosine similarity over the modality features shared by both models."""
    student_features = _as_feature_dict(student_features)
    teacher_features = _as_feature_dict(teacher_features)
    similarities = []
    for key in keys:
        if key not in student_features or key not in teacher_features:
            continue
        similarities.append(
            F.cosine_similarity(
                student_features[key], teacher_features[key].detach(), dim=-1
            ).mean()
        )
    if not similarities:
        reference = next(iter(student_features.values()))
        return _zero_loss(reference)
    return torch.stack(similarities).mean()


class MultimodalRegressionKDLoss(nn.Module):
    """Distill forecasts, ramps and two-modal temporal representations.

    Unlike classification KD, no softmax temperature or categorical KL is
    used.  Each forecast horizon remains a continuous regression target.
    Teacher-expert disagreement downweights unreliable pseudo-targets.
    """

    def __init__(
        self,
        ground_truth_weight: float = 1.0,
        prediction_weight: float = 0.5,
        ramp_weight: float = 0.2,
        image_feature_weight: float = 0.1,
        temporal_feature_weight: float = 0.1,
        fusion_feature_weight: float = 0.2,
        relation_weight: float = 0.1,
        forecast_loss_scale: float = 1.0,
        ramp_loss_scale: float = 1.0,
        huber_delta: float = 1.0,
        horizon_weighter: HomoscedasticUncertaintyWeighting | None = None,
        horizon_minutes: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.ground_truth_weight = ground_truth_weight
        self.prediction_weight = prediction_weight
        self.ramp_weight = ramp_weight
        self.image_feature_weight = image_feature_weight
        self.temporal_feature_weight = temporal_feature_weight
        self.fusion_feature_weight = fusion_feature_weight
        self.relation_weight = relation_weight
        if forecast_loss_scale <= 0.0 or ramp_loss_scale <= 0.0:
            raise ValueError("KD loss scales must be positive")
        self.forecast_loss_scale = float(forecast_loss_scale)
        self.ramp_loss_scale = float(ramp_loss_scale)
        self.huber_delta = huber_delta
        self.horizon_weighter = horizon_weighter
        minutes = list(horizon_minutes or [])
        self.register_buffer(
            "horizon_minutes",
            torch.tensor(minutes, dtype=torch.float32),
            persistent=False,
        )

    def _teacher_confidence(
        self,
        teacher_output: torch.Tensor,
        teacher_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        expert_predictions = teacher_features.get("expert_predictions")
        if expert_predictions is None:
            return torch.ones_like(teacher_output)

        expert_predictions = expert_predictions.detach()
        disagreement = expert_predictions.std(dim=-1, unbiased=False)
        scale = teacher_output.detach().abs() + self.huber_delta
        confidence = 1.0 / (1.0 + disagreement / scale)
        # Preserve the global magnitude of the configured prediction weight;
        # confidence only redistributes it across samples and horizons.
        confidence = confidence / confidence.mean().clamp_min(1e-6)
        return confidence.clamp(0.25, 2.0)

    def _feature_loss(
        self,
        key: str,
        student_features: Dict[str, torch.Tensor],
        teacher_features: Dict[str, torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if key not in student_features or key not in teacher_features:
            return _zero_loss(reference)
        return _cosine_distance(student_features[key], teacher_features[key])

    def forward(
        self,
        student_output: torch.Tensor,
        teacher_output: torch.Tensor,
        target: torch.Tensor,
        student_features: FeatureInput,
        teacher_features: FeatureInput,
    ) -> Dict[str, torch.Tensor]:
        if student_output.shape != target.shape:
            raise ValueError(
                "student output and target shapes must match, got "
                f"{tuple(student_output.shape)} and {tuple(target.shape)}"
            )
        if teacher_output.shape != student_output.shape:
            raise ValueError(
                "teacher and student output shapes must match, got "
                f"{tuple(teacher_output.shape)} and {tuple(student_output.shape)}"
            )

        student_features = _as_feature_dict(student_features)
        teacher_features = _as_feature_dict(teacher_features)
        teacher_output = teacher_output.detach()

        hard_elementwise = F.huber_loss(
            student_output, target, delta=self.huber_delta, reduction="none"
        )
        hard_per_horizon = hard_elementwise.mean(dim=0)
        confidence = self._teacher_confidence(teacher_output, teacher_features)
        prediction_elementwise = F.huber_loss(
            student_output,
            teacher_output,
            delta=self.huber_delta,
            reduction="none",
        )
        prediction_per_horizon = (prediction_elementwise * confidence).mean(dim=0)

        forecast_per_horizon = (
            self.ground_truth_weight * hard_per_horizon
            + self.prediction_weight * prediction_per_horizon
        )
        if self.horizon_weighter is None:
            hard_loss = hard_per_horizon.mean()
            prediction_loss = prediction_per_horizon.mean()
            forecast_loss = forecast_per_horizon.mean()
            horizon_regularization = _zero_loss(student_output)
            horizon_weights = torch.full_like(
                hard_per_horizon, 1.0 / hard_per_horizon.numel()
            )
        else:
            hard_loss = self.horizon_weighter.reduce(hard_per_horizon, regularize=False)
            prediction_loss = self.horizon_weighter.reduce(
                prediction_per_horizon, regularize=False
            )
            forecast_loss = self.horizon_weighter.reduce(
                forecast_per_horizon, regularize=True
            )
            horizon_regularization = (
                self.horizon_weighter.bounded_log_variances().mean()
            )
            horizon_weights = self.horizon_weighter.normalized_weights()

        if student_output.size(1) > 1:
            if self.horizon_minutes.numel() not in (0, student_output.size(1)):
                raise ValueError(
                    "horizon_minutes must have one value per student output"
                )
            if self.horizon_minutes.numel():
                gaps = self.horizon_minutes[1:] - self.horizon_minutes[:-1]
                if torch.any(gaps <= 0):
                    raise ValueError("horizon_minutes must be strictly increasing")
                # Normalize to the shortest interval. This compares physical
                # rates without shrinking the historical ramp-loss scale.
                gap_scale = gaps / gaps.min()
            else:
                gap_scale = student_output.new_ones(student_output.size(1) - 1)
            student_ramp = (student_output[:, 1:] - student_output[:, :-1]) / gap_scale
            teacher_ramp = (teacher_output[:, 1:] - teacher_output[:, :-1]) / gap_scale
            ramp_loss = F.huber_loss(student_ramp, teacher_ramp, delta=self.huber_delta)
        else:
            ramp_loss = _zero_loss(student_output)

        image_feature_loss = self._feature_loss(
            "image", student_features, teacher_features, student_output
        )
        temporal_feature_loss = self._feature_loss(
            "temporal", student_features, teacher_features, student_output
        )
        fusion_alignment_loss = self._feature_loss(
            "fusion", student_features, teacher_features, student_output
        )

        if "fusion" in student_features and "fusion" in teacher_features:
            student_fusion = F.normalize(student_features["fusion"], dim=-1)
            teacher_fusion = F.normalize(teacher_features["fusion"].detach(), dim=-1)
            student_relation = student_fusion @ student_fusion.transpose(0, 1)
            teacher_relation = teacher_fusion @ teacher_fusion.transpose(0, 1)
            relation_loss = F.mse_loss(student_relation, teacher_relation)
        else:
            relation_loss = _zero_loss(student_output)

        fusion_feature_loss = fusion_alignment_loss
        normalized_forecast_loss = forecast_loss / self.forecast_loss_scale
        normalized_ramp_loss = ramp_loss / self.ramp_loss_scale
        total_loss = (
            normalized_forecast_loss
            + self.ramp_weight * normalized_ramp_loss
            + self.image_feature_weight * image_feature_loss
            + self.temporal_feature_weight * temporal_feature_loss
            + self.fusion_feature_weight * fusion_feature_loss
            + self.relation_weight * relation_loss
        )

        result = {
            "total_loss": total_loss,
            "forecast_loss": forecast_loss,
            "normalized_forecast_loss": normalized_forecast_loss,
            "hard_loss": hard_loss,
            "prediction_loss": prediction_loss,
            "ramp_loss": ramp_loss,
            "normalized_ramp_loss": normalized_ramp_loss,
            "image_feature_loss": image_feature_loss,
            "temporal_feature_loss": temporal_feature_loss,
            "fusion_feature_loss": fusion_feature_loss,
            "relation_loss": relation_loss,
            "horizon_regularization": horizon_regularization,
            "teacher_confidence": confidence.mean().detach(),
        }
        for index, weight in enumerate(horizon_weights):
            minute = (
                int(self.horizon_minutes[index].item())
                if self.horizon_minutes.numel()
                else index + 1
            )
            result[f"horizon_weight_{minute}min"] = weight.detach()
        return result
