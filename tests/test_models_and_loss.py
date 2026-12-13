from __future__ import annotations

import pytest
import torch

from solar_kd.losses import (
    HomoscedasticUncertaintyWeighting,
    MultimodalRegressionKDLoss,
)
from solar_kd.models import MobileNetV3GatedStudent, MultiExpertTeacher


def test_student_concat_uses_both_encoded_vectors_directly_and_preserves_residual():
    student = MobileNetV3GatedStudent(
        stack=4, fusion_type="concat", residual_prediction=True,
        validate_history_length=True, pretrained_backbone=False,
    ).eval()
    images = torch.rand(2, 4, 3, 64, 64)
    history = torch.tensor([[100., 110., 120., 130.], [400., 410., 420., 430.]])
    prediction, features = student(images, history)
    assert student.fusion is None
    assert not any(name.startswith("fusion.") for name, _ in student.named_parameters())
    assert "fusion_gate" not in features
    assert student.predictor[0].in_features == 256
    assert student.predictor[0].out_features == 128
    assert torch.equal(features["fusion"], torch.cat((features["image"], features["temporal"]), -1))
    assert torch.equal(prediction, history[:, -1:].expand(-1, 3))
    # A nonzero output head allows the supervision signal to reach both branches.
    torch.nn.init.normal_(student.predictor[-1].weight, std=0.1)
    prediction, _ = student(images, history)
    prediction.square().mean().backward()
    assert student.image_lstm.weight_ih_l0.grad.abs().sum() > 0
    assert student.temporal_encoder.temporal_lstm.weight_ih_l0.grad.abs().sum() > 0


def test_legacy_student_default_remains_strictly_compatible_with_explicit_gated():
    default = MobileNetV3GatedStudent(pretrained_backbone=False)
    explicit = MobileNetV3GatedStudent(pretrained_backbone=False, fusion_type="gated")
    loaded = explicit.load_state_dict(default.state_dict(), strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    assert sum(p.numel() for p in default.parameters()) == 1_562_595
    with pytest.raises(ValueError, match="fusion_type"):
        MobileNetV3GatedStudent(fusion_type="unknown")


def test_model_shapes_parameter_counts_and_frozen_teacher() -> None:
    teacher = MultiExpertTeacher(pretrained_backbone=False, vision_input_size=56)
    student = MobileNetV3GatedStudent(pretrained_backbone=False)
    assert sum(parameter.numel() for parameter in teacher.parameters()) == 22_818_066
    assert (
        sum(
            parameter.numel()
            for parameter in teacher.parameters()
            if parameter.requires_grad
        )
        == 761_874
    )
    assert all(
        not parameter.requires_grad for parameter in teacher.image_encoder.parameters()
    )
    assert sum(parameter.numel() for parameter in student.parameters()) == 1_562_595
    teacher.train()
    assert not teacher.image_encoder.training

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    student.eval()
    images = torch.rand(2, 3, 3, 64, 64)
    history = torch.rand(2, 7)
    target = torch.rand(2, 3)
    with torch.no_grad():
        teacher_prediction, teacher_features = teacher(images, history)
    student_prediction, student_features = student(images, history)
    assert teacher_prediction.shape == (2, 3)
    assert student_prediction.shape == (2, 3)

    horizon_weighter = HomoscedasticUncertaintyWeighting(3)
    losses = MultimodalRegressionKDLoss(
        horizon_weighter=horizon_weighter,
        horizon_minutes=[10, 30, 60],
    )(
        student_prediction,
        teacher_prediction,
        target,
        student_features,
        teacher_features,
    )
    losses["total_loss"].backward()
    assert any(parameter.grad is not None for parameter in student.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert horizon_weighter.log_variances.grad is not None
    assert torch.isclose(horizon_weighter.normalized_weights().sum(), torch.tensor(1.0))
    assert set(key for key in losses if key.startswith("horizon_weight_")) == {
        "horizon_weight_10min",
        "horizon_weight_30min",
        "horizon_weight_60min",
    }


def test_uncertainty_weighting_downweights_the_noisiest_horizon() -> None:
    weighting = HomoscedasticUncertaintyWeighting(3)
    optimizer = torch.optim.SGD(weighting.parameters(), lr=0.1)
    objective = weighting.reduce(torch.tensor([1.0, 4.0, 16.0]), regularize=True)
    objective.backward()
    optimizer.step()
    weights = weighting.normalized_weights().detach()
    assert weights[2] < weights[1] < weights[0]


def test_kd_regression_losses_are_scaled_before_feature_combination() -> None:
    student = torch.zeros(2, 3, requires_grad=True)
    teacher = torch.zeros_like(student)
    target = torch.ones_like(student)
    losses = MultimodalRegressionKDLoss(
        ground_truth_weight=1.0,
        prediction_weight=0.0,
        ramp_weight=0.0,
        image_feature_weight=0.0,
        temporal_feature_weight=0.0,
        fusion_feature_weight=0.0,
        relation_weight=0.0,
        forecast_loss_scale=10.0,
        ramp_loss_scale=5.0,
        huber_delta=1.0,
    )(student, teacher, target, {}, {})
    assert torch.isclose(losses["forecast_loss"], torch.tensor(0.5))
    assert torch.isclose(losses["normalized_forecast_loss"], torch.tensor(0.05))
    assert torch.isclose(losses["normalized_ramp_loss"], torch.tensor(0.0))
    assert torch.isclose(losses["total_loss"], torch.tensor(0.05))
    losses["total_loss"].backward()
    assert student.grad is not None

    with pytest.raises(ValueError, match="scales must be positive"):
        MultimodalRegressionKDLoss(forecast_loss_scale=0.0)


def test_optimized_teacher_starts_from_persistence_and_validates_history() -> None:
    teacher = MultiExpertTeacher(
        stack=3,
        pretrained_backbone=False,
        vision_input_size=56,
        imagenet_normalize=True,
        normalize_irradiance=True,
        irradiance_mean=400.0,
        irradiance_std=200.0,
        residual_prediction=True,
        validate_history_length=True,
    ).eval()
    images = torch.rand(2, 3, 3, 64, 64)
    history = torch.tensor([[100.0, 120.0, 140.0], [500.0, 480.0, 460.0]])
    with torch.no_grad():
        prediction, features = teacher(images, history)
    persistence = history[:, -1:].expand(-1, 3)
    assert torch.allclose(prediction, persistence)
    assert torch.allclose(
        features["expert_predictions"], persistence.unsqueeze(-1).expand(-1, -1, 3)
    )

    with pytest.raises(ValueError, match="expected 3 image frames"):
        teacher(torch.rand(2, 4, 3, 64, 64), history)


def test_optimized_student_starts_from_persistence_and_supports_large_backbone() -> None:
    student = MobileNetV3GatedStudent(
        stack=3,
        irradiance_dim=64,
        image_lstm_layers=2,
        pretrained_backbone=False,
        vision_backbone="mobilenet_v3_large",
        imagenet_normalize=True,
        normalize_irradiance=True,
        irradiance_mean=400.0,
        irradiance_std=200.0,
        residual_prediction=True,
        validate_history_length=True,
    ).eval()
    images = torch.rand(2, 3, 3, 64, 64)
    history = torch.tensor([[100.0, 120.0, 140.0], [500.0, 480.0, 460.0]])
    with torch.no_grad():
        prediction, features = student(images, history)

    assert torch.allclose(prediction, history[:, -1:].expand(-1, 3))
    assert features["image"].shape == (2, 128)
    assert features["temporal"].shape == (2, 128)
    with pytest.raises(ValueError, match="expected 3 irradiance values"):
        student(images, torch.rand(2, 4))
