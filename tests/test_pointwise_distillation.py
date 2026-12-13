import pytest
import torch
from torch import nn
from torch.nn import functional as F
from types import SimpleNamespace

from solar_kd.pointwise_distillation import (
    SpatialFeatureCapture, PointwiseSpatialLoss, MultiScaleSpatialLoss,
)


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


class Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, value):
        return value * self.factor


class TeacherEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = SimpleNamespace(grid_size=(2, 3), patch_size=(2, 2))
        self.num_prefix_tokens = 1
        self.blocks = nn.ModuleList([Scale(1.), Scale(2.), Scale(3.)])

    def forward(self, images):
        tokens = F.avg_pool2d(images, self.patch_embed.patch_size).flatten(2).transpose(1, 2)
        cls = tokens.new_full((len(tokens), 1, 3), 999.)
        tokens = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens[:, 0]


class TeacherTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()

    def forward(self, sequence):
        return self.encoder(sequence)[:, -1]


class FakeLMP(nn.Module):
    def forward(self, sequence):
        return sequence[:, -1:], sequence.transpose(1, 2)


class StudentTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.lmpnet = FakeLMP()

    def forward(self, sequence):
        one_step, _ = self.lmpnet(sequence)
        return one_step[:, 0]


class Model(nn.Module):
    def __init__(self, role):
        super().__init__()
        self.role = role
        if role == "teacher":
            self.image_encoder = TeacherEncoder()
            branch = TeacherTemporal
        else:
            layers = [nn.AvgPool2d(2)]
            for factor in (1., 2., 3.):
                conv = nn.Conv2d(3, 3, 1, bias=False)
                with torch.no_grad():
                    conv.weight.copy_(factor * torch.eye(3).reshape(3, 3, 1, 1))
                layers.append(conv)
            self.image_encoder = nn.Sequential(*layers)
            branch = StudentTemporal
        self.image_temporal = branch()
        self.temporal_encoder = branch()

    def forward(self, images, history):
        batch, frames = images.shape[:2]
        visual = self.image_encoder(images.flatten(0, 1))
        if self.role == "student":
            visual = visual.mean(dim=(-2, -1))
        image = self.image_temporal(visual.reshape(batch, frames, -1))
        ghi = self.temporal_encoder(history.unsqueeze(-1))
        return image.mean(dim=-1, keepdim=True) + ghi, {"image": image, "temporal": ghi}


def capture_model(model, role):
    return SpatialFeatureCapture(model, role, teacher_layers=(0, 1, 2), student_layers=(1, 2, 3))


@pytest.mark.parametrize("role", ["teacher", "student"])
def test_spatial_capture_preserves_frame_and_patch_coordinates_and_model(role):
    model = Model(role).eval()
    images = torch.arange(2 * 4 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 4, 3, 4, 6)
    history = torch.randn(2, 4)
    expected_prediction = model(images, history)[0]
    state_keys = set(model.state_dict())
    capture = capture_model(model, role)
    prediction, features = capture(images, history)
    torch.testing.assert_close(prediction, expected_prediction, rtol=0, atol=0)
    expected_spatial = F.avg_pool2d(images.flatten(0, 1), 2).reshape(2, 4, 3, 2, 3)
    for stage, factor in zip(("early", "middle", "late"), (1., 2., 6.)):
        torch.testing.assert_close(features["image_spatial_layers"][stage], factor * expected_spatial, rtol=0, atol=0)
    assert features["image_spatial"] is features["image_spatial_layers"]["late"]
    assert {"image", "image_tokens", "ghi_tokens", "image_spatial", "image_spatial_layers"} <= features.keys()
    assert state_keys == set(model.state_dict())
    capture.close()
    assert not any(module._forward_hooks for module in model.modules())


def test_capture_uses_actual_teacher_input_size_instead_of_pretrained_grid():
    model = Model("teacher").eval()
    model.vision_input_size = 224
    model.image_encoder.patch_embed = SimpleNamespace(grid_size=(37, 37), patch_size=(14, 14))
    images = torch.randn(1, 4, 3, 224, 224)
    capture = capture_model(model, "teacher")
    _, features = capture(images, torch.randn(1, 4))
    expected = F.avg_pool2d(images.flatten(0, 1), 14).reshape(1, 4, 3, 16, 16)
    for stage, factor in zip(("early", "middle", "late"), (1., 2., 6.)):
        torch.testing.assert_close(features["image_spatial_layers"][stage], factor * expected)
    capture.close()


def identity_loss(channels=3, temperature=.1):
    loss = PointwiseSpatialLoss(channels, channels, temperature)
    with torch.no_grad():
        loss.projector.weight.copy_(torch.eye(channels).reshape(channels, channels, 1, 1))
    return loss


def test_pointwise_loss_penalizes_spatial_or_temporal_permutation_without_matching():
    torch.manual_seed(11)
    features = torch.randn(2, 4, 3, 2, 3)
    loss = identity_loss()
    assert loss(features, features).item() < 1e-6
    assert loss(features, features.flip(-1)).item() > .1
    assert loss(features, features.flip(1)).item() > .1


def test_spatial_loss_fixed_resize_and_student_projector_gradient_only():
    torch.manual_seed(19)
    student = torch.randn(2, 4, 5, 2, 3, requires_grad=True)
    teacher = torch.randn(2, 4, 7, 4, 6, requires_grad=True)
    loss = PointwiseSpatialLoss(5, 7)
    value = loss(student, teacher)
    projected = loss.projector(student.flatten(0, 1))
    resized = F.interpolate(projected, size=(4, 6), mode="bilinear", align_corners=False)
    distance = (1 - (F.normalize(resized, dim=1) * F.normalize(teacher.flatten(0, 1), dim=1)).sum(1)).clamp_min(0)
    weights = F.softmax(distance.detach().flatten(1) / loss.temperature, dim=1).reshape_as(distance)
    expected = (weights * distance).sum(dim=(-2, -1)).mean()
    torch.testing.assert_close(value, expected)
    value.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    assert loss.projector.weight.grad is not None and loss.projector.weight.grad.abs().sum() > 0
    assert teacher.grad is None


def test_spatial_loss_does_not_mix_samples():
    torch.manual_seed(23)
    student = torch.randn(3, 4, 5, 2, 2)
    teacher = torch.randn(3, 4, 7, 3, 3)
    loss = PointwiseSpatialLoss(5, 7)
    batch = loss(student, teacher)
    singles = torch.stack([loss(s[None], t[None]) for s, t in zip(student, teacher)]).mean()
    torch.testing.assert_close(batch, singles)


def test_capture_keeps_student_gradient_and_detaches_teacher_spatial_features():
    images = torch.randn(2, 4, 3, 4, 6, requires_grad=True)
    history = torch.randn(2, 4)
    student = capture_model(Model("student"), "student")
    teacher = capture_model(Model("teacher"), "teacher")
    _, sf = student(images, history)
    _, tf = teacher(images, history)
    assert sf["image_spatial"].requires_grad
    assert not tf["image_spatial"].requires_grad
    PointwiseSpatialLoss(3, 3)(sf["image_spatial"], tf["image_spatial"]).backward()
    assert images.grad is not None and images.grad.abs().sum() > 0
    assert student.model.image_encoder[1].weight.grad is not None
    student.close()
    teacher.close()


def test_spatial_loss_requires_same_history_and_configured_channels():
    loss = PointwiseSpatialLoss(5, 7)
    with pytest.raises(ValueError, match="historical frames"):
        loss(torch.randn(2, 4, 5, 2, 2), torch.randn(2, 3, 7, 2, 2))
    with pytest.raises(ValueError, match="student spatial channels"):
        loss(torch.randn(2, 4, 6, 2, 2), torch.randn(2, 4, 7, 2, 2))


def test_spatial_weight_increases_with_distance_and_stops_gradient_only_for_weights():
    student = torch.tensor([[1., 0., -1.], [0., 1., 0.]]).reshape(1, 1, 2, 1, 3)
    student = student.expand(2, 4, -1, -1, -1).clone().requires_grad_()
    teacher = torch.tensor([1., 0.]).reshape(1, 1, 2, 1, 1).expand_as(student).clone().requires_grad_()
    loss = identity_loss(2, temperature=.5)
    value, weights = loss(student, teacher, return_weights=True)
    # Corresponding positions have cosine distances 0 (same), 1 and 2 (opposite).
    assert (weights[..., 0] < weights[..., 1]).all()
    assert (weights[..., 1] < weights[..., 2]).all()
    torch.testing.assert_close(weights.sum(dim=(-2, -1)), torch.ones(2, 4))
    assert not weights.requires_grad
    expected_weights = F.softmax(torch.tensor([0., 1., 2.]) / .5, dim=0)
    torch.testing.assert_close(weights[0, 0, 0], expected_weights)
    torch.testing.assert_close(value, (expected_weights * torch.tensor([0., 1., 2.])).sum())
    value.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0
    assert loss.projector.weight.grad is not None and loss.projector.weight.grad.abs().sum() > 0
    assert teacher.grad is None


def test_equal_spatial_distances_give_uniform_weights_in_each_frame():
    student = torch.tensor([1., 0.]).reshape(1, 1, 2, 1, 1).expand(2, 4, 2, 2, 3)
    teacher = torch.tensor([0., 1.]).reshape(1, 1, 2, 1, 1).expand_as(student)
    value, weights = identity_loss(2)(student, teacher, return_weights=True)
    torch.testing.assert_close(weights, torch.full((2, 4, 2, 3), 1 / 6))
    torch.testing.assert_close(value, torch.tensor(1.))


def test_spatial_weights_are_independent_between_samples_and_frames():
    torch.manual_seed(31)
    student, teacher = torch.randn(2, 4, 3, 2, 3), torch.randn(2, 4, 3, 2, 3)
    loss = identity_loss()
    _, weights = loss(student, teacher, return_weights=True)
    for batch in range(2):
        for frame in range(4):
            _, separate = loss(student[batch:batch + 1, frame:frame + 1],
                               teacher[batch:batch + 1, frame:frame + 1], return_weights=True)
            torch.testing.assert_close(weights[batch, frame], separate[0, 0])


def test_multiscale_loss_averages_stage_values_and_reaches_all_student_layers():
    torch.manual_seed(37)
    stages = ("early", "middle", "late")
    student_channels, teacher_channels = (3, 5, 7), (4, 6, 8)
    student = {
        stage: torch.randn(2, 4, channels, height, width, requires_grad=True)
        for stage, channels, (height, width) in zip(stages, student_channels, ((4, 6), (2, 3), (1, 2)))
    }
    teacher = {
        stage: torch.randn(2, 4, channels, 4, 4, requires_grad=True)
        for stage, channels in zip(stages, teacher_channels)
    }
    loss = MultiScaleSpatialLoss(student_channels, teacher_channels, temperature=.3, stage_weights=(1., 2., 3.))
    value, details = loss(student, teacher, return_details=True)
    expected = (details["early"] + 2 * details["middle"] + 3 * details["late"]) / 6
    torch.testing.assert_close(value, expected)
    value.backward()
    for stage in stages:
        assert student[stage].grad is not None and student[stage].grad.abs().sum() > 0
        assert teacher[stage].grad is None
        gradient = loss.layers[stage].projector.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_multiscale_loss_does_not_weight_stages_by_their_number_of_positions():
    student, teacher = {}, {}
    stages = ("early", "middle", "late")
    for stage, size in zip(stages, ((4, 6), (2, 3), (1, 2))):
        student[stage] = torch.tensor([1., 0.]).reshape(1, 1, 2, 1, 1).expand(1, 4, 2, *size)
        teacher[stage] = torch.tensor([0., 1.]).reshape(1, 1, 2, 1, 1).expand_as(student[stage])
    loss = MultiScaleSpatialLoss((2, 2, 2), (2, 2, 2))
    with torch.no_grad():
        for layer in loss.layers.values():
            layer.projector.weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
    value, details = loss(student, teacher, return_details=True)
    torch.testing.assert_close(value, torch.tensor(1.))
    assert all(torch.isclose(item, torch.tensor(1.)) for item in details.values())
