import pytest
import torch
from solar_kd.pointwise_objective import PointwiseDistillationLoss
from solar_kd.tri_distillation import MicroOT


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


def features(student, batch=3):
    channels = (3, 4, 5) if student else (7, 7, 7)
    layers = {stage: torch.randn(batch, 4, count, 2, 2, requires_grad=True)
              for stage, count in zip(("early", "middle", "late"), channels)}
    return dict(image=torch.randn(batch, 8, requires_grad=True),
                temporal=torch.randn(batch, 8, requires_grad=True),
                image_spatial_layers=layers,
                image_tokens=torch.randn(batch, 5 if student else 4, 8, requires_grad=True),
                ghi_tokens=torch.randn(batch, 1 if student else 4, 8, requires_grad=True))


def criterion(**kwargs):
    return PointwiseDistillationLoss(
        100., 10000., [42.], student_channels=(3, 4, 5),
        teacher_channels=(7, 7, 7), temporal_dim=8, **kwargs,
    )


def test_full_objective_weighted_space_original_head_ot_and_distribution_gradients():
    torch.manual_seed(12)
    objective = criterion()
    sf, tf = features(True), features(False)
    output = torch.randn(3, 1, requires_grad=True)
    teacher = torch.randn(3, 1, requires_grad=True)
    values = objective(output, torch.ones_like(output), teacher, sf, tf)
    expected = (values["true"] + values["raad"] + .05 * values["image_relation"]
                + .1 * values["image_spatial"] + .1 * values["head_matching"]
                + .1 * values["head_distribution"])
    torch.testing.assert_close(values["loss"], expected)
    torch.testing.assert_close(values["image_spatial"], torch.stack([
        values[f"spatial_{stage}"] for stage in ("early", "middle", "late")
    ]).mean())
    torch.testing.assert_close(values["head_matching"], (values["image_ot"] + values["ghi_ot"]) / 2)
    torch.testing.assert_close(values["head_distribution"], (
        values["image_distribution"] + values["ghi_distribution"]
    ) / 2)
    values["loss"].backward()
    assert output.grad.abs().sum() > 0
    for branch in ("image", "temporal", "image_tokens", "ghi_tokens"):
        assert sf[branch].grad is not None and sf[branch].grad.abs().sum() > 0
        assert tf[branch].grad is None
    for stage in ("early", "middle", "late"):
        assert sf["image_spatial_layers"][stage].grad.abs().sum() > 0
        assert tf["image_spatial_layers"][stage].grad is None
    assert teacher.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in objective.parameters())
    assert all(isinstance(module, MicroOT) for module in objective.micro.values())


def test_head_matching_retains_original_micro_ot_and_teacher_token_permutation():
    torch.manual_seed(7)
    objective = criterion()
    for name, channels in (("image", 5), ("ghi", 1)):
        student = torch.randn(2, channels, 8, requires_grad=True)
        teacher = torch.randn(2, 4, 8, requires_grad=True)
        original = MicroOT(8, 8, latent_tokens=3, epsilon=.1, iterations=20)
        original.load_state_dict(objective.micro[name].state_dict())
        actual = objective.micro[name](student, teacher)
        torch.testing.assert_close(actual, original(student, teacher))
        torch.testing.assert_close(actual, objective.micro[name](student, teacher[:, [2, 0, 3, 1]]))
        actual.backward()
        assert student.grad.abs().sum() > 0 and teacher.grad is None


def test_distribution_loss_reaches_both_aggregated_heads_independently_of_matching():
    torch.manual_seed(31)
    objective = criterion(image_relation_weight=0., spatial_weight=0., head_matching_weight=0.)
    sf = {key: torch.randn(3, 8, requires_grad=True) for key in ("image", "temporal")}
    tf = {key: torch.randn(3, 8, requires_grad=True) for key in ("image", "temporal")}
    output = torch.randn(3, 1, requires_grad=True)
    result = objective(output, torch.ones_like(output), torch.zeros_like(output), sf, tf)
    result["head_distribution"].backward()
    assert all(v.grad is not None and v.grad.abs().sum() > 0 for v in sf.values())
    assert all(v.grad is None for v in tf.values())
    assert all(result[key].item() == 0 for key in ("head_matching", "image_spatial", "image_relation"))


def test_missing_labels_do_not_create_output_gradients():
    objective = criterion(image_relation_weight=0., spatial_weight=0.,
                          head_matching_weight=0., head_distribution_weight=0.)
    output = torch.tensor([[3.], [5.]], requires_grad=True)
    teacher = torch.tensor([[1.], [2.]], requires_grad=True)
    values = objective(output, torch.tensor([[2.], [float("nan")]]), teacher, {}, {})
    assert torch.isfinite(values["loss"])
    values["loss"].backward()
    assert output.grad[0, 0] != 0 and output.grad[1, 0] == 0
    assert teacher.grad is None


def test_fusion_and_prediction_alignment_use_detached_teacher_targets():
    objective = criterion(image_relation_weight=0., spatial_weight=0.,
                          head_matching_weight=0., head_distribution_weight=0.,
                          output_weight=0., fusion_alignment_weight=1.,
                          prediction_alignment_weight=1.)
    fusion = torch.randn(3, 8, requires_grad=True)
    teacher_fusion = torch.randn(3, 8, requires_grad=True)
    prediction = torch.randn(3, 1, requires_grad=True)
    teacher = torch.randn(3, 1, requires_grad=True)
    result = objective(prediction, torch.ones_like(prediction), teacher,
                       {'fusion': fusion}, {'fusion': teacher_fusion})
    torch.testing.assert_close(result['fusion_alignment'], (fusion-teacher_fusion).square().mean())
    torch.testing.assert_close(result['prediction_alignment'], (prediction-teacher).square().mean()/10000.)
    torch.testing.assert_close(result['loss'], result['true'] + result['fusion_alignment']
                               + result['prediction_alignment'])
    result['loss'].backward()
    assert fusion.grad.abs().sum() > 0 and prediction.grad.abs().sum() > 0
    assert teacher_fusion.grad is None and teacher.grad is None
