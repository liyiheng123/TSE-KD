import math

import pytest
import torch

from solar_kd.head_distribution import HeadDistributionLoss


def features(image, temporal=None):
    return {"image": image, "temporal": image.clone() if temporal is None else temporal}


def test_identical_128_dimensional_branch_distributions_have_zero_loss():
    generator = torch.Generator().manual_seed(2026)
    image = torch.randn(8, 128, generator=generator)
    ghi = torch.randn(8, 128, generator=generator)
    branch_features = features(image, ghi)
    value, details = HeadDistributionLoss()(branch_features, branch_features, return_details=True)
    torch.testing.assert_close(value, torch.tensor(0.))
    assert set(details) == {"image", "ghi"}
    assert all(item.item() == 0 for item in details.values())


def test_teacher_sample_permutation_does_not_change_distribution_loss():
    generator = torch.Generator().manual_seed(7)
    student = features(torch.randn(9, 128, generator=generator),
                       torch.randn(9, 128, generator=generator))
    teacher = features(torch.randn(9, 128, generator=generator),
                       torch.randn(9, 128, generator=generator))
    permutation = torch.tensor([8, 2, 7, 0, 4, 5, 1, 6, 3])
    permuted = {key: value[permutation] for key, value in teacher.items()}
    objective = HeadDistributionLoss()
    torch.testing.assert_close(objective(student, teacher), objective(student, permuted),
                               rtol=1e-5, atol=2e-7)


def test_distinct_distributions_use_the_specified_biased_rbf_mmd():
    student = features(torch.tensor([[1., 0.], [1., 0.]]))
    teacher = features(torch.tensor([[-1., 0.], [-1., 0.]]))
    value = HeadDistributionLoss()(student, teacher)
    expected = 2 * (1 - math.exp(-2))
    torch.testing.assert_close(value, torch.tensor(expected))
    assert value > 0


def test_only_student_features_receive_gradients():
    student = features(torch.tensor([[1., .5], [.2, 1.]], requires_grad=True),
                       torch.tensor([[.7, .1], [.3, .8]], requires_grad=True))
    teacher = features(torch.tensor([[-.5, 1.], [1., -.7]], requires_grad=True),
                       torch.tensor([[.1, -.6], [-.5, .2]], requires_grad=True))
    HeadDistributionLoss()(student, teacher).backward()
    for tensor in student.values():
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
    assert all(tensor.grad is None for tensor in teacher.values())


def test_batch_one_and_equal_branch_weights():
    student = features(torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]]))
    teacher = features(torch.tensor([[1., 0.]]), torch.tensor([[0., -1.]]))
    value, details = HeadDistributionLoss()(student, teacher, return_details=True)
    torch.testing.assert_close(details["image"], torch.tensor(0.))
    torch.testing.assert_close(details["ghi"], torch.tensor(2 * (1 - math.exp(-2))))
    torch.testing.assert_close(value, (details["image"] + details["ghi"]) / 2)


def test_positive_feature_rescaling_is_removed_by_per_sample_normalization():
    values = torch.tensor([[1., 2., 3.], [3., -2., 1.]])
    value = HeadDistributionLoss()(features(values), features(values * torch.tensor([[2.], [5.]])))
    torch.testing.assert_close(value, torch.tensor(0.), atol=2e-7, rtol=0)


def test_loss_remains_fp32_under_cpu_autocast_with_bfloat16_inputs():
    student = features(torch.tensor([[1., .5], [.3, 1.]], dtype=torch.bfloat16))
    teacher = features(torch.tensor([[-1., .5], [.7, -.1]], dtype=torch.bfloat16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value = HeadDistributionLoss()(student, teacher)
    assert value.dtype == torch.float32
    assert torch.isfinite(value)


@pytest.mark.parametrize("bandwidth", [0., -1., float("nan"), float("inf")])
def test_invalid_kernel_bandwidth_is_rejected(bandwidth):
    with pytest.raises(ValueError, match="bandwidth"):
        HeadDistributionLoss(bandwidth)
