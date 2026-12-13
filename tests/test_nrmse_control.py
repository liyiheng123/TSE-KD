import pytest
import torch
from torch.nn import functional as F

from solar_kd.nrmse_control import NRMSEControlLoss
from solar_kd.tri_distillation_ablation import StructuralAblationLoss


def settings(**overrides):
    values = dict(point_scale=100., output_mse_scale=10000., reliability_scale=[10.],
                  image_cosine_weight=0., image_relation_weight=0., micro_weight=0.,
                  student_dim=8, teacher_dim=8)
    values.update(overrides)
    return values


@pytest.mark.parametrize('alpha,output', [(0.,0.), (.25,0.), (0.,1.), (.25,1.)])
def test_initializer_order_matches_historical_raad(alpha, output):
    torch.manual_seed(2026)
    StructuralAblationLoss(**settings())
    expected = torch.get_rng_state()
    torch.manual_seed(2026)
    criterion = NRMSEControlLoss(gt_mse_weight=alpha, **settings(output_weight=output))
    assert torch.equal(expected, torch.get_rng_state())
    assert all(not p.requires_grad for p in criterion.parameters())


def test_supervised_loss_and_gradient_do_not_depend_on_teacher():
    s = torch.tensor([[140.],[40.]], requires_grad=True)
    y = torch.tensor([[10.],[50.]])
    loss = NRMSEControlLoss(gt_mse_weight=.25, **settings(output_weight=0.))
    first = loss(s,y,torch.full_like(y, float('nan')),{}, {})
    second = loss(s,y,torch.full_like(y, 100000.),{}, {})
    expected = .75*F.huber_loss(s,y,delta=25.)/100. + .25*F.mse_loss(s,y)/10000.
    torch.testing.assert_close(first['loss'],expected)
    torch.testing.assert_close(first['loss'],second['loss'])
    torch.testing.assert_close(torch.autograd.grad(first['loss'],s,retain_graph=True)[0],
                               torch.autograd.grad(expected,s)[0])
    for key in ('raad','image_relation','image_cosine','micro','image_ot','ghi_ot'):
        assert first[key].item() == 0


def test_original_gate_objective_and_gradients_recovered_at_multiplier_one():
    s = torch.tensor([[140.],[40.]], requires_grad=True)
    t = torch.tensor([[100.],[50.]], requires_grad=True)
    y = torch.tensor([[10.],[50.]])
    old = StructuralAblationLoss(**settings())
    new = NRMSEControlLoss(gt_mse_weight=0., reliability_multiplier=1., **settings())
    a,b = old(s,y,t,{},{}),new(s,y,t,{},{})
    torch.testing.assert_close(a['loss'], b['loss'])
    torch.testing.assert_close(torch.autograd.grad(a['loss'],s,retain_graph=True)[0],
                               torch.autograd.grad(b['loss'],s,retain_graph=True)[0])
    b['loss'].backward()
    assert t.grad is None


def test_soft_gate_is_square_root_of_original_and_missing_labels_are_masked():
    s = torch.tensor([[30.],[60.],[10.]], requires_grad=True)
    y = torch.tensor([[10.],[50.],[float('nan')]])
    t = torch.tensor([[20.],[50.],[10000.]], requires_grad=True)
    loss = NRMSEControlLoss(gt_mse_weight=.25, **settings())
    old = StructuralAblationLoss(**settings())
    torch.testing.assert_close(loss.reliability(t[:2], y[:2]), old.reliability(t[:2],y[:2]).sqrt())
    result = loss(s,y,t,{},{})
    expected_gate = torch.exp(-(t[:2].detach()-y[:2]).abs()/20.)
    expected = ((s[:2]-t[:2].detach()).square()*expected_gate).mean()/10000.
    torch.testing.assert_close(result['raad'],expected)
    result['loss'].backward()
    assert torch.isfinite(s.grad).all() and s.grad[-1].item() == 0 and t.grad is None
