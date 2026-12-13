import pytest
import torch
from torch import nn

from solar_kd.tri_distillation import (
    cosine_transport, MicroOT, TriDistillationLoss, TemporalFeatureCapture,
)
from solar_kd.temporal_replacements import SmallTemporalTransformer, LMPTemporalEncoder


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


def test_transport_unequal_tokens_marginals_gradients_and_permutations():
    torch.manual_seed(8)
    x = torch.randn(2, 3, 16, requires_grad=True)
    y = torch.randn(2, 4, 16, requires_grad=True)
    value, plan = cosine_transport(x, y, iterations=100, return_plan=True)
    torch.testing.assert_close(plan.sum(dim=2), torch.full((2,3), 1/3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(plan.sum(dim=1), torch.full((2,4), 1/4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(value, cosine_transport(x[:,[2,0,1]], y[:,[3,1,0,2]], iterations=100))
    value.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert y.grad is None


def test_micro_ot_does_not_mix_samples():
    torch.manual_seed(3)
    projector = MicroOT(12,16,latent_tokens=3).eval()
    x,y = torch.randn(3,7,12),torch.randn(3,4,16)
    # Batch OT equals mean of separate sample OT; no batch Gram hidden here.
    batch = projector(x,y)
    singles = torch.stack([projector(a[None],b[None]) for a,b in zip(x,y)]).mean()
    torch.testing.assert_close(batch,singles)
    batch.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in projector.parameters())


def criterion(**kwargs):
    return TriDistillationLoss(100., 10000., [10.,100.], student_dim=8,teacher_dim=8,**kwargs)


def test_raad_monotone_sample_and_horizon_gate():
    loss = criterion()
    teacher = torch.tensor([[0.,0.],[10.,100.],[30.,300.]],requires_grad=True)
    gate = loss.reliability(teacher,torch.zeros_like(teacher))
    torch.testing.assert_close(gate[:,0],gate[:,1])
    assert (gate[:-1] > gate[1:]).all() and not gate.requires_grad
    torch.testing.assert_close(gate[1],torch.full((2,),torch.exp(torch.tensor(-1.)).item()))


def features(batch=3):
    return dict(image=torch.randn(batch,8,requires_grad=True),
                image_tokens=torch.randn(batch,5,8,requires_grad=True),
                ghi_tokens=torch.randn(batch,1,8,requires_grad=True))


def test_all_components_student_gradients_and_teacher_detach():
    torch.manual_seed(6)
    sf,tf = features(),features()
    output = torch.randn(3,2,requires_grad=True)
    teacher = torch.randn(3,2,requires_grad=True)
    result = criterion()(output,torch.ones_like(output),teacher,sf,tf)
    for term,key in [('image_cosine','image'),('image_relation','image'),
                     ('image_ot','image_tokens'),('ghi_ot','ghi_tokens')]:
        grad = torch.autograd.grad(result[term],sf[key],retain_graph=True)[0]
        assert grad.abs().sum() > 0
    result['loss'].backward()
    assert output.grad.abs().sum() > 0 and teacher.grad is None
    assert all(v.grad is None for v in tf.values())


def test_raad_and_supervision_mask_missing_targets():
    sf,tf = features(2),features(2)
    student = torch.tensor([[3.,7.],[5.,9.]],requires_grad=True)
    teacher = torch.tensor([[1.,4.],[2.,6.]],requires_grad=True)
    target = torch.tensor([[2.,float('nan')],[float('nan'),float('nan')]])
    result = criterion(image_cosine_weight=0.,image_relation_weight=0.,micro_weight=0.)(student,target,teacher,sf,tf)
    assert torch.isfinite(result['loss'])
    result['loss'].backward()
    assert student.grad[0,0] != 0 and student.grad[0,1] == 0 and (student.grad[1] == 0).all()
    assert teacher.grad is None


def test_affinity_only_disables_image_cosine():
    sf,tf = features(),features()
    output = torch.randn(3,2,requires_grad=True)
    result = criterion(image_cosine_weight=0.)(output,torch.ones_like(output),torch.zeros_like(output),sf,tf)
    assert result['image_cosine'].item() == 0
    image_gradient = torch.autograd.grad(result['image_relation'],sf['image'],retain_graph=True)[0]
    assert image_gradient.abs().sum() > 0


@pytest.mark.parametrize('role',['teacher','student'])
def test_capture_preserves_predictions_state_and_temporal_gradient(role):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            if role == 'teacher':
                self.image_temporal = SmallTemporalTransformer(3,4,8,d_model=8,heads=2,layers=1,feedforward=16,dropout=0.)
                self.temporal_encoder = SmallTemporalTransformer(1,4,8,d_model=8,heads=2,layers=1,feedforward=16,dropout=0.)
            else:
                self.image_temporal = LMPTemporalEncoder(3,4,8,d_model=8,dropout=0.)
                self.temporal_encoder = LMPTemporalEncoder(1,4,8,d_model=8,dropout=0.)

        def forward(self,image,ghi):
            a,b = self.image_temporal(image),self.temporal_encoder(ghi)
            return a+b,{'image':a,'temporal':b}

    model = Model().eval()
    image,ghi = torch.randn(2,4,3),torch.randn(2,4)
    expected = model(image,ghi)[0]
    keys = set(model.state_dict())
    capture = TemporalFeatureCapture(model,role)
    actual,feat = capture(image,ghi)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert keys == set(model.state_dict()) and 'ghi_tokens' in feat
    (feat['image_tokens'].square().sum()+feat['ghi_tokens'].square().sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.image_temporal.parameters())
    capture.close()
    assert not model.temporal_encoder._forward_hooks
