import pytest
import torch

from solar_kd.tri_distillation import TriDistillationLoss
from solar_kd.tri_distillation_ablation import StructuralAblationLoss


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


def settings(**kwargs):
    return dict(point_scale=100.,output_mse_scale=10000.,reliability_scale=[10.],
                image_cosine_weight=0.,student_dim=8,teacher_dim=8,**kwargs)


def inputs():
    sf = dict(image=torch.randn(3,8,requires_grad=True),
              image_tokens=torch.randn(3,7,8,requires_grad=True),
              ghi_tokens=torch.randn(3,1,8,requires_grad=True))
    tf = {k:torch.randn(3,4 if k.endswith('tokens') else 8,8,requires_grad=True)
          if k.endswith('tokens') else torch.randn(3,8,requires_grad=True) for k in sf}
    return torch.randn(3,1,requires_grad=True),torch.ones(3,1),torch.randn(3,1,requires_grad=True),sf,tf


def test_full_objective_equivalence():
    torch.manual_seed(12)
    original=TriDistillationLoss(**settings())
    ablated=StructuralAblationLoss(**settings())
    ablated.load_state_dict(original.state_dict())
    args=inputs()
    a,b=original(*args),ablated(*args)
    assert set(a)==set(b)
    for key in a:
        torch.testing.assert_close(a[key],b[key],atol=1e-7,rtol=1e-7)
    parameters=[args[0],*args[3].values()]
    ga=torch.autograd.grad(a['loss'],parameters,retain_graph=True)
    gb=torch.autograd.grad(b['loss'],parameters)
    for first,second in zip(ga,gb):
        torch.testing.assert_close(first,second,atol=1e-7,rtol=1e-7)


@pytest.mark.parametrize('weights',[(0.,.1),(.05,0.),(0.,0.)])
def test_constructor_random_draws_match_full(weights):
    torch.manual_seed(22)
    original=TriDistillationLoss(**settings())
    expected=torch.get_rng_state()
    torch.manual_seed(22)
    ablated=StructuralAblationLoss(**settings(image_relation_weight=weights[0],micro_weight=weights[1]))
    assert torch.equal(torch.get_rng_state(),expected)
    assert all(torch.equal(v,ablated.state_dict()[k]) for k,v in original.state_dict().items())


def test_no_image_affinity_does_not_read_image_feature():
    model=StructuralAblationLoss(**settings(image_relation_weight=0.))
    student,target,teacher,sf,tf=inputs()
    del sf['image'],tf['image']
    out=model(student,target,teacher,sf,tf)
    assert out['image_relation'].item()==out['image_cosine'].item()==0
    out['loss'].backward()
    assert all(v.grad is not None and v.grad.abs().sum()>0 for v in sf.values())
    assert all(p.grad is not None for p in model.micro.parameters())
    assert teacher.grad is None and all(v.grad is None for v in tf.values())


def test_no_micro_ot_does_not_read_tokens_or_update_projectors():
    model=StructuralAblationLoss(**settings(micro_weight=0.))
    student,target,teacher,sf,tf=inputs()
    sf,tf={'image':sf['image']},{'image':tf['image']}
    out=model(student,target,teacher,sf,tf)
    assert out['image_ot'].item()==out['ghi_ot'].item()==out['micro'].item()==0
    out['loss'].backward()
    assert sf['image'].grad.abs().sum()>0
    assert all(not p.requires_grad and p.grad is None for p in model.micro.parameters())
    assert student.grad.abs().sum()>0 and teacher.grad is None and tf['image'].grad is None


def test_raad_only_needs_no_features_and_keeps_gt_supervision():
    model=StructuralAblationLoss(**settings(image_relation_weight=0.,micro_weight=0.))
    student=torch.tensor([[3.],[8.]],requires_grad=True)
    teacher=torch.tensor([[1.],[4.]],requires_grad=True)
    target=torch.tensor([[2.],[6.]])
    result=model(student,target,teacher,{}, {})
    torch.testing.assert_close(result['loss'],result['true']+result['raad'])
    assert result['true']>0 and result['raad']>0
    assert all(result[key].item()==0 for key in ('image_cosine','image_relation','micro','image_ot','ghi_ot'))
    result['loss'].backward()
    assert student.grad.abs().sum()>0 and teacher.grad is None
    assert all(not p.requires_grad and p.grad is None for p in model.micro.parameters())
