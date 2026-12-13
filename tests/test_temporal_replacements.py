import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from solar_kd.temporal_replacements import (
    SmallTemporalTransformer, LMPTemporalEncoder, H60TransformerTeacher, H60LMPStudent,
    build_temporal_model,
)


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(2)


class TinyVision(nn.Module):
    num_features = 24

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 24))

    def forward(self, images):
        return self.layers(images)


def test_transformer_history_order_and_gradient():
    torch.manual_seed(3)
    encoder = SmallTemporalTransformer(3, history=4, d_model=16, output_dim=8,
                                      layers=2, heads=4, feedforward=32, dropout=0.).eval()
    x = torch.randn(3, 4, 3, requires_grad=True)
    result = encoder(x)
    assert result.shape == (3, 8)
    assert not torch.allclose(result, encoder(x.flip(1)))
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert encoder.encoder.layers[0].self_attn.in_proj_weight.grad.abs().sum() > 0
    assert not torch.equal(encoder.encoder.layers[0].self_attn.in_proj_weight,
                           encoder.encoder.layers[1].self_attn.in_proj_weight)
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 3, 3))


@pytest.mark.parametrize('channels', [1, 6])
def test_full_lmpnet_branches_train_and_handle_constant_history(channels):
    torch.manual_seed(9)
    encoder = LMPTemporalEncoder(channels, history=4, d_model=16, output_dim=8,
                                moving_avg=3, dropout=0.)
    x = torch.randn(3, 4, channels, requires_grad=True)
    output = encoder(x)
    assert output.shape == (3, 8)
    output.square().sum().backward()
    for layer in (encoder.lmpnet.linear_trend, encoder.lmpnet.manifold_expander,
                  encoder.lmpnet.manifold_compressor):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert torch.isfinite(encoder(torch.zeros_like(x))).all()


def test_teacher_two_transformer_branches_single_head_and_frozen_vision(monkeypatch):
    import solar_kd.models as original
    monkeypatch.setattr(original, '_load_dinov2_backbone', lambda *a, **k: TinyVision())
    model = H60TransformerTeacher(stack=4, fusion_dim=16, irradiance_dim=8,
                                  num_outputs=1, pretrained_backbone=False, vision_input_size=28,
                                  dropout=0., normalize_irradiance=True,
                                  irradiance_mean=100., irradiance_std=50., residual_prediction=True,
                                  transformer={'d_model':16,'heads':4,'layers':1,'feedforward':32,'dropout':0.})
    images, history = torch.rand(3, 4, 3, 32, 32), torch.rand(3, 4) * 300
    prediction, features = model(images, history)
    assert prediction.shape == (3, 1)
    torch.testing.assert_close(prediction, history[:, -1:])
    assert not any(isinstance(m, nn.LSTM) for m in model.modules())
    assert not hasattr(model, 'expert_gate') and 'expert_predictions' not in features
    nn.init.normal_(model.predictor[-1].weight, std=.01)
    model(images, history)[0].square().mean().backward()
    for branch in (model.image_temporal, model.temporal_encoder):
        assert sum(float(p.grad.abs().sum()) for p in branch.parameters() if p.grad is not None) > 0
    assert all(not p.requires_grad and p.grad is None for p in model.image_encoder.parameters())


def test_student_two_lmpnet_branches_checkpoint_and_single_head():
    settings = dict(model_type='h60_lmpnet', stack=4, fusion_dim=16, irradiance_dim=8,
                    num_outputs=1, pretrained_backbone=False, vision_backbone='mobilenet_v3_small',
                    fusion_type='concat', dropout=0., residual_prediction=True,
                    lmpnet={'d_model':16,'layers':1,'moving_avg':3,'dropout':0.})
    model = build_temporal_model(settings, 'student')
    assert isinstance(model, H60LMPStudent)
    assert not any(isinstance(m, nn.LSTM) for m in model.modules())
    images, history = torch.rand(3, 4, 3, 32, 32), torch.rand(3, 4) * 100
    initial = model(images, history)[0]
    torch.testing.assert_close(initial, history[:, -1:])
    nn.init.normal_(model.predictor[-1].weight, std=.01)
    prediction, features = model(images, history)
    assert features['fusion'].shape == (3, 32)
    prediction.square().mean().backward()
    for branch in (model.image_temporal, model.temporal_encoder):
        for module in (branch.lmpnet.linear_trend, branch.lmpnet.manifold_compressor):
            assert module.weight.grad.abs().sum() > 0
    replica = build_temporal_model(settings, 'student').eval()
    replica.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(images, history)[0], replica(images, history)[0])


def test_vendored_lmpnet_is_exact_pinned_source():
    root = Path(__file__).resolve().parents[1]
    original = json.loads((root/'src/solar_kd/vendor/source_audit.json').read_text())
    digest = hashlib.sha256((root/'src/solar_kd/vendor/dsd_lmpnet.py').read_bytes()).hexdigest()
    assert digest == original['source_sha256']['models/LMPNet.py']


def test_frozen_teacher_decoder_stays_in_eval_and_backpropagates_to_adapter():
    model = H60LMPStudent(stack=4, fusion_dim=16, num_outputs=1, fusion_type='concat',
                          freeze_teacher_decoder=True, residual_prediction=True,
                          lmpnet={'d_model':16,'layers':1,'moving_avg':3,'dropout':0.})
    before = {key: tensor.clone() for key, tensor in model.predictor.state_dict().items()}
    model.train()
    assert model.training and not model.predictor.training
    prediction, features = model(torch.rand(2, 4, 3, 32, 32), torch.rand(2, 4)*100)
    assert features['concat'].shape == (2, 32)
    assert features['fusion'].shape == (2, 16)
    prediction.square().mean().backward()
    assert model.fusion_projection.weight.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in model.predictor.parameters())
    for key, tensor in model.predictor.state_dict().items():
        torch.testing.assert_close(tensor, before[key], atol=0, rtol=0)


def test_training_config_is_single_horizon_and_exactly_30_epochs():
    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root/'configs/folsom_temporal_swap_h60.yaml').read_text())
    assert cfg['epochs'] == 30 and cfg['patience'] > cfg['epochs']
    assert cfg['early_stopping'] is False
    assert cfg['horizons_min'] == [60] and cfg['target_indices'] == [5]
