"""Exercise the runner's real-data update/checkpoint/inference path on CPU."""

import importlib.util
from pathlib import Path
import random

import h5py
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pointwise_runner", ROOT / "scripts/train_pointwise_kd.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_new_config_uses_migrated_paths_and_new_spatial_head_protocol():
    cfg = runner.load_config()
    assert cfg["teacher_checkpoint"].startswith(str(ROOT))
    assert cfg["teacher_model"]["pretrained_path"].startswith(str(ROOT))
    assert cfg["method"] == runner.METHOD
    assert cfg["output_mse_scale"] == pytest.approx(27698.021982998886)
    assert cfg["reliability_scale"] == pytest.approx([42.92766138890406])
    assert cfg["spatial_weight"] == .1
    assert cfg["head_matching_weight"] == .1
    assert cfg["head_distribution_weight"] == .1
    assert tuple(cfg["student_channels"]) == (24, 48, 576)
    assert tuple(cfg["teacher_channels"]) == (384, 384, 384)
    assert cfg["spatial_temperature"] == .1 and cfg["distribution_bandwidth"] == 1.
    assert not {"pointwise_weight", "history", "temporal_alignment"} & cfg.keys()


@pytest.mark.parametrize('config_name', ('folsom_fpn_no_raad_x10_h60.yaml',
                                         'folsom_fpn_grid4_no_raad_x10_h60_e20.yaml'))
def test_fpn_forecast_and_single_spatial_loss_reach_all_three_stages(config_name):
    cfg = runner.load_config(ROOT / 'configs' / config_name)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    student = runner.build_student(cfg, 'cpu', initialize=False).train()
    objective = runner.make_objective(cfg, 'cpu')
    assert cfg['method'] == runner.FPN_METHOD and cfg['output_weight'] == 0
    # The residual readout is zero at initialization. Exercise an active readout.
    nn.init.normal_(student.predictor[-1].weight, std=.01)
    history = torch.rand(2, 4) * 900
    capture = runner.SpatialFeatureCapture(student, 'student')
    inputs = []
    tap = student.image_fpn.register_forward_pre_hook(lambda _, tensors: inputs.extend(tensors))
    try:
        prediction, features = capture(torch.rand(2, 4, 3, 96, 96), history)
    finally:
        tap.remove()
        capture.close()
    assert 'image_spatial_layers' not in features
    fused = features['image_spatial']
    assert fused.shape == (2, 4, 128, 12, 12)
    layer1, layer2, layer3 = inputs
    aligned = torch.cat((layer1, F.interpolate(layer2, (12, 12), mode='bilinear', align_corners=False),
                         F.interpolate(layer3, (12, 12), mode='bilinear', align_corners=False)), dim=1)
    torch.testing.assert_close(fused.flatten(0, 1), student.image_fpn.fuse(aligned))
    for vector in features['fusion'].chunk(2, dim=-1):
        torch.testing.assert_close(vector.amin(dim=-1), -torch.ones(2))
        torch.testing.assert_close(vector.amax(dim=-1), torch.ones(2))
    constant = torch.ones(2, 128, requires_grad=True)
    normalized = student.concat_norm(constant)
    assert normalized.eq(0).all() and torch.isfinite(torch.autograd.grad(normalized.sum(), constant)[0]).all()
    teacher_map = torch.randn(2, 4, 384, 8, 8, requires_grad=True)
    teacher_features = dict(image_spatial=teacher_map, image=torch.randn(2, 128),
                            temporal=torch.randn(2, 128), image_tokens=torch.randn(2, 4, 128),
                            ghi_tokens=torch.randn(2, 4, 128))
    values = objective(prediction, history[:, :1], history[:, -1:], features, teacher_features)
    assert not {'spatial_early', 'spatial_middle', 'spatial_late'} & values.keys()
    torch.testing.assert_close(values['image_spatial'], objective.spatial(fused, teacher_map))
    for value in (prediction.sum(), values['image_spatial']):
        weight_grad, = torch.autograd.grad(value, student.image_fpn.fuse.weight, retain_graph=True)
        for part in weight_grad.split((24, 48, 576), dim=1):
            assert torch.isfinite(part).all() and part.abs().sum() > 0
    if cfg['student_model'].get('fpn_pool_size') == 4:
        assert cfg['epochs'] == 20
        projection = student.image_pool[-1]
        assert projection.in_features == 2048 and projection.out_features == 128
        gradient, = torch.autograd.grad(prediction.sum(), projection.weight, retain_graph=True)
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        with torch.no_grad():
            frames = fused.flatten(0, 1)
            assert not torch.allclose(student.image_pool(frames),
                                      student.image_pool(frames.flip(-1)))
    assert torch.autograd.grad(values['image_spatial'], teacher_map, allow_unused=True) == (None,)


def test_gpu_selection_refuses_busy_cards(monkeypatch):
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "0, 15000, 0\n3, 15, 0\n4, 15, 50\n")
    assert runner.select_idle_gpu() == 3
    assert runner.select_idle_gpu(3) == 3
    with pytest.raises(RuntimeError, match="not idle"):
        runner.select_idle_gpu(0)
    with pytest.raises(RuntimeError, match="not idle"):
        runner.select_idle_gpu(4)


def test_h30_frozen_decoder_config_uses_h30_teacher_labels_and_scales():
    cfg = runner.load_config(ROOT / 'configs/folsom_fpn_grid4_frozen_decoder_h30_e20.yaml')
    assert cfg['horizons_min'] == [30] and cfg['target_indices'] == [2]
    assert cfg['method'] == 'fpn_frozen_teacher_decoder_h30'
    assert 'T_TRANSFORMER_H30' in cfg['teacher_checkpoint']
    assert cfg['teacher_sha256'] == '5bea630be999e917380ab008f3ca48220ad26883941423f699f162abdb730a3f'
    assert cfg['point_scale'] == pytest.approx(1782.1744479529355)
    assert cfg['output_mse_scale'] == pytest.approx(14708.783126926368)
    assert cfg['epochs'] == 20 and cfg['student_model']['freeze_teacher_decoder']


@pytest.mark.parametrize('horizon,target', [(30, 2), (120, None), (240, None)])
def test_horizon_checkpoint_roundtrip_rejects_h60_target(tmp_path, horizon, target):
    cfg = dict(head_lr=.001, backbone_lr=.0001, weight_decay=0., warmup_epochs=0,
               eta_min=.000001, epochs=20, horizons_min=[horizon], target_indices=[target],
               method=f'fpn_frozen_teacher_decoder_h{horizon}')
    model, objective = nn.Linear(3, 2), nn.Linear(2, 1)
    optimizer, scheduler = runner.optimizer_for(cfg, model, objective)
    path = tmp_path / 'last.pt'
    runner.save_checkpoint(path, cfg, model, objective, optimizer, scheduler, 0, 0, 2., [])
    saved = runner.restore_checkpoint(path, model, objective, method=cfg['method'], horizons_min=[horizon])
    assert saved['horizons_min'] == [horizon] and saved['target_indices'] == [target]
    with pytest.raises(ValueError, match='horizon'):
        runner.restore_checkpoint(path, model, method=cfg['method'], horizons_min=[60])


def test_output_does_not_escape_project_or_overwrite_historical_runs():
    with pytest.raises(ValueError, match="inside this project"):
        runner.output_directory(ROOT.parent / "outside")
    with pytest.raises(ValueError, match="historical experiment"):
        runner.output_directory(ROOT / "paper_experiments/batch_diversity_h60/kd_shuffle")
    with pytest.raises(ValueError, match="source or weight"):
        runner.output_directory(ROOT / "src/new_outputs")


def test_checkpoint_restores_optimizer_and_all_cpu_rng_states(tmp_path):
    cfg = dict(head_lr=.001, backbone_lr=.0001, weight_decay=0., warmup_epochs=0,
               eta_min=.000001, epochs=2)
    model, objective = nn.Linear(3, 2), nn.Linear(2, 1)
    optimizer, scheduler = runner.optimizer_for(cfg, model, objective)
    objective(model(torch.ones(2, 3))).square().mean().backward()
    optimizer.step()
    random.seed(12)
    np.random.seed(12)
    torch.manual_seed(12)
    np.random.normal()  # Preserve NumPy's populated Gaussian cache, too.
    path = tmp_path / "last.pt"
    runner.save_checkpoint(path, cfg, model, objective, optimizer, scheduler, 1, 7, 2., [])
    expected = random.random(), np.random.normal(size=4), torch.rand(4)
    clone, projection = nn.Linear(3, 2), nn.Linear(2, 1)
    optimizer2, scheduler2 = runner.optimizer_for(cfg, clone, projection)
    saved = runner.restore_checkpoint(path, clone, projection, optimizer2, scheduler2, restore_rng=True)
    assert saved["global_step"] == 7 and saved["epoch"] == 1
    assert runner.fingerprint(model) == runner.fingerprint(clone)
    assert runner.fingerprint(objective) == runner.fingerprint(projection)
    assert len(optimizer2.state) == len(optimizer.state) > 0
    assert random.random() == expected[0]
    np.testing.assert_array_equal(np.random.normal(size=4), expected[1])
    torch.testing.assert_close(torch.rand(4), expected[2], atol=0, rtol=0)


class TinyForecast(nn.Module):
    """Cheap spatial/temporal network, with the real objective's dimensions."""
    def __init__(self, teacher=False):
        super().__init__()
        self.teacher = teacher
        channels = (384, 384, 384) if teacher else (24, 48, 576)
        self.image_encoder = nn.ModuleDict({
            stage: nn.Conv2d(3, width, 1)
            for stage, width in zip(("early", "middle", "late"), channels)
        })
        self.image_temporal = nn.Linear(384 if teacher else 4, 128)
        self.temporal_encoder = nn.Linear(1 if teacher else 4, 128)
        self.predictor = nn.Linear(256, 1)
        self.calls = 0

    def forward(self, images, history):
        self.calls += 1
        batch, frames = images.shape[:2]
        layers = {}
        for stage, module in self.image_encoder.items():
            spatial = F.avg_pool2d(module(images.flatten(0, 1)), 4)
            layers[stage] = spatial.reshape(batch, frames, *spatial.shape[1:])
        sequence = layers["late"].mean(dim=(3, 4))
        image_tokens = self.image_temporal(sequence if self.teacher else sequence.transpose(1, 2))
        image = image_tokens.mean(dim=1)
        tokens = self.temporal_encoder(history.unsqueeze(-1)) if self.teacher else self.temporal_encoder(history).unsqueeze(1)
        temporal = tokens.mean(dim=1)
        prediction = history[:, -1:] + self.predictor(torch.cat((image, temporal), dim=-1))
        return prediction, dict(image=image, temporal=temporal, image_tokens=image_tokens,
                                image_spatial=layers["late"], image_spatial_layers=layers,
                                ghi_tokens=tokens)


def tiny_config(tmp_path):
    path = tmp_path / "inputs.h5"
    generator = np.random.default_rng(3)
    splits = {}
    with h5py.File(path, "w") as handle:
        for split, size in (("train", 8), ("val", 4)):
            group = handle.create_group(split)
            group["image_log"] = generator.integers(0, 256, (size, 4, 8, 8, 3), dtype=np.uint8)
            group["irradiance_log"] = generator.uniform(100., 500., (size, 4)).astype(np.float32)
            group["irradiance_pred"] = generator.uniform(100., 500., (size, 6)).astype(np.float32)
            splits[split] = {"indices": list(range(size))}
    return dict(
        dataset=str(path), local_mirror=str(path), splits=splits,
        horizons_min=[60], target_indices=[5], seed=2026, batch_size=4, workers=0,
        head_lr=.0002, backbone_lr=.00001, weight_decay=.0001, warmup_epochs=1,
        eta_min=.000001, epochs=2, gradient_clip=1., train_bf16=False,
        point_scale=100., output_mse_scale=10000., reliability_scale=[50.],
        huber_delta_Wm2=25., output_weight=1., image_relation_weight=.05,
        spatial_weight=.1, head_matching_weight=.1, head_distribution_weight=.1,
        student_channels=(24, 48, 576), teacher_channels=(384, 384, 384),
        spatial_temperature=.1, spatial_stage_weights=(1., 1., 1.), temporal_dim=128,
        latent_tokens=3, sinkhorn_epsilon=.1, sinkhorn_iterations=20,
        distribution_bandwidth=1.,
    )


def test_smoke_updates_real_h5_inputs_freezes_teacher_and_infers_student_only(tmp_path, monkeypatch):
    cfg = tiny_config(tmp_path)
    teacher = TinyForecast(teacher=True).eval().requires_grad_(False)
    students, closed = [], []

    def student_factory(cfg, device, initialize=True):
        model = TinyForecast().to(device)
        students.append(model)
        return model

    class Capture:
        def __init__(self, model, role):
            self.model, self.role = model, role

        def __call__(self, images, history):
            return self.model(images, history)

        def close(self):
            closed.append(self.role)

    monkeypatch.setattr(runner, "build_teacher", lambda cfg, device: teacher)
    monkeypatch.setattr(runner, "build_student", student_factory)
    monkeypatch.setattr(runner, "SpatialFeatureCapture", Capture)
    summary = runner.smoke(cfg, tmp_path, torch.device("cpu"), steps=2)
    assert summary["passed"] and summary["checkpoint_roundtrip"]
    assert summary["student_only_inference"]
    assert summary["spatial_layers"] == ["early", "middle", "late"]
    assert "Micro-OT" in summary["temporal_heads"]
    assert "RBF MMD" in summary["temporal_heads"]
    assert teacher.calls == 2  # No teacher forward during either validation pass.
    assert teacher.training is False
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert set(closed) == {"teacher", "student"}
    assert all(value > 0 for record in summary["gradient_norms"] for value in record.values())
    assert students[0].calls == 3 and students[1].calls == 1
    assert (tmp_path / "smoke_checkpoint.pt").is_file()
    assert (tmp_path / "smoke.json").is_file()
