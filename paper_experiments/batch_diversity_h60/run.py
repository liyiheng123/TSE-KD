#!/usr/bin/env python3
"""Paired Huber/full-KD by block/sample batching; four independent GPU jobs."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

# Set before importing torch or initializing CUDA, including launcher children.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / 'configs/folsom_batch_diversity_h60.yaml'
TEMPLATE = HERE.parent / 'nrmse_control_h60/run.py'
spec = importlib.util.spec_from_file_location('batch_diversity_template', TEMPLATE)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from solar_kd.batch_diversity import make_batch_diversity_sampler
from solar_kd.nrmse_control import NRMSEControlLoss
from solar_kd.tri_distillation import TemporalFeatureCapture
from solar_kd.tri_distillation_ablation import StructuralAblationLoss

ab, tri = runner.ab, runner.tri
sha, now, save_json, write_csv = runner.sha, runner.now, runner.save_json, runner.write_csv
GROUPS = ('sup_block', 'kd_block', 'sup_shuffle', 'kd_shuffle')
ORIGINAL_SOURCES = list(runner.sources())
ORIGINAL_LOADER = tri.base.loader
ORIGINAL_SEED = tri.seed_everything


def sources():
    return list(dict.fromkeys([Path(__file__), CONFIG, ROOT/'src/solar_kd/batch_diversity.py',
                              *ORIGINAL_SOURCES]))


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT))+sha(p) for p in sources()).encode()).hexdigest()


def directory(cfg):
    return HERE/cfg['group']/'runs'/f"S_{cfg['group'].upper()}_H60_seed{cfg['seed']}"


def seed_everything(cfg):
    ORIGINAL_SEED(cfg)
    assert cfg['deterministic_algorithms']
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == cfg['cublas_workspace_config']
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True


def objective(cfg, metadata, device):
    settings = dict(point_scale=cfg['point_scale'], output_mse_scale=metadata['output_mse_scale'],
        reliability_scale=metadata['reliability_scale'], huber_delta=cfg['huber_delta_Wm2'],
        output_weight=cfg['output_weight'], image_cosine_weight=0.,
        image_relation_weight=cfg['image_relation_weight'], micro_weight=cfg['micro_weight'],
        gamma=cfg['gamma'], latent_tokens=cfg['latent_tokens'],
        epsilon=cfg['sinkhorn_epsilon'], iterations=cfg['sinkhorn_iterations'])
    if cfg['output_weight']:
        return StructuralAblationLoss(**settings).to(device)
    return NRMSEControlLoss(**settings, gt_mse_weight=0., reliability_multiplier=1.).to(device)


def train_order(cfg, epoch, mode=None):
    return list(make_batch_diversity_sampler(range(len(cfg['splits']['train']['indices'])),
        mode=mode or cfg['sampling'], batch_size=cfg['batch_size'], block_size=512,
        seed=cfg['seed'] + epoch*1009))


def digest_order(values):
    return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()


def loader(cfg, split, epoch=0):
    if split != 'train':
        return ORIGINAL_LOADER(cfg, split, epoch)
    dataset = tri.base.Dataset60(cfg, split)
    seed = cfg['seed'] + epoch*1009
    sampler = make_batch_diversity_sampler(dataset, mode=cfg['sampling'],
        batch_size=cfg['batch_size'], block_size=512, seed=seed)
    return DataLoader(dataset, batch_size=cfg['batch_size'], sampler=sampler, shuffle=False,
        num_workers=cfg['workers'], pin_memory=True, drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        **({'prefetch_factor': 2} if cfg['workers'] else {}))


def prepare(group):
    folder = HERE/group
    if (folder/'protocol.json').exists():
        cfg = json.loads((folder/'protocol.json').read_text())
        assert cfg['code_sha256'] == code_hash(), 'frozen experiment source changed'
        return cfg
    options = yaml.safe_load(CONFIG.read_text())
    reference_path = ROOT/options.pop('source_protocol')
    reference = json.loads(reference_path.read_text())
    cfg = copy.deepcopy(reference)
    cfg.update(options.pop('groups')[group])
    cfg.update(options)
    cfg.update(group=group, created=now(), code_sha256=code_hash(),
        source_protocol=str(reference_path), source_protocol_sha256=sha(reference_path),
        prediction_kd=bool(cfg['output_weight']), confidence_weighting=bool(cfg['output_weight']),
        image_structure='normalized post-temporal image Affinity' if cfg['output_weight'] else 'disabled',
        temporal_alignment='original 3-to-4 cosine Micro-OT in both branches' if cfg['output_weight'] else 'disabled',
        output_alignment='original RAAD: exp(-abs(T-y)/train_teacher_MAE), no floor or renormalization' if cfg['output_weight'] else 'disabled',
        loss='Huber25/train_persistence_Huber + output_weight*RAAD + image_relation_weight*Affinity + micro_weight*(image_OT+GHI_OT)/2',
        sampling_policy='Only permute the historical consumed prefix; retain the same dropped tail. History frames inside each sample retain their chronological order.',
        comparison_policy='2x2 Huber/full original KD by block/sample order; four new deterministic runs, no change to KD strength or GT loss.',
        test_policy='Test once per independently validation-selected checkpoint; never choose checkpoints or hyperparameters by test.',
        initialization_control='Same historical two-projector constructors before student; unused projectors frozen in supervision groups.',
        reproducibility_scope='Strict deterministic algorithms, cudnn deterministic, CUBLAS workspace. Short GPU repeatability checked; no claim of identical historical full training or multi-seed evidence.',
        effective_reliability_scale_Wm2=[], trainable_alignment_parameters=0)
    assert cfg['seed'] == 2026 and cfg['epochs'] == 30 and cfg['max_gpus'] == 4
    assert cfg['student_initialization_mode'] == 'visual-only' and cfg['inherited_student_selected_updates'] == 0
    assert sha(cfg['teacher_checkpoint']) == cfg['teacher_sha256']
    assert sha(cfg['student_checkpoint']) == cfg['student_sha256']
    payload = ab.read_cache(cfg)
    seed_everything(cfg)
    criterion = objective(cfg, payload['metadata'], torch.device('cpu'))
    student = ab.model_for(cfg, 'student')
    cfg['effective_reliability_scale_Wm2'] = payload['metadata']['reliability_scale']
    cfg['trainable_alignment_parameters'] = sum(p.numel() for p in criterion.parameters() if p.requires_grad)
    coverage = []
    raw_indices = np.asarray(cfg['splits']['train']['indices'])
    used = len(raw_indices)//cfg['batch_size']*cfg['batch_size']
    for epoch in range(1, cfg['epochs']+1):
        original = train_order(cfg, epoch, 'block')
        actual = train_order(cfg, epoch)
        np.testing.assert_array_equal(np.sort(actual[:used]), np.sort(original[:used]))
        assert actual[used:] == original[used:]
        coverage.append(dict(epoch=epoch, samples_used=used, steps=used//cfg['batch_size'],
            order_sha256=digest_order(actual), consumed_set_sha256=digest_order(sorted(actual[:used])),
            dropped_h5_indices=raw_indices[actual[used:]].tolist(),
            matches_historical_consumed_set=True))
    save_json(folder/'sampling_audit.json', dict(passed=True, sampling=cfg['sampling'], epochs=coverage))
    cfg['sampling_audit_sha256'] = sha(folder/'sampling_audit.json')
    save_json(folder/'initialization_audit.json', dict(passed=True,
        initial_state_sha256=ab.fingerprint(student),
        post_initialization_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        exact_match_to_historical_KD_and_matched_Huber=True,
        inherited_forecast_updates=0, trainable_alignment_parameters=cfg['trainable_alignment_parameters']))
    save_json(folder/'protocol.json', cfg)
    for path in sources():
        dest = folder/'code_snapshot'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    print(f'PREPARED {group}: sampling={cfg["sampling"]} KD={bool(cfg["output_weight"])} strict_deterministic=True', flush=True)
    return cfg


def smoke(cfg, device):
    """Two full-size real batches, run twice from scratch on this GPU."""
    payload = ab.read_cache(cfg)
    batches = loader(cfg, 'train', 1)
    iterator = iter(batches)
    cpu_batches = [next(iterator), next(iterator)]
    del iterator
    batches.dataset.close()
    expected_order = train_order(cfg, 1)[:2*cfg['batch_size']]
    np.testing.assert_array_equal(torch.cat([batch[-1] for batch in cpu_batches]).numpy(),
        np.asarray(cfg['splits']['train']['indices'])[expected_order])
    lookup = torch.full((int(payload['indices'].max())+1,), -1, dtype=torch.int64)
    lookup[payload['indices']] = torch.arange(len(payload['indices']))
    states, losses_record = [], []
    for repeat in range(2):
        seed_everything(cfg)
        criterion = objective(cfg, payload['metadata'], device)
        model = ab.model_for(cfg, 'student').to(device)
        capture = TemporalFeatureCapture(model, 'student')
        optimizer, scheduler = tri.optimizer_for(cfg, model, criterion)
        model.train()
        record = []
        for batch in cpu_batches:
            images, history, target, indices = tri.base.move(batch, device)
            rows = lookup[indices]
            assert (rows >= 0).all()
            teacher = payload['prediction'][rows].to(device)
            tf = {key:payload[key][rows].to(device) for key in tri.KEYS}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train_bf16']):
                prediction, sf = capture(images, history)
            values = criterion(prediction, target, teacher, sf, tf)
            expected = (values['true'] + cfg['output_weight']*values['raad']
                + cfg['image_relation_weight']*values['image_relation'] + cfg['micro_weight']*values['micro'])
            torch.testing.assert_close(values['loss'], expected)
            values['loss'].backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if not cfg['output_weight']:
                assert all(values[k].item() == 0 for k in ('raad','image_relation','micro','image_ot','ghi_ot'))
                assert all(p.grad is None and not p.requires_grad for p in criterion.parameters())
            else:
                assert all(p.grad is not None for p in criterion.micro.parameters())
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *criterion.parameters()],
                cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            record.append({k:float(v.detach()) for k,v in values.items()})
        states.append((ab.fingerprint(model), ab.fingerprint(criterion)))
        losses_record.append(record)
        if repeat == 0:
            path = HERE/cfg['group']/'smoke_checkpoint.pt'
            tri.checkpoint(path, cfg, model, criterion, optimizer, scheduler, 1, 2, 1., [])
            saved = tri.load(path)
            replica = ab.original_model_for(cfg, 'student', initialize=False)
            replica.load_state_dict(saved['model_state_dict'], strict=True)
            assert ab.fingerprint(replica) == states[-1][0]
            criterion.load_state_dict(saved['aligner_state_dict'], strict=True)
            path.unlink()
            del replica, saved
        capture.close()
        del capture, model, criterion, optimizer, scheduler, prediction, sf, values, expected
    assert states[0] == states[1], 'short GPU repeat changed model/aligner parameters or buffers'
    assert losses_record[0] == losses_record[1]
    save_json(HERE/cfg['group']/'smoke.json', dict(passed=True, formal_result=False,
        two_steps_repeated_bit_exact=True, batch_size=cfg['batch_size'], full_checkpoint_roundtrip=True,
        student_and_aligner_state_sha256=states[0], actual_sampler_indices_verified=True,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(device),
        losses=losses_record[0], time=now()))
    print(f'SMOKE {cfg["group"]} passed: repeated 2 full-batch updates bit-exact', flush=True)


def benchmark_loading(cfg, count=8):
    rows = []
    for mode in ('block','sample'):
        setting = dict(cfg, sampling=mode)
        batches = loader(setting, 'train', 1)
        begin = time.monotonic()
        iterator = iter(batches)
        n = 0
        for _ in range(count):
            batch = next(iterator)
            n += len(batch[-1])
        elapsed = time.monotonic()-begin
        del iterator
        batches.dataset.close()
        rows.append(dict(mode=mode, source=str(batches.dataset.path), batches=count, samples=n, seconds=elapsed,
            samples_per_second=n/elapsed))
    save_json(HERE/'loading_benchmark.json', dict(formal_training=False,
        source=rows[0]['source'], includes_worker_startup=True, measurements=rows, time=now()))
    return rows


def collect():
    rows, predictions = [], {}
    for group in GROUPS:
        cfg = prepare(group)
        out = directory(cfg)
        metrics = json.loads((out/'test_metrics.json').read_text())
        val = json.loads((out/'validation_metrics.json').read_text())
        state = json.loads((out/'status.json').read_text())
        assert state['epochs_completed'] == 30 and state['actual_optimizer_updates'] == 6930
        assert sha(out/'best.pt') == metrics['checkpoint_sha256'] == state['checkpoint_sha256']
        assert sha(HERE/group/'sampling_audit.json') == cfg['sampling_audit_sha256']
        with np.load(out/'test_predictions.npz') as z:
            data = dict(z)
        for prior in predictions.values():
            for key in ('target','indices','timestamps','persistence'):
                np.testing.assert_array_equal(data[key], prior[key])
        predictions[group] = data
        y, p = data['target'].astype(float), data['prediction'].astype(float)
        nrmse = float(100*np.sqrt(np.mean((p-y)**2))/np.abs(y).mean())
        assert abs(nrmse-metrics['nRMSE_percent']) < 1e-8
        for row in csv.DictReader((out/'history.csv').open()):
            expected = (float(row['train_true']) + cfg['output_weight']*float(row['train_raad'])
                + cfg['image_relation_weight']*float(row['train_image_relation'])
                + cfg['micro_weight']*float(row['train_micro']))
            assert abs(float(row['train_loss'])-expected) < 1e-6
        rows.append(dict(group=group, sampling=cfg['sampling'], KD=bool(cfg['output_weight']),
            validation_nRMSE_percent=val['nRMSE_percent'], test_nRMSE_percent=nrmse,
            MAE_Wm2=metrics['MAE_Wm2'], RMSE_Wm2=metrics['RMSE_Wm2'], best_epoch=metrics['selected_epoch']))
    write_csv(HERE/'results.csv', rows)
    indexed = {row['group']:row for row in rows}
    effects = {}
    for split in ('validation','test'):
        key = split+'_nRMSE_percent'
        effects[split] = dict(
            shuffle_effect_supervised_pp=indexed['sup_shuffle'][key]-indexed['sup_block'][key],
            shuffle_effect_kd_pp=indexed['kd_shuffle'][key]-indexed['kd_block'][key],
            kd_effect_block_pp=indexed['kd_block'][key]-indexed['sup_block'][key],
            kd_effect_shuffle_pp=indexed['kd_shuffle'][key]-indexed['sup_shuffle'][key],
            interaction_pp=(indexed['kd_shuffle'][key]-indexed['sup_shuffle'][key])
                -(indexed['kd_block'][key]-indexed['sup_block'][key]))
    save_json(HERE/'factorial_effects.json', effects)
    lines = ['# 批次多样性 × 完整蒸馏', '',
        '| 组别 | 验证nRMSE (%) | 测试nRMSE (%) | 最佳轮 |', '|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['group']} | {row['validation_nRMSE_percent']:.4f} | {row['test_nRMSE_percent']:.4f} | {row['best_epoch']} |")
    lines += ['', 'nRMSE = 100×RMSE/mean(abs(各自评估集真实值))。负差值代表改善；配对效应见factorial_effects.json。',
        '同一训练种子；严格确定性及短重复检查不等于多种子验证。采样同时影响优化、BN与Affinity，不能唯一归因某个机制。']
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')
    save_json(HERE/'result_verification.json', dict(passed=True, groups=4, metrics_recomputed=True,
        samples_aligned=True, complete_epochs=30, effects=effects, time=now()))


def configure_runner():
    runner.HERE, runner.CONFIG, runner.GROUPS = HERE, CONFIG, GROUPS
    runner.directory, runner.objective, runner.prepare = directory, objective, prepare
    runner.smoke, runner.collect = smoke, collect
    runner.sources, runner.code_hash = sources, code_hash
    runner.__file__ = str(Path(__file__).resolve())
    tri.seed_everything = seed_everything
    tri.base.loader = loader


if __name__ == '__main__':
    configure_runner()
    runner.main()
