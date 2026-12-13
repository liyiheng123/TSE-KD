#!/usr/bin/env python3
"""Continue the H120 teacher, supervised student and latest FPN KD student in order."""
import argparse
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import train_pointwise_kd as kd

import numpy as np
import torch
from solar_kd.paths import normalize_config_paths

ROOT = kd.ROOT
ORIGINAL = ROOT / 'paper_experiments/single_horizon_transfer_h120'
LATEST_KD = ROOT / 'paper_experiments/fpn_grid4_frozen_decoder_h120_e20'
JOBS = ('teacher_sup', 'student_sup', 'student_kd')
SOURCE_DIRS = {
    'teacher_sup': ORIGINAL / 'teacher_sup/runs/T_TRANSFORMER_H120_seed2026',
    'student_sup': ORIGINAL / 'student_sup_shuffle/runs/S_SUP_SHUFFLE_H120_seed2026',
    'student_kd': LATEST_KD,
}
SPEC = importlib.util.spec_from_file_location('original_h120', ORIGINAL / 'run.py')
original = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(original)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def configuration(job, output, epochs, checkpoint, new_teacher=True):
    source = (LATEST_KD / 'protocol.json' if job == 'student_kd' else
              ORIGINAL / ('teacher_sup' if job == 'teacher_sup' else 'student_sup_shuffle') / 'protocol.json')
    cfg = normalize_config_paths(json.loads(source.read_text()))
    for key in ('initialization_audit', 'code_sha256', 'common_protocol_sha256',
                'initialization', 'student_policy', 'distillation_policy', 'teacher_cache_sha256'):
        cfg.pop(key, None)
    parent = SOURCE_DIRS[job] / (checkpoint + '.pt')
    saved = load(parent)
    kd.validate_horizon(saved)
    cfg.update(job=job, role='teacher' if job == 'teacher_sup' else 'student', epochs=epochs,
               experiment=output.name, output_dir=str(output / job), sampling='block' if job == 'teacher_sup' else 'sample',
               source_protocol=str(source), source_protocol_sha256=kd.file_sha(source),
               continuation=dict(checkpoint=str(parent), sha256=kd.file_sha(parent),
                                 source_epoch=saved['epoch'], source_global_step=saved['global_step'],
                                 optimizer='restore AdamW moments; restart warmup/cosine schedule',
                                 additional_epochs=epochs),
               selection='Minimum FP32 validation RMSE, including continuation epoch 0; test after selection',
               initialization='Continue model and loss projector weights from the recorded parent checkpoint')
    if job == 'student_kd':
        if new_teacher:
            teacher_path = output / 'teacher_sup/best.pt'
            cfg.update(teacher_checkpoint=str(teacher_path), teacher_sha256=kd.file_sha(teacher_path))
        cfg['decoder_initialization'] = 'Replace the inherited frozen predictor with the selected continued teacher predictor; keep it frozen and in eval mode'
    else:
        cfg.update(method='supervised_' + cfg['role'] + '_h120',
                   output_weight=0., image_relation_weight=0., micro_weight=0.)
    if kd.file_sha(cfg['target_file']) != cfg['target_file_sha256']:
        raise ValueError('H120 external target checksum mismatch')
    return cfg


def restore_rng(saved, device):
    torch.set_rng_state(saved['torch_rng'])
    random.setstate(saved['python_rng'])
    np.random.set_state(('MT19937', saved['numpy_rng'].numpy().astype(np.uint32),
                        saved['numpy_rng_pos'], saved['numpy_rng_has_gauss'], saved['numpy_rng_cached_gaussian']))
    if device.type == 'cuda' and saved['cuda_rng'] is not None:
        torch.cuda.set_rng_state(saved['cuda_rng'])


def restore_parent(cfg, model, objective, optimizer, teacher=None):
    """Restore trained state, retaining the fresh scheduler's initial learning rates."""
    parent = cfg['continuation']
    if kd.file_sha(parent['checkpoint']) != parent['sha256']:
        raise ValueError('Continuation checkpoint checksum mismatch')
    saved = load(parent['checkpoint'])
    kd.validate_horizon(saved)
    expected = cfg[cfg['role'] + '_model']
    actual = normalize_config_paths(saved.get('model_config', saved.get('config', {}).get(cfg['role'] + '_model', {})))
    if actual != expected:
        raise ValueError('Continuation model configuration differs from parent')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    objective.load_state_dict(saved.get('objective_state_dict', saved.get('aligner_state_dict')), strict=True)
    fresh_rates = [(group['lr'], group['initial_lr']) for group in optimizer.param_groups]
    optimizer.load_state_dict(saved['optimizer_state_dict'])
    for group, (rate, initial) in zip(optimizer.param_groups, fresh_rates):
        group.update(lr=rate, initial_lr=initial)
    if teacher is not None:
        model.predictor.load_state_dict(teacher.predictor.state_dict(), strict=True)
        model.predictor.requires_grad_(False).eval()
    return saved


def components(cfg, device):
    kd.seed_everything(cfg['seed'])
    torch.use_deterministic_algorithms(cfg['job'] != 'student_kd')
    fresh = 'continuation' not in cfg
    objective = (kd.make_objective(cfg, device) if cfg['job'] == 'student_kd' else
                 original.criterion_for(cfg, 'teacher_sup' if cfg['job'] == 'teacher_sup' else 'student_sup_shuffle').to(device))
    if fresh and cfg['role'] == 'student':
        model = kd.build_student(cfg, device, initialize=True)
    else:
        if fresh:
            reference = cfg['initialization_reference']['teacher']
            if kd.file_sha(reference['path']) != reference['sha256']:
                raise ValueError('Teacher visual initialization checksum mismatch')
        model = kd.build_model(cfg, cfg['role'], pretrained=fresh).to(device)
    optimizer, scheduler = kd.optimizer_for(cfg, model, objective)
    teacher = kd.build_teacher(cfg, device) if cfg['job'] == 'student_kd' else None
    if not fresh:
        saved = restore_parent(cfg, model, objective, optimizer, teacher)
        restore_rng(saved, device)
    return model, objective, optimizer, scheduler, teacher


def update(cfg, model, objective, optimizer, batch, device, captures=None):
    if captures is not None:
        return kd.update(cfg, *captures, objective, optimizer, batch, device)
    images, history, target, _ = kd.move(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' and cfg['train_bf16']):
        prediction, features = model(images, history)
    values = objective(prediction, target, torch.zeros_like(target), features, {})
    if not torch.isfinite(values['loss']):
        raise RuntimeError('Nonfinite supervised continuation loss')
    values['loss'].backward()
    torch.nn.utils.clip_grad_norm_([*model.parameters(), *objective.parameters()], cfg['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    return {key: float(value.detach()) for key, value in values.items()}


def check_frozen(cfg, model, teacher):
    if cfg['job'] == 'teacher_sup':
        assert all(not p.requires_grad and p.grad is None for p in model.image_encoder.parameters())
    if teacher is not None:
        assert not model.predictor.training
        assert all(not p.requires_grad and p.grad is None for p in model.predictor.parameters())
        assert all(torch.equal(value, teacher.predictor.state_dict()[key]) for key, value in model.predictor.state_dict().items())
        assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())


def smoke(cfg, output, device):
    model, objective, optimizer, scheduler, teacher = components(cfg, device)
    before = kd.fingerprint(model)
    frozen_before = kd.fingerprint(teacher) if teacher is not None else None
    cfg = kd.limited_config(cfg, cfg['batch_size'] * 2, cfg['batch_size'])
    batches = kd.loader(cfg, 'train', cfg.get('continuation', {}).get('source_epoch', 0) + 1, device=device)
    model.train(); objective.train()
    captures = kd.feature_captures(teacher, model, objective) if teacher is not None else None
    rates = [group['lr'] for group in optimizer.param_groups]
    records = []
    try:
        for batch in batches:
            records.append(update(cfg, model, objective, optimizer, batch, device, captures))
            check_frozen(cfg, model, teacher)
        assert len(records) == 2 and before != kd.fingerprint(model)
        assert teacher is None or frozen_before == kd.fingerprint(teacher)
        if teacher is not None:
            assert kd.gradient_norm(model.fusion_projection) > 0
            assert kd.gradient_norm(model.image_fpn) > 0
        *_, validation = kd.forecast(cfg, model, 'val', device)
    finally:
        batches.dataset.close()
        if captures:
            for capture in captures: capture.close()
    result = dict(passed=True, job=cfg['job'], batches=2, batch_size=cfg['batch_size'],
                  continuation=cfg.get('continuation'), optimizer_state_entries=len(optimizer.state),
                  starting_learning_rates=rates, frozen_checks=True, losses=records, validation=validation)
    kd.save_json(output / 'preflight' / (cfg['job'] + '.json'), result)
    if cfg.get('smoke_checkpoint'):
        kd.save_checkpoint(Path(cfg['smoke_checkpoint']), cfg, model, objective, optimizer, scheduler,
                           0, 2, validation['RMSE_Wm2'], [])
    print('SMOKE_PASSED ' + cfg['job'], flush=True)


def train(cfg, output, device):
    job = cfg['job']; folder = output / job
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'last.pt').exists():
        raise ValueError('Continuation run already has checkpoints; select a new output directory')
    kd.save_json(folder / 'protocol.json', cfg)
    model, objective, optimizer, scheduler, teacher = components(cfg, device)
    *_, initial = kd.forecast(cfg, model, 'val', device)
    best = initial['RMSE_Wm2']; history = []; step = 0
    kd.save_json(folder / 'initial_validation.json', initial)
    for name in ('best.pt', 'last.pt'):
        kd.save_checkpoint(folder / name, cfg, model, objective, optimizer, scheduler, 0, step, best, history)
    print(f'{job} INITIAL_VALIDATION nRMSE={initial["nRMSE_percent"]:.6f}%', flush=True)
    for epoch in range(1, cfg['epochs'] + 1):
        begin = time.monotonic(); model.train(); objective.train()
        rates = [group['lr'] for group in optimizer.param_groups]
        captures = kd.feature_captures(teacher, model, objective) if teacher is not None else None
        batches = kd.loader(cfg, 'train', cfg.get('continuation', {}).get('source_epoch', 0) + epoch, device=device)
        totals = {}; count = 0
        try:
            for index, batch in enumerate(batches, 1):
                record = update(cfg, model, objective, optimizer, batch, device, captures)
                size = len(batch[-1]); count += size; step += 1
                for key, value in record.items(): totals[key] = totals.get(key, 0.) + value * size
                if index == 1 or index % 50 == 0:
                    print(f'{job} EPOCH {epoch}/{cfg["epochs"]} batch={index}/{len(batches)} loss={record["loss"]:.6f}', flush=True)
                    kd.save_json(folder / 'status.json', dict(status='training', epoch=epoch, batch=index, global_step=step, time=kd.now()))
            check_frozen(cfg, model, teacher)
        finally:
            batches.dataset.close()
            if captures:
                for capture in captures: capture.close()
        *_, validation = kd.forecast(cfg, model, 'val', device)
        row = dict(epoch=epoch, global_step=step, source_epoch=cfg.get('continuation', {}).get('source_epoch', 0),
                   head_lr=rates[0], backbone_lr=rates[1], seconds=time.monotonic() - begin,
                   **{'train_' + key: value / count for key, value in totals.items()},
                   **{'val_' + key: value for key, value in validation.items()})
        improved = validation['RMSE_Wm2'] < best; best = min(best, validation['RMSE_Wm2'])
        scheduler.step(); history.append(row)
        for name in (('last.pt', 'best.pt') if improved else ('last.pt',)):
            kd.save_checkpoint(folder / name, cfg, model, objective, optimizer, scheduler, epoch, step, best, history)
        kd.save_json(folder / 'history.json', history)
        with (folder / 'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        print(f'{job} EPOCH_DONE {epoch}/{cfg["epochs"]} val_nRMSE={validation["nRMSE_percent"]:.6f}% best_RMSE={best:.6f}', flush=True)
    selected = kd.restore_checkpoint(folder / 'best.pt', model, method=cfg['method'], horizons_min=cfg['horizons_min'])
    ranges = {} if job == 'student_kd' else None
    prediction, target, indices, persistence, result = kd.forecast(cfg, model, 'test', device, ranges)
    kd.export_predictions(folder, cfg, folder.name, prediction, target, indices, persistence)
    result.update(method=cfg['method'], horizon_min=cfg['horizons_min'][0], selected_epoch=selected['epoch'],
                  source_epoch=cfg.get('continuation', {}).get('source_epoch'), epochs=cfg['epochs'],
                  checkpoint_sha256=kd.file_sha(folder / 'best.pt'))
    if 'continuation' in cfg:
        result['additional_epochs'] = cfg['epochs']
    kd.save_json(folder / 'test_metrics.json', result)
    if ranges is not None:
        kd.save_json(folder / 'test_fusion_ranges.json', dict(samples=len(indices), ranges=ranges))
    kd.save_json(folder / 'status.json', dict(status='completed', epochs=cfg['epochs'], global_step=step,
                 selected_epoch=selected['epoch'], best_val_rmse=best, time=kd.now()))
    print('FINAL ' + job + ' ' + json.dumps(result), flush=True)


def launch(args, output):
    kd.select_idle_gpu(args.gpu)
    manifest = dict(created=kd.now(), physical_gpu=args.gpu, additional_epochs=args.epochs,
                    checkpoint=args.checkpoint, order=list(JOBS), pid=os.getpid(), stages={})
    configs = [configuration(job, output, args.epochs, args.checkpoint, new_teacher=False) for job in JOBS]
    manifest['parents'] = {cfg['job']: cfg['continuation'] for cfg in configs}
    kd.save_json(output / 'process.json', manifest)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    for job in JOBS:
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--stage', 'train',
                   '--job', job, '--output-dir', str(output), '--epochs', str(args.epochs),
                   '--checkpoint', args.checkpoint, '--gpu', str(args.gpu)]
        print('STAGE_START ' + job + ' ' + kd.now(), flush=True)
        folder = output / job; folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'train.log').open('w') as logfile:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            manifest.update(status='running', active_job=job, child_pid=process.pid, updated=kd.now())
            manifest['stages'][job] = dict(status='running', pid=process.pid, command=command)
            kd.save_json(output / 'pipeline_status.json', manifest)
            for line in process.stdout:
                logfile.write(line); logfile.flush(); print(line, end='', flush=True)
            code = process.wait()
        manifest['stages'][job].update(status='completed' if code == 0 else 'failed', returncode=code, finished=kd.now())
        if code:
            manifest.update(status='failed', updated=kd.now())
            kd.save_json(output / 'pipeline_status.json', manifest)
            raise RuntimeError(f'{job} failed with exit code {code}; remaining stages were not started')
    results = {}; reference = None
    for job in JOBS:
        folder = output / job
        result = json.loads((folder / 'test_metrics.json').read_text())
        with np.load(folder / 'test_predictions.npz') as archive: data = dict(archive)
        if reference is None: reference = data
        for key in ('target', 'indices', 'timestamps', 'persistence'):
            np.testing.assert_array_equal(data[key], reference[key])
        assert abs(kd.metrics(data['prediction'], data['target'], data['persistence'])['RMSE_Wm2'] - result['RMSE_Wm2']) < 1e-8
        results[job] = result
    kd.save_json(output / 'results.json', results)
    manifest.update(status='completed', active_job=None, child_pid=None, finished=kd.now())
    kd.save_json(output / 'pipeline_status.json', manifest)
    print('PIPELINE_COMPLETE ' + json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'train', 'launch'), required=True)
    parser.add_argument('--job', choices=JOBS)
    parser.add_argument('--gpu', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--checkpoint', choices=('best', 'last'), default='best')
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    if args.epochs <= 0: parser.error('epochs must be positive')
    output = kd.output_directory(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'launch':
        if (output / 'pipeline_status.json').exists():
            raise ValueError('Pipeline already submitted; choose a new output directory')
        launch(args, output)
    else:
        if args.stage == 'smoke': kd.select_idle_gpu(args.gpu)
        if args.stage == 'train' and args.job is None: parser.error('training requires --job')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        device = torch.device('cuda:0')
        for job in ([args.job] if args.job else JOBS):
            cfg = configuration(job, output, args.epochs, args.checkpoint, new_teacher=args.stage == 'train')
            if args.stage == 'smoke':
                smoke(cfg, output, device); torch.cuda.empty_cache()
            else:
                train(cfg, output, device)


if __name__ == '__main__':
    main()
