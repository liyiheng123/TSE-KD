#!/usr/bin/env python3
"""Train fresh H240 teacher, supervised student and frozen-decoder FPN KD in sequence."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import continue_h120 as sequence
import train_pointwise_kd as kd
import numpy as np
import torch
import yaml
from solar_kd import h120_transfer as external
from solar_kd.paths import normalize_config_paths, resolve_project_path

ROOT = kd.ROOT
CONFIG = ROOT / 'configs/folsom_single_horizon_fpn_h240_e20.yaml'
METHOD = 'single_horizon_sequence_h240'
JOBS = sequence.JOBS


def prepare(config_path):
    selected = normalize_config_paths(yaml.safe_load(Path(config_path).read_text()))
    selected['kd_source_protocol'] = str(resolve_project_path(selected['kd_source_protocol']))
    output = kd.output_directory(selected['output_dir'], METHOD)
    protocol = output / 'protocol.json'
    if protocol.exists():
        common = json.loads(protocol.read_text())
        assert common['config_sha256'] == kd.file_sha(config_path)
        assert common['target_file_sha256'] == kd.file_sha(common['target_file'])
        return output, common
    source = Path(selected['source_protocol'])
    old = normalize_config_paths(json.loads(source.read_text()))
    keys = ('batch_size', 'workers', 'head_lr', 'backbone_lr', 'weight_decay',
            'warmup_epochs', 'eta_min', 'gradient_clip', 'train_bf16', 'huber_delta_Wm2',
            'dataset', 'local_mirror', 'splits', 'teacher_model', 'student_model', 'initialization_reference')
    common = {key: copy.deepcopy(old[key]) for key in keys}
    common.update(selected, method=METHOD, created=kd.now(), config_sha256=kd.file_sha(config_path),
                  source_protocol_sha256=kd.file_sha(source),
                  kd_source_protocol_sha256=kd.file_sha(selected['kd_source_protocol']))
    assert external.validate_horizon(common) == (240, None)
    common['teacher_model']['model_type'] = 'single_horizon_transformer_teacher'
    common['student_model']['model_type'] = 'single_horizon_lmpnet_student'
    target_file = output / 'data/targets_240min.npz'
    splits, scales, audit = external.build_targets(common, common['label_source_csv'], target_file)
    common.update(splits=splits, **scales, target_file=str(target_file), target_file_sha256=kd.file_sha(target_file),
                  label_source_sha256=kd.file_sha(common['label_source_csv']),
                  label_audit=audit, selection='Minimum FP32 validation RMSE including epoch 0; test after selection',
                  split_policy='Original full H60 input IDs; exact t+240 labels; missing targets dropped; [-30,+240] windows purged at original split boundaries',
                  history_normalizer='Retain original train-only input normalization; no validation/test fitting',
                  normalization='100*RMSE/mean(abs(labels)) on each evaluation split')
    for role in ('teacher', 'student'):
        ref = common['initialization_reference'][role]
        assert kd.file_sha(ref['path']) == ref['sha256']
    kd.save_json(protocol, common)
    kd.save_json(output / 'label_audit.json', audit)
    print('PREPARED_H240 ' + json.dumps(dict(split_samples={k: v['retained_samples'] for k, v in audit.items()}, **scales)), flush=True)
    return output, common


def configuration(common, output, job, smoke=False):
    cfg = copy.deepcopy(common)
    if job == 'student_kd':
        reference = Path(common['kd_source_protocol'])
        assert kd.file_sha(reference) == common['kd_source_protocol_sha256']
        previous = normalize_config_paths(json.loads(reference.read_text()))
        for key in ('student_model', 'sampling', 'output_weight', 'image_relation_weight',
                    'spatial_weight', 'spatial_temperature', 'teacher_channels', 'head_matching_weight',
                    'head_distribution_weight', 'temporal_dim', 'latent_tokens', 'sinkhorn_epsilon',
                    'sinkhorn_iterations', 'distribution_bandwidth', 'fusion_alignment_weight',
                    'prediction_alignment_weight', 'image_alignment', 'image_readout', 'concat_alignment',
                    'fusion_alignment', 'prediction_alignment'):
            cfg[key] = copy.deepcopy(previous[key])
        teacher = output / ('preflight/teacher.pt' if smoke else 'teacher_sup/best.pt')
        cfg.update(method='fpn_frozen_teacher_decoder_h240', teacher_checkpoint=str(teacher),
                   teacher_sha256=kd.file_sha(teacher), reliability_scale=[1.],
                   decoder_initialization='Copy the selected H240 teacher predictor into the fresh student; freeze parameters and disable decoder dropout')
        if not smoke:
            calibration = json.loads((output / 'teacher_sup/train_calibration.json').read_text())
            assert calibration['teacher_sha256'] == cfg['teacher_sha256']
            cfg['reliability_scale'] = calibration['reliability_scale']
    else:
        role = 'teacher' if job == 'teacher_sup' else 'student'
        cfg.update(method='supervised_' + role + '_h240', sampling='block' if role == 'teacher' else 'sample',
                   output_weight=0., image_relation_weight=0., micro_weight=0., gamma=1., latent_tokens=3,
                   sinkhorn_epsilon=.1, sinkhorn_iterations=20, reliability_scale=[1.])
    cfg.update(job=job, role='teacher' if job == 'teacher_sup' else 'student', output_dir=str(output / job))
    if smoke:
        cfg.update(formal_result=False)
        if job == 'teacher_sup': cfg['smoke_checkpoint'] = str(output / 'preflight/teacher.pt')
    return cfg


def calibrate_teacher(cfg, output, device):
    path = output / 'teacher_sup/best.pt'
    cfg = dict(cfg, teacher_checkpoint=str(path), teacher_sha256=kd.file_sha(path))
    teacher = kd.build_teacher(cfg, device)
    batches = sequence.original.loader(cfg, 'train', ordered=True)
    count = 0; total = 0.; indices_seen = []
    try:
        with torch.inference_mode():
            for batch in batches:
                images, history, target, indices = kd.move(batch, device)
                prediction, _ = teacher(images, history)
                total += float((prediction.double() - target.double()).abs().sum())
                count += len(target); indices_seen.extend(indices.tolist())
    finally:
        batches.dataset.close()
    assert indices_seen == cfg['splits']['train']['indices']
    record = dict(teacher_sha256=cfg['teacher_sha256'], samples=count, horizon_min=240,
                  reliability_scale=[max(total / count, 1e-6)], time=kd.now())
    kd.save_json(output / 'teacher_sup/train_calibration.json', record)
    print('TEACHER_TRAIN_CALIBRATION ' + json.dumps(record), flush=True)


def collect(output):
    results = {}; reference = None
    for job in JOBS:
        folder = output / job
        result = json.loads((folder / 'test_metrics.json').read_text())
        assert result['horizon_min'] == 240 and result['checkpoint_sha256'] == kd.file_sha(folder / 'best.pt')
        with np.load(folder / 'test_predictions.npz') as archive: data = dict(archive)
        if reference is None: reference = data
        for key in ('target', 'indices', 'timestamps', 'persistence'):
            np.testing.assert_array_equal(data[key], reference[key])
        assert abs(kd.metrics(data['prediction'], data['target'], data['persistence'])['RMSE_Wm2'] - result['RMSE_Wm2']) < 1e-8
        results[job] = result
    kd.save_json(output / 'results.json', results)
    return results


def launch(config_path, output, common):
    if (output / 'pipeline_status.json').exists():
        raise ValueError('Pipeline already submitted; choose a new output directory')
    kd.select_idle_gpu(common['gpu'])
    manifest = dict(status='running', created=kd.now(), pid=os.getpid(), physical_gpu=common['gpu'],
                    horizons_min=[240], epochs=common['epochs'], initialization=common['initialization'],
                    order=list(JOBS), stages={})
    kd.save_json(output / 'process.json', manifest)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(common['gpu']), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    for job in JOBS:
        command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--stage', 'train',
                   '--config', str(config_path), '--job', job]
        print('STAGE_START ' + job + ' ' + kd.now(), flush=True)
        folder = output / job; folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'train.log').open('w') as logfile:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            manifest.update(active_job=job, child_pid=process.pid, updated=kd.now())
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
    results = collect(output)
    manifest.update(status='completed', active_job=None, child_pid=None, finished=kd.now())
    kd.save_json(output / 'pipeline_status.json', manifest)
    print('PIPELINE_COMPLETE ' + json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'smoke', 'train', 'launch'), required=True)
    parser.add_argument('--config', default=str(CONFIG))
    parser.add_argument('--job', choices=JOBS)
    args = parser.parse_args()
    config = resolve_project_path(args.config)
    output, common = prepare(config)
    if args.stage == 'prepare': return
    if args.stage == 'launch':
        launch(config, output, common); return
    if args.stage == 'smoke': kd.select_idle_gpu(common['gpu'])
    if args.stage == 'train' and args.job is None: parser.error('training requires --job')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(common['gpu'])
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device('cuda:0')
    for job in ([args.job] if args.job else JOBS):
        cfg = configuration(common, output, job, smoke=args.stage == 'smoke')
        if args.stage == 'smoke':
            sequence.smoke(cfg, output, device); torch.cuda.empty_cache()
        else:
            sequence.train(cfg, output, device)
            if job == 'teacher_sup': calibrate_teacher(cfg, output, device)


if __name__ == '__main__':
    main()
