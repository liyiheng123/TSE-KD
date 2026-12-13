#!/usr/bin/env python3
"""Train the H60 Transformer teacher and LMPNet student on two idle GPUs."""
import argparse
import copy
import csv
from datetime import datetime, timedelta
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / 'configs/folsom_temporal_swap_h60.yaml'
BASE_FILE = HERE.parent / 'single_horizon_60min/run.py'
spec = importlib.util.spec_from_file_location('temporal_swap_h60_training_base', BASE_FILE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
from solar_kd.temporal_replacements import build_temporal_model, LMPTemporalEncoder, SmallTemporalTransformer

sha, now, save_json, write_csv = base.sha, base.now, base.save_json, base.write_csv
original_checkpoint = base.checkpoint


def sources():
    return [Path(__file__), CONFIG, BASE_FILE] + [ROOT / 'src/solar_kd' / name for name in
        ('models.py', 'data.py', 'engine.py', 'temporal_replacements.py', 'vendor/dsd_lmpnet.py')]


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + sha(p) for p in sources()).encode()).hexdigest()


def directory(cfg, role):
    prefix = 'T_TRANSFORMER_H60' if role == 'teacher' else 'S_SMALL_LMPNET_H60'
    return HERE / 'runs' / f"{prefix}_seed{cfg['seed']}"


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(native(v) for v in value)
    return value


def checkpoint(path, cfg, role, model, optimizer, scheduler, metadata, history):
    original_checkpoint(path, cfg, role, model, optimizer, scheduler, native(metadata), native(history))


def model_for(cfg, role, pretrained=True):
    settings = copy.deepcopy(cfg[f'{role}_model'])
    settings['pretrained_backbone'] = pretrained
    model = build_temporal_model(settings, role)
    if pretrained:
        reference = cfg['initialization_reference'][role]
        assert sha(reference['path']) == reference['sha256']
        if role == 'student':
            official = torch.load(reference['path'], map_location='cpu', weights_only=True)
            for name, value in model.image_encoder.state_dict().items():
                assert torch.equal(value.cpu(), official['features.' + name]), name
    assert not any(isinstance(m, nn.LSTM) for m in model.modules())
    assert model.predictor[-1].out_features == 1
    return model


def loss_values(cfg, role, prediction, target, features):
    assert prediction.shape == target.shape and target.shape[1] == 1
    valid = torch.isfinite(target)
    if not valid.any():
        raise ValueError('batch has no valid H60 labels')
    point = F.huber_loss(prediction.float()[valid], target[valid], delta=cfg['huber_delta_Wm2']) / cfg['point_scale']
    return point, point, point.new_zeros(())


# Reuse the established single-H60 data split, optimizer, training loop and
# full-state checkpointing in an isolated imported module. Old files stay intact.
base.HERE = HERE
base.directory = directory
base.model_for = model_for
base.loss_values = loss_values
base.code_hash = code_hash
base.checkpoint = checkpoint


def prepare():
    if (HERE / 'protocol.json').exists():
        cfg = json.loads((HERE / 'protocol.json').read_text())
        assert cfg['code_sha256'] == code_hash(), 'code differs from frozen experiment'
        return cfg
    selected = yaml.safe_load(CONFIG.read_text())
    source = ROOT / selected['source_protocol']
    cfg = copy.deepcopy(json.loads(source.read_text()))
    cfg.update(selected)
    teacher_source = ROOT / cfg['teacher_reference_protocol']
    student_source = ROOT / cfg['student_reference_protocol']
    teacher = json.loads(teacher_source.read_text())
    student = json.loads(student_source.read_text())
    assert cfg['splits'] == teacher['splits'] == student['splits']
    cfg['teacher_model'] = copy.deepcopy(teacher['teacher_model'])
    cfg['teacher_model'].update(model_type='h60_temporal_transformer', num_outputs=1,
                                replace_image_temporal=True, transformer=cfg['transformer'])
    cfg['student_model'] = copy.deepcopy(student['student_model'])
    cfg['student_model'].update(model_type='h60_lmpnet', num_outputs=1,
                                replace_image_temporal=True, lmpnet=cfg['lmpnet'])
    cfg['initialization_reference'] = {role: copy.deepcopy(c['initialization_reference'][role])
                                       for role, c in [('teacher', teacher), ('student', student)]}
    for reference in cfg['initialization_reference'].values():
        assert sha(reference['path']) == reference['sha256']
    cfg.update(created=now(), code_sha256=code_hash(), source_protocol_sha256=sha(source),
               teacher_reference_protocol_sha256=sha(teacher_source), student_reference_protocol_sha256=sha(student_source),
               initialization='Official DINOv2 and MobileNetV3-Small visual weights; fresh Transformer/LMPNet/fusion/single-H60 heads; no trained forecasting weights',
               teacher_model_factory='solar_kd.temporal_replacements.H60TransformerTeacher',
               student_model_factory='solar_kd.temporal_replacements.H60LMPStudent',
               output_shape='[B,1], one final H60 regression head in each model; no auxiliary expert heads',
               temporal_scope='both image-feature sequence and GHI history; no LSTM modules remain',
               loss='physical H60 Huber(delta=25)/unchanged train-only H60 persistence Huber scale; independent true-label supervision',
               prediction_kd=False, ramp=False, confidence_weighting=False, ema=False,
               selection='minimum validation H60 physical RMSE; epochs >=1; 30 full epochs, no early stopping',
               dsd_source={'repository':'https://github.com/jyh0526/DSD', 'commit':'050c40045a834c5b523d6aa76e42ff86f5df4709',
                           'file':'models/LMPNet.py','vendored_sha256':sha(ROOT / 'src/solar_kd/vendor/dsd_lmpnet.py'),
                           'modifications':'none; shape adapters and moving_avg=3/d_model=128 configuration are external'},
               test_policy='evaluate only after both teacher and student have selected validation checkpoints',
               comparison_status='exploratory single-seed architecture experiment after historical test review')
    save_json(HERE / 'protocol.json', cfg)
    for path in sources():
        dest = HERE / 'code_snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    save_json(HERE / 'code_version.json', {'sha256':code_hash(), 'time':now()})
    print('Prepared one H60 teacher and one H60 student, 30 epochs each, both temporal branches replaced', flush=True)
    return cfg


def smoke(cfg, role, device):
    torch.manual_seed(cfg['seed'])
    model = model_for(cfg, role).to(device)
    data = base.Dataset60(cfg, 'train')
    from torch.utils.data._utils.collate import default_collate
    images, ghi, target, _ = base.move(default_collate([data[i] for i in range(4)]), device)
    data.close()
    model.eval()
    with torch.no_grad():
        prediction, features = model(images, ghi)
        assert prediction.shape == (4, 1)
        torch.testing.assert_close(prediction, ghi[:, -1:], atol=.001, rtol=1e-6)
        assert 'expert_predictions' not in features
    optimizer, _ = base.optimizer_for(cfg, model)
    head_before = model.predictor[-1].weight.detach().clone()
    model.train()
    started = time.monotonic()
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train_bf16']):
            prediction, features = model(images, ghi)
        total, _, _ = loss_values(cfg, role, prediction.float(), target, features)
        assert torch.isfinite(total)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
    assert not torch.equal(head_before, model.predictor[-1].weight)
    gradient_norms = {}
    for name, module in [('image_temporal', model.image_temporal), ('ghi_temporal', model.temporal_encoder)]:
        norm = sum(float(p.grad.detach().abs().sum()) for p in module.parameters() if p.grad is not None)
        assert norm > 0, name
        gradient_norms[name] = norm
    if role == 'teacher':
        assert all(not p.requires_grad and p.grad is None for p in model.image_encoder.parameters())
    # Run the real epoch finalization and checkpoint code on disposable real batches.
    mini = copy.deepcopy(cfg)
    mini.update(epochs=1, workers=0)
    original_directory, original_loader = base.directory, base.loader
    def tiny_loader(settings, split, epoch=0):
        dataset = base.Dataset60(settings, split)
        return DataLoader(dataset, batch_size=4, sampler=list(range(8 if split=='train' else 4)), num_workers=0)
    del optimizer, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix=f'{role}_epoch_preflight_', dir=HERE) as temp:
        output = Path(temp) / 'run'
        base.directory = lambda settings, selected_role: output
        base.loader = tiny_loader
        try:
            base.train(mini, role, device)
            payload = torch.load(output / 'last.pt', map_location='cpu', weights_only=True)
            assert payload['epoch'] == 1 and payload['global_step'] == 2
            replica = model_for(cfg, role, pretrained=False)
            replica.load_state_dict(payload['model_state_dict'], strict=True)
            assert json.loads((output / 'status.json').read_text())['status'] == 'completed'
        finally:
            base.directory, base.loader = original_directory, original_loader
    report = {'passed':True, 'role':role, 'formal_result':False, 'output_shape':[4,1],
              'no_LSTM':True, 'single_final_head':True, 'temporal_gradient_norms':gradient_norms,
              'official_visual_weights_verified':True, 'real_data_epoch_and_checkpoint_roundtrip':True,
              'code_sha256':code_hash(), 'seconds':time.monotonic()-started, 'time':now()}
    save_json(HERE / f'smoke_{role}.json', report)
    print(json.dumps(report, indent=2), flush=True)


def evaluate(cfg, role, device):
    assert all(json.loads((directory(cfg, r) / 'status.json').read_text())['status']=='completed'
               for r in ('teacher', 'student')), 'test waits for both validation selections'
    output = directory(cfg, role)
    payload = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    assert payload['protocol_sha256'] == sha(HERE / 'protocol.json')
    model = model_for(cfg, role, pretrained=False).to(device)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    batches = base.loader(cfg, 'test')
    p, y, indices, persistence, rmse = base.forecast(model, batches, device)
    batches.dataset.close()
    np.testing.assert_array_equal(indices, cfg['splits']['test']['indices'])
    stamps = cfg['splits']['test']['timestamps']
    np.savez_compressed(output / 'test_predictions.npz', prediction=p, target=y, indices=indices,
                        persistence=persistence, timestamps=stamps, horizons_min=[60])
    rows = [{'run_id':output.name, 'seed':cfg['seed'], 'h5_index':int(i), 'origin_timestamp':t,
             'target_timestamp_60':str(datetime.fromisoformat(t)+timedelta(minutes=60)),
             'pred_60_Wm2':float(pred[0]), 'true_60_Wm2':float(truth[0]),
             'persistence_Wm2':float(persist[0]), 'valid_60':int(np.isfinite(truth[0]))}
            for i,t,pred,truth,persist in zip(indices,stamps,p,y,persistence)]
    write_csv(output / 'test_predictions_60min.csv', rows)
    valid = np.isfinite(y[:,0])
    pred, truth, persist = p[valid,0].astype(float), y[valid,0].astype(float), persistence[valid,0].astype(float)
    error = pred-truth
    persistence_rmse = float(np.sqrt(np.mean((persist-truth)**2)))
    metrics = {'role':role, 'samples':int(valid.sum()), 'horizon_min':60, 'RMSE_Wm2':rmse,
               'MAE_Wm2':float(np.mean(abs(error))), 'Bias_Wm2':float(error.mean()),
               'nRMSE_percent':float(100*rmse/np.mean(abs(truth))),
               'R2':float(1-np.sum(error**2)/np.sum((truth-truth.mean())**2)),
               'persistence_RMSE_Wm2':persistence_rmse, 'ForecastSkill_percent':100*(1-rmse/persistence_rmse),
               'selected_epoch':payload['epoch'], 'checkpoint_sha256':sha(output / 'best.pt')}
    save_json(output / 'test_metrics.json', metrics)
    print('FINAL ' + json.dumps(metrics), flush=True)


def launch(cfg, supplied_gpus=None):
    logs = HERE / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    query = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
    idle = [int(row[0]) for row in csv.reader(query.splitlines()) if int(row[1])<512 and int(row[2])<=5]
    gpus = [int(v) for v in supplied_gpus.split(',')] if supplied_gpus else idle[:2]
    if len(gpus)!=2 or len(set(gpus))!=2 or not set(gpus)<=set(idle):
        raise RuntimeError(f'need two distinct idle GPUs; available={idle}, requested={gpus}')
    jobs = {}
    try:
        for role, gpu in zip(('teacher','student'),gpus):
            stream = (logs / f'{role}.log').open('a')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES':str(gpu)}
            command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--stage','train','--role',role,'--device','cuda:0']
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            jobs[role] = {'process':process,'gpu':gpu,'stream':stream,'env':env}
            print(f'{now()} started {role}: PID={process.pid} GPU={gpu}',flush=True)
        while any(job['process'].poll() is None for job in jobs.values()):
            active = {}
            for role,job in jobs.items():
                path = directory(cfg, role) / 'status.json'
                progress = json.loads(path.read_text()) if path.exists() else {}
                active[role] = {'pid':job['process'].pid,'gpu':job['gpu'],'returncode':job['process'].poll(),
                                **{k:progress[k] for k in ('status','epoch','batch','global_step','best_val_rmse') if k in progress}}
            save_json(HERE / 'pipeline_status.json',{'status':'training','pid':os.getpid(),'active':active,'updated':now()})
            print(f'{now()} ' + json.dumps(active),flush=True)
            time.sleep(20)
        for role,job in jobs.items():
            if job['process'].returncode != 0:
                raise RuntimeError(f'{role} failed; inspect logs/{role}.log')
        save_json(HERE / 'pipeline_status.json',{'status':'evaluating','pid':os.getpid(),'gpus':gpus,'updated':now()})
        for role,job in jobs.items():
            command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--stage','evaluate','--role',role,'--device','cuda:0']
            subprocess.run(command,cwd=ROOT,env=job['env'],stdin=subprocess.DEVNULL,stdout=job['stream'],stderr=subprocess.STDOUT,check=True)
        results = [json.loads((directory(cfg, r) / 'test_metrics.json').read_text()) for r in ('teacher','student')]
        write_csv(HERE / 'results.csv', results)
        save_json(HERE / 'pipeline_status.json',{'status':'completed','gpus':gpus,'finished':now()})
    except Exception as error:
        save_json(HERE / 'pipeline_status.json',{'status':'failed','error':repr(error),'updated':now()})
        raise
    finally:
        for job in jobs.values():
            job['stream'].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['prepare','smoke','train','evaluate','launch'])
    parser.add_argument('--role',choices=['teacher','student'])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--gpus',help='two comma-separated idle physical GPU indices; default: auto-select')
    args = parser.parse_args()
    cfg = prepare()
    if args.stage == 'prepare':
        return
    key = args.role if args.stage != 'launch' else 'controller'
    with open(f"/tmp/solar_temporal_swap_h60_{sha(HERE/'protocol.json')[:16]}_{key}.lock",'w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage == 'launch':
            launch(cfg,args.gpus)
        elif args.stage == 'smoke':
            smoke(cfg,args.role,torch.device(args.device))
        elif args.stage == 'train':
            base.train(cfg,args.role,torch.device(args.device))
        else:
            evaluate(cfg,args.role,torch.device(args.device))


if __name__ == '__main__':
    main()
