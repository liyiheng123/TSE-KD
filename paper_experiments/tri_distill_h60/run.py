#!/usr/bin/env python3
"""Frozen Transformer -> LMPNet: image structure, temporal Micro-OT and RAAD."""
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml
from solar_kd.temporal_replacements import build_temporal_model
from solar_kd.tri_distillation import TemporalFeatureCapture, TriDistillationLoss

BASE_FILE = HERE.parent / 'single_horizon_60min/run.py'
spec = importlib.util.spec_from_file_location('tri_distill_h60_base', BASE_FILE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sha, now, save_json, write_csv = base.sha, base.now, base.save_json, base.write_csv
CONFIG = ROOT / 'configs/folsom_tri_distill_h60.yaml'
PREVIOUS = HERE.parent / 'temporal_swap_h60'
KEYS = ('image', 'image_tokens', 'ghi_tokens')


def sources():
    return [Path(__file__), CONFIG, BASE_FILE] + [ROOT / 'src/solar_kd' / name for name in
        ('tri_distillation.py', 'temporal_replacements.py', 'vendor/dsd_lmpnet.py', 'models.py', 'data.py', 'engine.py')]


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + sha(p) for p in sources()).encode()).hexdigest()


def directory(cfg):
    return HERE / 'runs' / f"S_TRI_KD_SMALL_LMPNET_H60_seed{cfg['seed']}"


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def prepare(initialization, image_mode):
    if (HERE / 'protocol.json').exists():
        cfg = json.loads((HERE / 'protocol.json').read_text())
        assert cfg['code_sha256'] == code_hash(), 'code changed since experiment freeze'
        if initialization:
            assert cfg['student_initialization_mode'] == initialization
        if image_mode:
            assert cfg['image_mode'] == image_mode
        return cfg
    if initialization is None or image_mode is None:
        raise ValueError('Specify --initialization and --image-mode after user clarification')
    cfg = copy.deepcopy(json.loads((PREVIOUS / 'protocol.json').read_text()))
    cfg.update(yaml.safe_load(CONFIG.read_text()))
    for role, prefix in [('teacher', 'T_TRANSFORMER_H60'), ('student', 'S_SMALL_LMPNET_H60')]:
        path = PREVIOUS / 'runs' / f'{prefix}_seed2026/best.pt'
        status = json.loads((path.parent / 'status.json').read_text())
        assert status['status'] == 'completed' and sha(path) == status['checkpoint_sha256']
        cfg[f'{role}_checkpoint'] = str(path)
        cfg[f'{role}_sha256'] = sha(path)
    if initialization == 'visual-only':
        reference = cfg['initialization_reference']['student']
        cfg['student_checkpoint'], cfg['student_sha256'] = reference['path'], reference['sha256']
        assert sha(reference['path']) == reference['sha256']
    cfg.update(student_initialization_mode=initialization, image_mode=image_mode,
               code_sha256=code_hash(), created=now(), horizons_min=[60], target_indices=[5],
               parent_protocol_sha256=sha(PREVIOUS / 'protocol.json'),
               initialization='frozen Transformer teacher best27; LMPNet student ' + initialization,
               prediction_kd=True, confidence_weighting=True,
               image_structure='normalized image-feature cosine + batch affinity MSE; no fusion affinity',
               temporal_alignment='both image-history and GHI; teacher encoder time tokens P=4 (patch length one); LMP channel-mean latent projected to K=3 tokens independently per branch',
               output_alignment='RAAD: mean(exp(-gamma*abs(T-y)/train_teacher_MAE_h)*(S-T)^2)/train_persistence_MSE',
               scale_policy='teacher MAE per horizon and persistence MSE computed only on training split; no weight renormalization',
               selection='minimum FP32 validation physical H60 RMSE, including epoch0 baseline; 30 full continuation epochs, no early stop',
               test_policy='evaluate once after validation checkpoint selection',
               teacher_trainable=False, ema=False, ramp=False, fusion_feature_kd=False,
               inherited_student_selected_updates=load(cfg['student_checkpoint'])['global_step'] if initialization == 'supervised-best' else 0,
               dsd_micro_source={'repository':'https://github.com/jyh0526/DSD', 'commit':'050c40045a834c5b523d6aa76e42ff86f5df4709',
                    'file':'exp/exp_hetero_dsd.py', 'adaptations':'log-space FP32 Sinkhorn; channel-mean before token projector for heterogeneous vision features; K=3; frozen training-only physical-unit RAAD scales; keep full true-label loss'})
    if image_mode == 'affinity-only':
        cfg['image_cosine_weight'] = 0.
        cfg['image_structure'] = 'normalized image-feature batch affinity MSE only'
    save_json(HERE / 'protocol.json', cfg)
    for path in sources():
        dest = HERE / 'code_snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    return cfg


def model_for(cfg, role, initialize=True):
    settings = copy.deepcopy(cfg[f'{role}_model'])
    settings['pretrained_backbone'] = role == 'student' and cfg['student_initialization_mode'] == 'visual-only' and initialize
    model = build_temporal_model(settings, role)
    if role == 'teacher' or (initialize and cfg['student_initialization_mode'] == 'supervised-best'):
        assert sha(cfg[f'{role}_checkpoint']) == cfg[f'{role}_sha256']
        payload = load(cfg[f'{role}_checkpoint'])
        assert payload['horizons_min'] == [60] and payload['target_indices'] == [5]
        model.load_state_dict(payload['model_state_dict'], strict=True)
    if role == 'teacher':
        model.requires_grad_(False).eval()
    elif settings['pretrained_backbone']:
        reference = cfg['initialization_reference']['student']
        assert sha(reference['path']) == reference['sha256']
        official = load(reference['path'])
        assert all(torch.equal(value, official['features.' + key]) for key, value in model.image_encoder.state_dict().items())
    return model


def ordered_loader(cfg, split):
    return DataLoader(base.Dataset60(cfg, split), batch_size=cfg['batch_size'], num_workers=cfg['workers'],
                      pin_memory=True, shuffle=False, drop_last=False)


def cache_teacher(cfg, device):
    path = HERE / 'cache/teacher_train.pt'
    if path.exists():
        read_cache(cfg)
        return
    teacher = model_for(cfg, 'teacher').to(device)
    capture = TemporalFeatureCapture(teacher, 'teacher')
    batches = ordered_loader(cfg, 'train')
    chunks = {k: [] for k in ('prediction', 'indices', *KEYS)}
    abs_error, squared_error, counts = np.zeros(1), 0., 0
    with torch.no_grad():
        for n, batch in enumerate(batches, 1):
            images, history, target, indices = base.move(batch, device)
            prediction, features = capture(images, history)
            chunks['prediction'].append(prediction.float().cpu())
            chunks['indices'].append(indices.cpu())
            for key in KEYS:
                chunks[key].append(features[key].float().cpu())
            abs_error += (prediction - target).abs().sum(dim=0).cpu().numpy()
            squared_error += float((history[:, -1:] - target).square().sum())
            counts += len(target)
            if n == 1 or n % 50 == 0:
                print(f'TEACHER_CACHE train batch {n}/{len(batches)}', flush=True)
    batches.dataset.close()
    capture.close()
    payload = {k: torch.cat(v) for k,v in chunks.items()}
    np.testing.assert_array_equal(payload['indices'].numpy(), cfg['splits']['train']['indices'])
    payload['metadata'] = dict(teacher_sha256=cfg['teacher_sha256'], protocol_sha256=sha(HERE / 'protocol.json'),
        samples=counts, reliability_scale=(abs_error / counts).clip(min=1e-6).tolist(),
        output_mse_scale=max(squared_error / counts, 1e-6), dtype='float32', time=now(),
        shapes={key:list(payload[key].shape) for key in ('prediction', *KEYS)})
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    save_json(HERE / 'cache/metadata.json', payload['metadata'])
    print('TEACHER_CACHE complete: ' + json.dumps(payload['metadata']), flush=True)
    del teacher, capture
    torch.cuda.empty_cache()


def read_cache(cfg):
    payload = load(HERE / 'cache/teacher_train.pt')
    assert payload['metadata']['teacher_sha256'] == cfg['teacher_sha256']
    assert payload['metadata']['protocol_sha256'] == sha(HERE / 'protocol.json')
    np.testing.assert_array_equal(payload['indices'].numpy(), cfg['splits']['train']['indices'])
    for key in ('prediction', *KEYS):
        assert len(payload[key]) == len(payload['indices']) and torch.isfinite(payload[key]).all()
    return payload


def objective(cfg, metadata, device):
    return TriDistillationLoss(point_scale=cfg['point_scale'], output_mse_scale=metadata['output_mse_scale'],
        reliability_scale=metadata['reliability_scale'], huber_delta=cfg['huber_delta_Wm2'],
        output_weight=cfg['output_weight'], image_cosine_weight=cfg['image_cosine_weight'],
        image_relation_weight=cfg['image_relation_weight'], micro_weight=cfg['micro_weight'],
        gamma=cfg['gamma'], latent_tokens=cfg['latent_tokens'], epsilon=cfg['sinkhorn_epsilon'],
        iterations=cfg['sinkhorn_iterations']).to(device)


def optimizer_for(cfg, model, criterion):
    heads = [p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('image_encoder.')]
    backbone = [p for n,p in model.named_parameters() if p.requires_grad and n.startswith('image_encoder.')]
    optimizer = torch.optim.AdamW([{'params':heads + list(criterion.parameters()), 'lr':cfg['head_lr'], 'name':'heads_and_aligners'},
                                  {'params':backbone, 'lr':cfg['backbone_lr'], 'name':'backbone'}], weight_decay=cfg['weight_decay'])
    def schedule(rate):
        def factor(epoch):
            if epoch < cfg['warmup_epochs']:
                return .1 + .9 * epoch / cfg['warmup_epochs']
            progress = (epoch - cfg['warmup_epochs']) / max(1, cfg['epochs'] - cfg['warmup_epochs'])
            return cfg['eta_min']/rate + (1-cfg['eta_min']/rate)*(1+math.cos(math.pi*progress))/2
        return factor
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(g['lr']) for g in optimizer.param_groups])


def checkpoint(path, cfg, model, criterion, optimizer, scheduler, epoch, step, best, history):
    payload = dict(role='student', model_state_dict=model.state_dict(), model_config=cfg['student_model'],
        aligner_state_dict=criterion.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        scheduler_state_dict=scheduler.state_dict(), epoch=int(epoch), global_step=int(step),
        best_val_rmse=float(best), history=history, horizons_min=[60], target_indices=[5],
        data_history_order='newest_first', protocol_sha256=sha(HERE / 'protocol.json'), code_sha256=code_hash(),
        teacher_sha256=cfg['teacher_sha256'], student_initialization_sha256=cfg['student_sha256'],
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate(),
        numpy_rng=torch.from_numpy(np.random.get_state()[1].astype(np.int64)), numpy_rng_pos=int(np.random.get_state()[2]))
    torch.save(payload, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def seed_everything(cfg):
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    random.seed(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def smoke(cfg, device):
    from torch.utils.data._utils.collate import default_collate
    seed_everything(cfg)
    payload = read_cache(cfg)
    dataset = base.Dataset60(cfg, 'train')
    images, history, target, indices = base.move(default_collate([dataset[i] for i in range(4)]), device)
    dataset.close()
    teacher, student = model_for(cfg, 'teacher').to(device), model_for(cfg, 'student').to(device)
    tc, sc = TemporalFeatureCapture(teacher, 'teacher'), TemporalFeatureCapture(student, 'student')
    fixed = {k:v.detach().clone() for k,v in teacher.state_dict().items()}
    teacher.eval()
    with torch.no_grad():
        live, tf = tc(images, history)
    errors = {}
    for key, actual in [('prediction',live), *[(key,tf[key]) for key in KEYS]]:
        expected = payload[key][:4].to(device)
        torch.testing.assert_close(actual, expected, atol=.02, rtol=2e-5)
        errors[key] = float((actual-expected).abs().max())
    student.eval()
    with torch.no_grad():
        direct = student(images, history)[0]
        captured = sc(images, history)[0]
        torch.testing.assert_close(direct, captured, rtol=0, atol=0)
    student.train()
    criterion = objective(cfg, payload['metadata'], device)
    optimizer, scheduler = optimizer_for(cfg, student, criterion)
    before = student.predictor[-1].weight.detach().clone()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train_bf16']):
        prediction, sf = sc(images, history)
    losses = criterion(prediction, target, live, sf, tf)
    # Every requested KD component must actually train the student, including
    # both temporal branches and both local token projectors.
    probes = [('raad',prediction), ('image_relation',sf['image']),
              ('image_ot',sf['image_tokens']), ('ghi_ot',sf['ghi_tokens'])]
    if cfg['image_cosine_weight']:
        probes.append(('image_cosine',sf['image']))
    norms = {}
    for key, feature in probes:
        gradient = torch.autograd.grad(losses[key], feature, retain_graph=True)[0]
        norms[key] = float(gradient.abs().sum())
        assert norms[key] > 0 and torch.isfinite(gradient).all(), key
    losses['loss'].backward()
    for name, module in criterion.micro.items():
        assert sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None) > 0, name
    torch.nn.utils.clip_grad_norm_([*student.parameters(), *criterion.parameters()], cfg['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(before, student.predictor[-1].weight)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(value, fixed[k]) for k,value in teacher.state_dict().items())
    temp = HERE / 'smoke_checkpoint.pt'
    checkpoint(temp, cfg, student, criterion, optimizer, scheduler, 1, 1, 1., [])
    saved = load(temp)
    replica = model_for(cfg, 'student', initialize=False)
    replica.load_state_dict(saved['model_state_dict'], strict=True)
    criterion.load_state_dict(saved['aligner_state_dict'], strict=True)
    temp.unlink()
    save_json(HERE / 'smoke.json', dict(passed=True, formal_result=False, real_train_samples=4,
        live_cache_max_error=errors, KD_gradient_norms=norms, teacher_frozen_unchanged=True,
        feature_capture_predictions_unchanged=True, full_checkpoint_roundtrip=True,
        teacher_token_count=int(tf['ghi_tokens'].shape[1]), student_token_count=cfg['latent_tokens'],
        loss_terms={k:float(v.detach()) for k,v in losses.items()}, time=now(), code_sha256=code_hash()))
    tc.close()
    sc.close()
    print('SMOKE passed: frozen teacher, live/cache equality, all KD gradients, 3-to-4 OT, full checkpoint', flush=True)


def train(cfg, device):
    seed_everything(cfg)
    out = directory(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'status.json').exists() and json.loads((out / 'status.json').read_text())['status'] == 'completed':
        return
    payload = read_cache(cfg)
    criterion = objective(cfg, payload['metadata'], device)
    model = model_for(cfg, 'student').to(device)
    capture = TemporalFeatureCapture(model, 'student')
    cache = {k:payload[k].to(device) for k in ('prediction', *KEYS)}
    lookup = torch.full((int(payload['indices'].max())+1,), -1, dtype=torch.int64)
    lookup[payload['indices']] = torch.arange(len(payload['indices']))
    optimizer, scheduler = optimizer_for(cfg, model, criterion)
    validation = base.loader(cfg, 'val')
    identity = dict(run_id=out.name, seed=cfg['seed'], horizons_min=[60], target_indices=[5],
        physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), teacher_checkpoint=cfg['teacher_checkpoint'],
        teacher_sha256=cfg['teacher_sha256'], student_initialization=cfg['student_initialization_mode'],
        student_initialization_sha256=cfg['student_sha256'], teacher_frozen=True,
        student_parameters=sum(p.numel() for p in model.parameters()),
        training_only_aligner_parameters=sum(p.numel() for p in criterion.parameters()),
        epochs=cfg['epochs'], protocol_sha256=sha(HERE / 'protocol.json'), code_sha256=code_hash(),
        losses={key:cfg[key] for key in ('output_weight','image_cosine_weight','image_relation_weight','micro_weight')})
    save_json(out / 'run.json', identity)
    start, step, history, best = 1, 0, [], float('inf')
    if (out / 'last.pt').exists():
        saved = load(out / 'last.pt')
        assert saved['protocol_sha256'] == sha(HERE / 'protocol.json') and saved['code_sha256'] == code_hash()
        model.load_state_dict(saved['model_state_dict'], strict=True)
        criterion.load_state_dict(saved['aligner_state_dict'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        random.setstate(saved['python_rng'])
        np.random.set_state(('MT19937',saved['numpy_rng'].numpy().astype(np.uint32),saved['numpy_rng_pos'],0,0.))
        start, step, best, history = saved['epoch']+1, saved['global_step'], saved['best_val_rmse'], saved['history']
    else:
        p,y,indices,persistence,best = base.forecast(model, validation, device)
        checkpoint(out / 'last.pt', cfg, model, criterion, optimizer, scheduler, 0, 0, best, [])
        shutil.copy2(out / 'last.pt', out / 'best.pt')
        np.savez_compressed(out / 'validation_best.npz', prediction=p, target=y, indices=indices)
        save_json(out / 'initial_validation.json', dict(epoch=0, val_rmse_Wm2=best, time=now()))
        print(f'INITIAL epoch0 valRMSE={best:.6f}; eligible for best selection', flush=True)
    for epoch in range(start, cfg['epochs']+1):
        begin = time.monotonic()
        model.train()
        criterion.train()
        sums, count = {}, 0
        batches = base.loader(cfg, 'train', epoch)
        for n, batch in enumerate(batches, 1):
            images, ghi, target, indices = base.move(batch, device)
            rows = lookup[indices].to(device)
            assert (rows >= 0).all()
            tf = {k:cache[k][rows] for k in KEYS}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['train_bf16']):
                prediction, sf = capture(images, ghi)
            values = criterion(prediction, target, cache['prediction'][rows], sf, tf)
            assert torch.isfinite(values['loss'])
            values['loss'].backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *criterion.parameters()], cfg['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            count += len(target)
            for k,v in values.items():
                sums[k] = sums.get(k,0.) + float(v.detach()) * len(target)
            if n == 1 or n % 50 == 0:
                print(f'EPOCH {epoch}/{cfg["epochs"]} batch {n}/{len(batches)} step={step} loss={float(values["loss"].detach()):.6f} true={float(values["true"].detach()):.6f} RAAD={float(values["raad"].detach()):.6f} OT={float(values["micro"].detach()):.6f}', flush=True)
                save_json(out / 'status.json', {**identity,'status':'training','epoch':epoch,'batch':n,'global_step':step,'updated':now()})
        batches.dataset.close()
        p,y,indices,persistence,rmse = base.forecast(model, validation, device)
        row = {**{'epoch':int(epoch),'global_step':int(step)}, **{f'train_{k}':v/count for k,v in sums.items()},
            'val_rmse_Wm2':rmse,'head_lr':optimizer.param_groups[0]['lr'],'seconds':time.monotonic()-begin}
        improved = rmse < best
        if improved:
            best = rmse
        scheduler.step()
        history.append(row)
        checkpoint(out / 'last.pt', cfg, model, criterion, optimizer, scheduler, epoch, step, best, history)
        if improved:
            shutil.copy2(out / 'last.pt', out / 'best.pt')
            np.savez_compressed(out / 'validation_best.npz', prediction=p, target=y, indices=indices)
        write_csv(out / 'history.csv', history)
        print(f'EPOCH_DONE {epoch}/{cfg["epochs"]} step={step} valRMSE={rmse:.6f} best={best:.6f} seconds={row["seconds"]:.1f}', flush=True)
    capture.close()
    validation.dataset.close()
    selected = load(out / 'best.pt')
    save_json(out / 'status.json', {**identity,'status':'completed','epochs_completed':len(history),
        'actual_optimizer_updates':step,'selected_epoch':selected['epoch'],'best_val_rmse':best,
        'checkpoint_sha256':sha(out / 'best.pt'),'finished':now()})


def evaluate(cfg, device):
    out = directory(cfg)
    assert json.loads((out / 'status.json').read_text())['status'] == 'completed'
    saved = load(out / 'best.pt')
    assert saved['protocol_sha256'] == sha(HERE / 'protocol.json')
    model = model_for(cfg, 'student', initialize=False).to(device)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    batches = base.loader(cfg, 'test')
    p,y,indices,persistence,rmse = base.forecast(model, batches, device)
    batches.dataset.close()
    np.testing.assert_array_equal(indices, cfg['splits']['test']['indices'])
    stamps = cfg['splits']['test']['timestamps']
    np.savez_compressed(out / 'test_predictions.npz', prediction=p,target=y,indices=indices,
                        persistence=persistence,timestamps=stamps,horizons_min=[60])
    write_csv(out / 'test_predictions_60min.csv', [dict(run_id=out.name,seed=cfg['seed'],h5_index=int(i),
        origin_timestamp=t,target_timestamp_60=str(datetime.fromisoformat(t)+timedelta(minutes=60)),
        pred_60_Wm2=float(a[0]),true_60_Wm2=float(b[0]),persistence_Wm2=float(c[0]),valid_60=int(np.isfinite(b[0])))
        for i,t,a,b,c in zip(indices,stamps,p,y,persistence)])
    valid = np.isfinite(y[:,0])
    pred,truth,persist = p[valid,0].astype(float),y[valid,0].astype(float),persistence[valid,0].astype(float)
    error = pred-truth
    metrics = dict(samples=int(valid.sum()),horizon_min=60,RMSE_Wm2=rmse,MAE_Wm2=float(abs(error).mean()),
        Bias_Wm2=float(error.mean()),nRMSE_percent=float(100*rmse/abs(truth).mean()),
        R2=float(1-(error**2).sum()/((truth-truth.mean())**2).sum()),
        persistence_RMSE_Wm2=float(np.sqrt(((persist-truth)**2).mean())),selected_epoch=saved['epoch'],
        checkpoint_sha256=sha(out / 'best.pt'))
    save_json(out / 'test_metrics.json', metrics)
    rows = [{'model':'new_tri_KD',**metrics}]
    for prefix,label in [('T_TRANSFORMER_H60','teacher_Transformer'),('S_SMALL_LMPNET_H60','student_supervised_LMPNet')]:
        rows.append({'model':label,**json.loads((PREVIOUS / 'runs' / f'{prefix}_seed2026/test_metrics.json').read_text())})
    # Keep a consistent schema despite optional legacy metric fields.
    fields = list(rows[0])
    write_csv(HERE / 'results.csv', [{k:row.get(k,'') for k in fields} for row in rows])
    print('FINAL ' + json.dumps(metrics), flush=True)


def pipeline(cfg, device):
    seed_everything(cfg)
    save_json(HERE / 'pipeline_status.json', dict(status='running',gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),started=now()))
    cache_teacher(cfg, device)
    smoke(cfg, device)
    torch.cuda.empty_cache()
    train(cfg, device)
    torch.cuda.empty_cache()
    evaluate(cfg, device)
    save_json(HERE / 'pipeline_status.json', dict(status='completed',gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),finished=now()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','cache','smoke','train','evaluate','pipeline'],default='pipeline')
    parser.add_argument('--initialization',choices=['supervised-best','visual-only'])
    parser.add_argument('--image-mode',choices=['cosine-affinity','affinity-only'])
    args = parser.parse_args()
    HERE.mkdir(parents=True,exist_ok=True)
    # The project resides on NFS without flock support; lock on local /tmp.
    lock_name = hashlib.sha256(str(HERE).encode()).hexdigest()[:16]
    with Path(f'/tmp/solar_tri_distill_{lock_name}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = prepare(args.initialization,args.image_mode)
        if args.stage == 'prepare':
            print('PREPARED ' + str(HERE / 'protocol.json'),flush=True)
            return
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        device = torch.device('cuda:0')
        try:
            {'cache':cache_teacher,'smoke':smoke,'train':train,'evaluate':evaluate,'pipeline':pipeline}[args.stage](cfg,device)
        except Exception as error:
            save_json(HERE / 'pipeline_status.json',dict(status='failed',error=repr(error),time=now()))
            raise


if __name__ == '__main__':
    main()
