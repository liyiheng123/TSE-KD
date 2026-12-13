#!/usr/bin/env python3
"""Four matched H60 controls; no more than four independent single-GPU jobs."""
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / 'configs/folsom_nrmse_control_h60.yaml'
ABLATION_FILE = HERE.parent / 'tri_distill_h60_ablation/run.py'
spec = importlib.util.spec_from_file_location('nrmse_control_parent', ABLATION_FILE)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
import h5py
import numpy as np
import torch
import yaml
from solar_kd.nrmse_control import NRMSEControlLoss

tri = ab.tri
sha, now, save_json, write_csv = ab.sha, ab.now, ab.save_json, ab.write_csv
GROUPS = ('huber_sup', 'mixed_sup', 'huber_soft_raad', 'mixed_soft_raad')
ORIGINAL_FORECAST = tri.base.forecast
ORIGINAL_SOURCES = ab.sources()


def sources():
    return [Path(__file__), CONFIG, ROOT/'src/solar_kd/nrmse_control.py'] + ORIGINAL_SOURCES


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT))+sha(p) for p in sources()).encode()).hexdigest()


def directory(cfg):
    return HERE/cfg['group']/'runs'/f"S_{cfg['group'].upper()}_H60_seed{cfg['seed']}"


def objective(cfg, metadata, device):
    return NRMSEControlLoss(point_scale=cfg['point_scale'], output_mse_scale=metadata['output_mse_scale'],
        reliability_scale=metadata['reliability_scale'], huber_delta=cfg['huber_delta_Wm2'],
        output_weight=cfg['output_weight'], image_cosine_weight=0., image_relation_weight=0.,
        micro_weight=0., gamma=cfg['gamma'], latent_tokens=cfg['latent_tokens'],
        epsilon=cfg['sinkhorn_epsilon'], iterations=cfg['sinkhorn_iterations'],
        gt_mse_weight=cfg['gt_mse_weight'], reliability_multiplier=cfg['reliability_multiplier']).to(device)


def prepare(group):
    folder = HERE/group
    if (folder/'protocol.json').exists():
        cfg = json.loads((folder/'protocol.json').read_text())
        assert cfg['code_sha256'] == code_hash(), 'frozen experiment source changed'
        return cfg
    options = yaml.safe_load(CONFIG.read_text())
    reference_path = ROOT/options.pop('source_protocol')
    cfg = copy.deepcopy(json.loads(reference_path.read_text()))
    assert cfg['student_initialization_mode']=='visual-only' and cfg['inherited_student_selected_updates']==0
    chosen = options.pop('groups')[group]
    cfg.update(options)
    cfg.update(chosen)
    assert cfg['epochs']==30 and cfg['max_gpus']<=4
    assert sha(cfg['teacher_checkpoint'])==cfg['teacher_sha256']
    assert sha(cfg['student_checkpoint'])==cfg['student_sha256']
    cfg.update(group=group, created=now(), code_sha256=code_hash(),
        source_protocol=str(reference_path),source_protocol_sha256=sha(reference_path),
        prediction_kd=bool(cfg['output_weight']),confidence_weighting=bool(cfg['output_weight']),
        image_structure='disabled',temporal_alignment='disabled',
        loss='(1-alpha)*Huber25/train_persistence_Huber + alpha*MSE/train_persistence_MSE + output_weight*soft_RAAD',
        output_alignment='mean(exp(-abs(T-y)/(2*train_teacher_MAE))*(S-T)^2)/train_persistence_MSE; no renormalization',
        selection='minimum FP32 validation nRMSE (equivalent to RMSE on the same validation samples); epoch0 eligible; 30 full epochs',
        test_policy='test once after validation checkpoint selection; no test-based changes',
        initialization_control='construct historical OT projectors, frozen and unused, before the student to preserve exact historical RNG ordering',
        teacher_usage='read-only existing training cache; no teacher GPU forward in formal training',
        trainable_alignment_parameters=0)
    payload = ab.read_cache(cfg)
    tri.seed_everything(cfg)
    criterion = objective(cfg,payload['metadata'],torch.device('cpu'))
    student = ab.model_for(cfg,'student')
    assert all(not p.requires_grad for p in criterion.parameters())
    fingerprint = ab.fingerprint(student)
    assert fingerprint==cfg['expected_student_initial_state_sha256']
    rng_hash = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    assert rng_hash==cfg['expected_post_initialization_torch_rng_sha256']
    source=Path(cfg['local_mirror'])
    if not source.exists():
        source=Path(cfg['dataset'])
    with h5py.File(source,'r') as handle:
        ids=np.asarray(cfg['splits']['val']['indices'])
        values=handle['val/irradiance_pred'][:].astype(np.float32)[ids,5].astype(float)
    cfg['validation_nrmse_denominator_Wm2']=float(np.abs(values[np.isfinite(values)]).mean())
    cfg['normalization']='nRMSE_percent=100*RMSE/mean(abs(labels)) on each evaluation split'
    cfg['effective_reliability_scale_Wm2']=(np.asarray(payload['metadata']['reliability_scale'])*cfg['reliability_multiplier']).tolist()
    cfg['supervised_mse_scale']=payload['metadata']['output_mse_scale']
    save_json(folder/'protocol.json',cfg)
    save_json(folder/'initialization_audit.json',dict(passed=True,initial_state_sha256=fingerprint,
        post_initialization_rng_sha256=rng_hash,exact_match_to_historical_KD=True,
        inherited_forecast_updates=0,trainable_alignment_parameters=0))
    for path in sources():
        dest=folder/'code_snapshot'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
    print(f'PREPARED {group}: alpha={cfg["gt_mse_weight"]} output={cfg["output_weight"]} tau={cfg["effective_reliability_scale_Wm2"]} init={fingerprint}',flush=True)
    return cfg


def bind(cfg):
    tri.HERE=HERE/cfg['group']
    tri.directory,tri.code_hash=directory,code_hash
    tri.read_cache,tri.objective,tri.model_for=ab.read_cache,objective,ab.model_for

    def forecast(model,batches,device):
        result=ORIGINAL_FORECAST(model,batches,device)
        y=result[1].astype(float)
        norm=float(np.abs(y[np.isfinite(y)]).mean())
        print(f'METRIC split={batches.dataset.split} nRMSE={100*result[-1]/norm:.6f}% RMSE={result[-1]:.6f} denominator={norm:.6f}',flush=True)
        return result

    tri.base.forecast=forecast


def smoke(cfg,device):
    from torch.utils.data._utils.collate import default_collate
    tri.seed_everything(cfg)
    payload=ab.read_cache(cfg)
    criterion=objective(cfg,payload['metadata'],device)
    model=ab.model_for(cfg,'student').to(device)
    data=tri.base.Dataset60(cfg,'train')
    images,history,target,indices=tri.base.move(default_collate([data[i] for i in range(4)]),device)
    data.close()
    torch.testing.assert_close(indices.cpu(),payload['indices'][:4])
    teacher=payload['prediction'][:4].to(device)
    model.train()
    optimizer,scheduler=tri.optimizer_for(cfg,model,criterion)
    before=model.predictor[-1].weight.detach().clone()
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['train_bf16']):
        prediction,_=model(images,history)
    losses=criterion(prediction,target,teacher,{},{})
    expected=(1-cfg['gt_mse_weight'])*losses['huber']+cfg['gt_mse_weight']*losses['mse']+cfg['output_weight']*losses['raad']
    torch.testing.assert_close(losses['loss'],expected)
    assert all(losses[key].item()==0 for key in ('image_cosine','image_relation','micro','image_ot','ghi_ot'))
    if cfg['output_weight']:
        gradient=torch.autograd.grad(losses['raad'],prediction,retain_graph=True)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
    else:
        assert losses['raad'].item()==0
        alternate=criterion(prediction,target,teacher+100000.,{},{})
        torch.testing.assert_close(losses['loss'],alternate['loss'])
    losses['loss'].backward()
    torch.nn.utils.clip_grad_norm_([*model.parameters(),*criterion.parameters()],cfg['gradient_clip'],error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(before,model.predictor[-1].weight)
    assert all(not p.requires_grad and p.grad is None for p in criterion.parameters())
    path=tri.HERE/'smoke_checkpoint.pt'
    tri.checkpoint(path,cfg,model,criterion,optimizer,scheduler,1,1,1.,[])
    saved=tri.load(path)
    replica=ab.original_model_for(cfg,'student',initialize=False)
    replica.load_state_dict(saved['model_state_dict'],strict=True)
    criterion.load_state_dict(saved['aligner_state_dict'],strict=True)
    path.unlink()
    save_json(tri.HERE/'smoke.json',dict(passed=True,formal_result=False,group=cfg['group'],
        exact_initialization=True,real_data_backward_step=True,checkpoint_roundtrip=True,
        structural_losses_zero=True,teacher_cache_sha256=cfg['teacher_cache_sha256'],
        losses={k:float(v.detach()) for k,v in losses.items()},time=now()))
    print(f'SMOKE {cfg["group"]} passed',flush=True)


def pipeline(cfg):
    bind(cfg)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('each experiment must see exactly one CUDA GPU')
    device=torch.device('cuda:0')
    status=tri.HERE/'pipeline_status.json'
    if status.exists() and json.loads(status.read_text()).get('status')=='completed':
        return
    save_json(status,dict(status='running',group=cfg['group'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),started=now()))
    try:
        smoke(cfg,device)
        torch.cuda.empty_cache()
        tri.train(cfg,device)
        torch.cuda.empty_cache()
        ab.original_evaluate(cfg,device)
        out=directory(cfg)
        rows=list(csv.DictReader((out/'history.csv').open()))
        for row in rows:
            row['val_nRMSE_percent']=100*float(row['val_rmse_Wm2'])/cfg['validation_nrmse_denominator_Wm2']
        write_csv(out/'history.csv',rows)
        metrics=json.loads((out/'test_metrics.json').read_text())
        save_json(out/'validation_metrics.json',dict(nRMSE_percent=100*min([float(row['val_rmse_Wm2']) for row in rows]+[json.loads((out/'initial_validation.json').read_text())['val_rmse_Wm2']])/cfg['validation_nrmse_denominator_Wm2'],
            denominator_Wm2=cfg['validation_nrmse_denominator_Wm2'],selected_epoch=metrics['selected_epoch']))
        assert sha(cfg['teacher_cache_path'])==cfg['teacher_cache_sha256']
        save_json(status,dict(status='completed',group=cfg['group'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],finished=now(),test_nRMSE_percent=metrics['nRMSE_percent']))
    except Exception as error:
        save_json(status,dict(status='failed',group=cfg['group'],error=repr(error),time=now()))
        raise


def collect():
    rows=[]
    reference=None
    for group in GROUPS:
        cfg=prepare(group)
        out=directory(cfg)
        m=json.loads((out/'test_metrics.json').read_text())
        v=json.loads((out/'validation_metrics.json').read_text())
        state=json.loads((out/'status.json').read_text())
        assert state['epochs_completed']==30 and state['actual_optimizer_updates']==6930
        assert sha(out/'best.pt')==m['checkpoint_sha256']==state['checkpoint_sha256']
        with np.load(out/'test_predictions.npz') as loaded:
            data={k:loaded[k] for k in loaded.files}
        if reference is None:
            reference=data
        for key in ('indices','target','timestamps','persistence'):
            np.testing.assert_array_equal(data[key],reference[key])
        error=data['prediction'].astype(float)-data['target'].astype(float)
        nrmse=float(100*np.sqrt(np.mean(error**2))/np.abs(data['target'].astype(float)).mean())
        assert abs(nrmse-m['nRMSE_percent'])<1e-8
        rows.append(dict(group=group,alpha=cfg['gt_mse_weight'],output_weight=cfg['output_weight'],
            validation_nRMSE_percent=v['nRMSE_percent'],test_nRMSE_percent=nrmse,MAE_Wm2=m['MAE_Wm2'],
            RMSE_Wm2=m['RMSE_Wm2'],best_epoch=m['selected_epoch']))
    write_csv(HERE/'results.csv',rows)
    lines=['# 单头60min：监督目标×温和RAAD对照','',
        '四组seed2026、30轮，学生初始权重与初始化后随机数状态完全一致；教师冻结，仅使用原训练集缓存。按验证nRMSE选模，测试一次。','',
        '| 配置 | MSE比例 | 验证nRMSE (%) | 测试nRMSE (%) | MAE (W/m²) | 最佳轮 |','|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['group']} | {row['alpha']:.2f} | {row['validation_nRMSE_percent']:.4f} | {row['test_nRMSE_percent']:.4f} | {row['MAE_Wm2']:.3f} | {row['best_epoch']} |")
    lines+=['','nRMSE = 100×RMSE/mean(abs(该评估集真实值))。单训练种子，后续候选方案需多种子复核。']
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')
    save_json(HERE/'result_verification.json',dict(passed=True,groups=4,matched_initialization=True,metrics_recomputed=True,predictions_aligned=True,time=now()))


def idle_gpus():
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [int(row[0]) for row in csv.reader(query.splitlines()) if int(row[1])<512 and int(row[2])<=5]


def launch(gpus_arg):
    configs={group:prepare(group) for group in GROUPS}
    idle=idle_gpus()
    gpus=[int(gpu) for gpu in gpus_arg.split(',')] if gpus_arg else idle[:4]
    if not 1<=len(gpus)<=4 or len(set(gpus))!=len(gpus) or not set(gpus)<=set(idle):
        raise ValueError(f'require 1 to 4 distinct idle GPUs, available={idle}, requested={gpus}')
    logs=HERE/'logs'
    logs.mkdir(parents=True,exist_ok=True)
    pending=list(GROUPS)
    active={}
    codes={}
    mapping={}
    while pending or active:
        for group,(proc,gpu) in list(active.items()):
            if proc.poll() is not None:
                codes[group]=proc.returncode
                del active[group]
                print(f'FINISHED {group}: code={proc.returncode}',flush=True)
        if any(code!=0 for code in codes.values()):
            # Let any already-running authorized jobs finish; do not launch more.
            pending=[]
        free=[gpu for gpu in gpus if gpu not in [value[1] for value in active.values()]]
        while pending and free:
            group,gpu=pending.pop(0),free.pop(0)
            if gpu not in idle_gpus():
                raise RuntimeError(f'GPU {gpu} became busy before launch')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
            with (logs/f'{group}.log').open('a') as stream:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--stage','pipeline','--group',group],
                    stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=ROOT,start_new_session=True)
            active[group]=(proc,gpu)
            mapping[group]=dict(gpu=gpu,pid=proc.pid,log=str(logs/f'{group}.log'))
            save_json(HERE/group/'process.json',dict(**mapping[group],started=now()))
            print(f'START {group}: GPU={gpu} PID={proc.pid}',flush=True)
        states={}
        for group in GROUPS:
            path=directory(configs[group])/'status.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            states[group]={k:state[k] for k in ('status','epoch','global_step','selected_epoch') if k in state}
        save_json(HERE/'pipeline_status.json',dict(status='running',max_gpus=4,gpus=gpus,processes=mapping,
            active_groups=list(active),return_codes=codes,progress=states,updated=now()))
        print('PROGRESS '+json.dumps(states),flush=True)
        if active:
            time.sleep(20)
    if any(code!=0 for code in codes.values()):
        save_json(HERE/'pipeline_status.json',dict(status='failed',max_gpus=4,gpus=gpus,processes=mapping,return_codes=codes,time=now()))
        raise RuntimeError(f'experiment failed: {codes}')
    collect()
    save_json(HERE/'pipeline_status.json',dict(status='completed',max_gpus=4,gpus=gpus,processes=mapping,return_codes=codes,finished=now()))
    print('COMPLETE: all four controlled 30-epoch experiments; results.csv/results.md written',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','pipeline','launch'],default='launch')
    parser.add_argument('--group',choices=GROUPS)
    parser.add_argument('--gpus')
    args=parser.parse_args()
    name=hashlib.sha256((str(HERE)+str(args.group)).encode()).hexdigest()[:16]
    with Path(f'/tmp/solar_nrmse_control_{name}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='prepare':
            for group in ([args.group] if args.group else GROUPS):
                prepare(group)
        elif args.stage=='pipeline':
            if args.group is None:
                raise ValueError('--group is required')
            pipeline(prepare(args.group))
        else:
            launch(args.gpus)


if __name__=='__main__':
    main()
