#!/usr/bin/env python3
"""Fresh H120 teacher/supervised student, then frozen-teacher full student KD."""
import argparse
import copy
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

os.environ.setdefault('HDF5_USE_FILE_LOCKING','FALSE')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import yaml
from solar_kd.h120_transfer import (SingleHorizonDataset,build_model,training_scales,
    validate_horizon,metrics,export_predictions,build_targets,load_ghi)
from solar_kd.batch_diversity import make_batch_diversity_sampler
from solar_kd.nrmse_control import NRMSEControlLoss
from solar_kd.tri_distillation import TemporalFeatureCapture
from solar_kd.tri_distillation_ablation import StructuralAblationLoss

CONFIG = ROOT/'configs/folsom_single_horizon_transfer_h120.yaml'
JOBS = ('teacher_sup','student_sup_shuffle','student_kd_shuffle')
PREFIXES = dict(teacher_sup='T_TRANSFORMER_H120',student_sup_shuffle='S_SUP_SHUFFLE_H120',
                student_kd_shuffle='S_KD_SHUFFLE_H120')
KEYS = ('image','image_tokens','ghi_tokens')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()


def save_json(path,value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def sources():
    return [Path(__file__),CONFIG]+[ROOT/'src/solar_kd'/name for name in
        ('h120_transfer.py','single_horizon_transfer.py','batch_diversity.py','nrmse_control.py','tri_distillation.py',
         'tri_distillation_ablation.py','temporal_replacements.py','models.py','data.py','vendor/dsd_lmpnet.py')]


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT))+sha(p) for p in sources()).encode()).hexdigest()


def fingerprint(module):
    h = hashlib.sha256()
    for name,value in module.state_dict().items():
        value = value.detach().cpu().contiguous()
        h.update((name+str(value.shape)+str(value.dtype)).encode()); h.update(value.numpy().tobytes())
    return h.hexdigest()


def directory(job,cfg):
    return HERE/job/'runs'/f"{PREFIXES[job]}_seed{cfg['seed']}"


def seed(cfg):
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed']); random.seed(cfg['seed'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class SupervisedTeacherLoss(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.scale=cfg['point_scale']; self.delta=cfg['huber_delta_Wm2']

    def forward(self,prediction,target,*unused):
        valid = torch.isfinite(target)
        true = F.huber_loss(prediction.float()[valid],target[valid],delta=self.delta)/self.scale
        zero = prediction.float().sum()*0
        return dict(loss=true,true=true,raad=zero,image_relation=zero,image_cosine=zero,
                    micro=zero,image_ot=zero,ghi_ot=zero)


def criterion_for(cfg,job):
    if job=='teacher_sup': return SupervisedTeacherLoss(cfg)
    kd = job=='student_kd_shuffle'
    args = dict(point_scale=cfg['point_scale'],output_mse_scale=cfg['output_mse_scale'],
        reliability_scale=cfg.get('reliability_scale',[1.]),huber_delta=cfg['huber_delta_Wm2'],
        output_weight=cfg['output_weight'] if kd else 0.,image_cosine_weight=0.,
        image_relation_weight=cfg['image_relation_weight'] if kd else 0.,micro_weight=cfg['micro_weight'] if kd else 0.,
        gamma=cfg['gamma'],latent_tokens=cfg['latent_tokens'],epsilon=cfg['sinkhorn_epsilon'],iterations=cfg['sinkhorn_iterations'])
    return StructuralAblationLoss(**args) if kd else NRMSEControlLoss(**args,gt_mse_weight=0.,reliability_multiplier=1.)


def model_for(cfg,job,initialize=True):
    role = 'teacher' if job=='teacher_sup' else 'student'
    model = build_model(cfg,role,initialize)
    if initialize:
        reference = cfg['initialization_reference'][role]
        assert sha(reference['path'])==reference['sha256']
        if role=='student':
            official = load(reference['path'])
            for key,value in model.image_encoder.state_dict().items():
                assert torch.equal(value.cpu(),official['features.'+key]),key
    return model


def prepare():
    path = HERE/'protocol.json'
    if path.exists():
        cfg = json.loads(path.read_text()); validate_horizon(cfg)
        assert cfg['code_sha256']==code_hash(),'frozen experiment code changed'
        assert sha(cfg['target_file'])==cfg['target_file_sha256']
        assert sha(cfg['label_source_csv'])==cfg['label_source_sha256']
        return cfg
    selected = yaml.safe_load(CONFIG.read_text())
    source = ROOT/selected.pop('source_protocol'); old = json.loads(source.read_text())
    keys = ('batch_size','workers','head_lr','backbone_lr','weight_decay','warmup_epochs','eta_min',
        'gradient_clip','train_bf16','huber_delta_Wm2','dataset','local_mirror','splits',
        'teacher_model','student_model','initialization_reference')
    cfg = {key:copy.deepcopy(old[key]) for key in keys}; cfg.update(selected)
    assert validate_horizon(cfg)==(120,None)
    cfg['teacher_model']['model_type']='single_horizon_transformer_teacher'
    cfg['student_model']['model_type']='single_horizon_lmpnet_student'
    cfg['target_file']=str(HERE/'data/targets_120min.npz')
    splits,scales,label_audit=build_targets(cfg,cfg['label_source_csv'],cfg['target_file'])
    cfg['splits']=splits; cfg.update(scales)
    cfg.update(source_protocol=str(source),source_protocol_sha256=sha(source),code_sha256=code_hash(),created=now(),
        target_file_sha256=sha(cfg['target_file']),label_source_sha256=sha(cfg['label_source_csv']),
        normalization='100*RMSE/mean(abs(labels)) on each evaluation split',
        split_policy='Original split/input IDs; exact source GHI at t+120; drop missing targets and purge complete [-30,+120] windows at original date boundaries',
        target_description='External GHI CSV exact timestamp join; target_indices=[null], NOT an HDF5 column or row offset',
        selection='Minimum FP32 validation nRMSE including epoch0; 30 full epochs; test once after selection',
        initialization='Official DINOv2/MobileNet visual weights only; fresh temporal/fusion/single-head regressors',
        teacher_policy='Original block sampler, frozen DINOv2 backbone; supervised temporal/fusion/head training',
        student_policy='Both supervised and full-KD students use identical matched sample shuffle and initialization',
        distillation_policy='New frozen H120 teacher; train-only H120 cache/tau/scales; RAAD1+Affinity.05+imageOT.05+GHIOT.05',
        history_normalizer='Retain fixed train-only input normalizer from the H60 source protocol; no validation/test fit',
        validation_denominator_Wm2=label_audit['val']['denominator_Wm2'],label_audit=label_audit,
        test_policy='No test-based model selection or changes',actual_dataset_at_prepare=cfg['dataset'])
    audits = {}
    for job in JOBS:
        seed(cfg); criterion=criterion_for(cfg,job); model=model_for(cfg,job)
        audits[job] = dict(initial_state_sha256=fingerprint(model),
            post_initialization_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())
        del criterion,model
    assert audits[JOBS[1]]==audits[JOBS[2]]
    assert audits[JOBS[1]]['initial_state_sha256']==old['expected_student_initial_state_sha256']
    assert audits[JOBS[1]]['post_initialization_rng_sha256']==old['expected_post_initialization_torch_rng_sha256']
    cfg['initialization_audit']=audits
    save_json(path,cfg); save_json(HERE/'label_audit.json',label_audit)
    for source_file in sources():
        dest=HERE/'code_snapshot'/source_file.relative_to(ROOT); dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source_file,dest)
    print('PREPARED H120: exact external t+120 targets; fresh models; matched student initializers; scales='+
          json.dumps({key:cfg[key] for key in ('point_scale','output_mse_scale')}),flush=True)
    print('LABEL_AUDIT '+json.dumps(label_audit),flush=True)
    return cfg


def loader(cfg,split,epoch=0,ordered=False):
    dataset = SingleHorizonDataset(cfg,split)
    training = split=='train' and not ordered
    epoch_seed = cfg['seed']+epoch*1009
    sampler = make_batch_diversity_sampler(dataset,mode=cfg['sampling'],batch_size=cfg['batch_size'],
        block_size=512,seed=epoch_seed) if training else None
    return DataLoader(dataset,batch_size=cfg['batch_size'],sampler=sampler,shuffle=False,
        num_workers=cfg['workers'],pin_memory=True,drop_last=training,
        generator=torch.Generator().manual_seed(epoch_seed),**({'prefetch_factor':2} if cfg['workers'] else {}))


def move(batch,device):
    images,history,target,indices = batch
    return images.to(device).float().mul_(1/255),history.to(device).float(),target.to(device).float(),indices


def optimizer_for(cfg,model,criterion):
    head = [p for name,p in model.named_parameters() if p.requires_grad and not name.startswith('image_encoder.')]
    backbone = [p for name,p in model.named_parameters() if p.requires_grad and name.startswith('image_encoder.')]
    optimizer = torch.optim.AdamW([dict(params=head+list(criterion.parameters()),lr=cfg['head_lr']),
        dict(params=backbone,lr=cfg['backbone_lr'])],weight_decay=cfg['weight_decay'])
    def schedule(rate):
        def factor(epoch):
            if epoch<cfg['warmup_epochs']: return .1+.9*epoch/cfg['warmup_epochs']
            progress=(epoch-cfg['warmup_epochs'])/max(1,cfg['epochs']-cfg['warmup_epochs'])
            return cfg['eta_min']/rate+(1-cfg['eta_min']/rate)*(1+math.cos(math.pi*progress))/2
        return factor
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,[schedule(g['lr']) for g in optimizer.param_groups])


def checkpoint(path,cfg,model,criterion,optimizer,scheduler,epoch,step,best,history):
    numpy_state = np.random.get_state()
    payload = dict(job=cfg['job'],role=cfg['role'],horizons_min=[120],target_indices=[None],
        model_state_dict=model.state_dict(),model_config=cfg[cfg['role']+'_model'],aligner_state_dict=criterion.state_dict(),
        optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
        epoch=int(epoch),global_step=int(step),best_val_rmse=float(best),history=history,
        protocol_sha256=sha(HERE/cfg['job']/'protocol.json'),code_sha256=code_hash(),
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),
        numpy_rng=torch.from_numpy(numpy_state[1].astype(np.int64)),numpy_rng_pos=int(numpy_state[2]),
        numpy_rng_has_gauss=int(numpy_state[3]),numpy_rng_cached_gaussian=float(numpy_state[4]))
    temp=path.with_suffix('.tmp'); torch.save(payload,temp); temp.replace(path)


def forecast(cfg,model,split,device):
    batches=loader(cfg,split); model.eval(); chunks=[[],[],[],[]]
    with torch.inference_mode():
        for batch in batches:
            images,history,target,indices=move(batch,device); prediction,_=model(images,history)
            assert prediction.shape==target.shape and prediction.shape[1]==1
            for bucket,value in zip(chunks,(prediction.float().cpu().numpy(),target.cpu().numpy(),indices.numpy(),history[:,-1:].cpu().numpy())):
                bucket.append(value)
    batches.dataset.close(); p,y,indices,persistence=[np.concatenate(v) for v in chunks]
    m=metrics(p,y,persistence)
    print(f'METRIC {cfg["job"]} split={split} horizon=120 nRMSE={m["nRMSE_percent"]:.6f}% RMSE={m["RMSE_Wm2"]:.6f}',flush=True)
    return p,y,indices,persistence,m


def read_cache(common):
    path=HERE/'cache/teacher_train_120min.pt'; payload=load(path); metadata=payload['metadata']
    assert validate_horizon(metadata)==(120,None)
    assert metadata['common_protocol_sha256']==sha(HERE/'protocol.json')
    assert metadata['teacher_sha256']==sha(directory('teacher_sup',common)/'best.pt')
    np.testing.assert_array_equal(payload['indices'].numpy(),common['splits']['train']['indices'])
    for key in ('prediction',*KEYS): assert torch.isfinite(payload[key]).all()
    return payload


def cache_teacher(common,device):
    seed(common)  # Match FP32 validation: deterministic kernels and TF32 disabled.
    if (HERE/'cache/teacher_train_120min.pt').exists(): read_cache(common); return
    teacher_path=directory('teacher_sup',common)/'best.pt'; saved=load(teacher_path)
    assert validate_horizon(saved)==(120,None)
    model=model_for(common,'teacher_sup',False).to(device)
    model.load_state_dict(saved['model_state_dict'],strict=True); model.requires_grad_(False).eval()
    capture=TemporalFeatureCapture(model,'teacher')
    cfg=dict(common,sampling='block'); batches=loader(cfg,'train',ordered=True)
    chunks={key:[] for key in ('prediction','indices',*KEYS)}; abs_error=0.; count=0
    with torch.inference_mode():
        for n,batch in enumerate(batches,1):
            images,history,target,indices=move(batch,device); prediction,features=capture(images,history)
            chunks['prediction'].append(prediction.cpu()); chunks['indices'].append(indices)
            for key in KEYS: chunks[key].append(features[key].float().cpu())
            abs_error+=float((prediction.double()-target.double()).abs().sum()); count+=len(target)
            if n==1 or n%50==0: print(f'H120 TEACHER_CACHE batch {n}/{len(batches)}',flush=True)
    batches.dataset.close(); capture.close()
    payload={key:torch.cat(values) for key,values in chunks.items()}
    metadata=dict(horizons_min=[120],target_indices=[None],teacher_sha256=sha(teacher_path),
        common_protocol_sha256=sha(HERE/'protocol.json'),samples=count,reliability_scale=[max(abs_error/count,1e-6)],
        output_mse_scale=common['output_mse_scale'],dtype='float32',created=now(),
        shapes={key:list(payload[key].shape) for key in ('prediction',*KEYS)})
    payload['metadata']=metadata
    path=HERE/'cache/teacher_train_120min.pt'; path.parent.mkdir(exist_ok=True)
    temp=path.with_suffix('.tmp'); torch.save(payload,temp); temp.replace(path)
    save_json(HERE/'cache/metadata.json',metadata); read_cache(common)
    print('H120 TEACHER_CACHE complete '+json.dumps(metadata),flush=True)
    del model,capture,payload; torch.cuda.empty_cache()


def prepare_role(common,job):
    path=HERE/job/'protocol.json'
    if path.exists():
        cfg=json.loads(path.read_text()); assert cfg['code_sha256']==code_hash(); validate_horizon(cfg)
        return cfg
    cfg=copy.deepcopy(common); teacher=job=='teacher_sup'; kd=job=='student_kd_shuffle'
    cfg.update(job=job,role='teacher' if teacher else 'student',sampling='block' if teacher else 'sample',
        common_protocol_sha256=sha(HERE/'protocol.json'),created=now(),prediction_kd=kd,
        output_weight=common['output_weight'] if kd else 0.,image_relation_weight=common['image_relation_weight'] if kd else 0.,
        micro_weight=common['micro_weight'] if kd else 0.,reliability_scale=[1.])
    if kd:
        payload=read_cache(common); cfg['reliability_scale']=payload['metadata']['reliability_scale']
        cfg['teacher_checkpoint']=str(directory('teacher_sup',common)/'best.pt')
        cfg['teacher_sha256']=payload['metadata']['teacher_sha256']
        cfg['teacher_cache_sha256']=sha(HERE/'cache/teacher_train_120min.pt')
    save_json(path,cfg)
    return cfg


def smoke(cfg,device):
    job=cfg['job']; seed(cfg); criterion=criterion_for(cfg,job).to(device); model=model_for(cfg,job).to(device)
    expected=cfg['initialization_audit'][job]
    assert fingerprint(model)==expected['initial_state_sha256']
    assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()==expected['post_initialization_rng_sha256']
    data=SingleHorizonDataset(cfg,'train')
    from torch.utils.data._utils.collate import default_collate
    images,history,target,indices=move(default_collate([data[i] for i in range(4)]),device); data.close()
    lookup=load_ghi(cfg['label_source_csv'])
    stamps=np.asarray(cfg['splits']['train']['timestamps'][:4],dtype='datetime64[s]')
    expected_y=np.asarray([lookup[t+np.timedelta64(120,'m')] for t in stamps])
    np.testing.assert_array_equal(target.cpu().numpy()[:,0],expected_y)

    capture=TemporalFeatureCapture(model,cfg['role']); model.train()
    optimizer,scheduler=optimizer_for(cfg,model,criterion); before=model.predictor[-1].weight.detach().clone()
    kd=job=='student_kd_shuffle'; payload=read_cache(cfg) if kd else None
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['train_bf16']): prediction,sf=capture(images,history)
        tf={key:payload[key][:4].to(device) for key in KEYS} if kd else {}
        teacher=payload['prediction'][:4].to(device) if kd else torch.zeros_like(target)
        losses=criterion(prediction,target,teacher,sf,tf)
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_([*model.parameters(),*criterion.parameters()],cfg['gradient_clip'],error_if_nonfinite=True)
        optimizer.step()
    assert not torch.equal(before,model.predictor[-1].weight)
    if cfg['role']=='teacher': assert all(not p.requires_grad and p.grad is None for p in model.image_encoder.parameters())
    if not kd: assert all(losses[key].item()==0 for key in ('raad','image_relation','micro'))
    else: assert all(p.grad is not None for p in criterion.micro.parameters())
    path=HERE/job/'smoke.pt'; checkpoint(path,cfg,model,criterion,optimizer,scheduler,1,4,1.,[])
    saved=load(path); assert validate_horizon(saved)==(120,None)
    replica=model_for(cfg,job,False); replica.load_state_dict(saved['model_state_dict'],strict=True)
    assert fingerprint(replica)==fingerprint(model); path.unlink(); capture.close()
    save_json(HERE/job/'smoke.json',dict(passed=True,formal_result=False,external_exact_120min_target_verified=True,
        horizons_min=[120],target_indices=[None],initialization_matches_expected=True,checkpoint_roundtrip=True,
        real_data_backward=True,losses={key:float(value.detach()) for key,value in losses.items()},time=now()))
    print(f'SMOKE H120 {job} passed',flush=True)


def train(cfg,device):
    job=cfg['job']; out=directory(job,cfg); out.mkdir(parents=True,exist_ok=True)
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text())['status']=='completed': return
    seed(cfg); criterion=criterion_for(cfg,job).to(device); model=model_for(cfg,job).to(device)
    assert fingerprint(model)==cfg['initialization_audit'][job]['initial_state_sha256']
    capture=TemporalFeatureCapture(model,cfg['role']); optimizer,scheduler=optimizer_for(cfg,model,criterion)
    kd=job=='student_kd_shuffle'; cache=None
    if kd:
        payload=read_cache(cfg); assert sha(HERE/'cache/teacher_train_120min.pt')==cfg['teacher_cache_sha256']
        cache={key:payload[key].to(device) for key in ('prediction',*KEYS)}
        lookup=torch.full((int(payload['indices'].max())+1,),-1,dtype=torch.int64)
        lookup[payload['indices']]=torch.arange(len(payload['indices']))
    identity=dict(run_id=out.name,job=job,role=cfg['role'],seed=cfg['seed'],horizons_min=[120],target_indices=[None],
        physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],sampling=cfg['sampling'],epochs=30,
        protocol_sha256=sha(HERE/job/'protocol.json'),code_sha256=code_hash(),
        student_initialization='visual-only' if cfg['role']=='student' else 'official DINOv2 backbone only',
        initial_state_sha256=cfg['initialization_audit'][job]['initial_state_sha256'],
        parameters=sum(p.numel() for p in model.parameters()),teacher_used_for_student=kd)
    save_json(out/'run.json',identity); start,step,history,best=1,0,[],float('inf')
    if (out/'last.pt').exists():
        saved=load(out/'last.pt'); assert validate_horizon(saved)==(120,None)
        assert saved['protocol_sha256']==identity['protocol_sha256'] and saved['code_sha256']==code_hash()
        model.load_state_dict(saved['model_state_dict']); criterion.load_state_dict(saved['aligner_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict']); scheduler.load_state_dict(saved['scheduler_state_dict'])
        torch.set_rng_state(saved['torch_rng']); torch.cuda.set_rng_state(saved['cuda_rng']); random.setstate(saved['python_rng'])
        np.random.set_state(('MT19937',saved['numpy_rng'].numpy().astype(np.uint32),saved['numpy_rng_pos'],
            saved['numpy_rng_has_gauss'],saved['numpy_rng_cached_gaussian']))
        start,step,history,best=saved['epoch']+1,saved['global_step'],saved['history'],saved['best_val_rmse']
    else:
        p,y,indices,_,m=forecast(cfg,model,'val',device); best=m['RMSE_Wm2']
        checkpoint(out/'last.pt',cfg,model,criterion,optimizer,scheduler,0,0,best,[])
        shutil.copy2(out/'last.pt',out/'best.pt'); np.savez_compressed(out/'validation_best.npz',prediction=p,target=y,indices=indices)
        save_json(out/'initial_validation.json',m)
    for epoch in range(start,cfg['epochs']+1):
        begin=time.monotonic(); model.train(); criterion.train(); sums={}; count=0
        batches=loader(cfg,'train',epoch)
        for n,batch in enumerate(batches,1):
            images,history_ghi,target,indices=move(batch,device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['train_bf16']): prediction,sf=capture(images,history_ghi)
            if kd:
                rows=lookup[indices].to(device); assert (rows>=0).all()
                teacher=cache['prediction'][rows]; tf={key:cache[key][rows] for key in KEYS}
            else: teacher=torch.zeros_like(target); tf={}
            losses=criterion(prediction,target,teacher,sf,tf); assert torch.isfinite(losses['loss'])
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(),*criterion.parameters()],cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step(); step+=1; count+=len(target)
            for key,value in losses.items(): sums[key]=sums.get(key,0.)+float(value.detach())*len(target)
            if n==1 or n%50==0:
                print(f'{job} EPOCH {epoch}/30 batch {n}/{len(batches)} step={step} loss={float(losses["loss"].detach()):.6f}',flush=True)
                save_json(out/'status.json',dict(**identity,status='training',epoch=epoch,batch=n,global_step=step,updated=now()))
        batches.dataset.close(); p,y,indices,_,m=forecast(cfg,model,'val',device)
        row=dict(epoch=epoch,global_step=step,**{'train_'+key:value/count for key,value in sums.items()},
            val_rmse_Wm2=m['RMSE_Wm2'],val_nRMSE_percent=m['nRMSE_percent'],seconds=time.monotonic()-begin)
        improved=m['RMSE_Wm2']<best
        if improved: best=m['RMSE_Wm2']
        scheduler.step(); history.append(row)
        checkpoint(out/'last.pt',cfg,model,criterion,optimizer,scheduler,epoch,step,best,history)
        if improved:
            shutil.copy2(out/'last.pt',out/'best.pt'); np.savez_compressed(out/'validation_best.npz',prediction=p,target=y,indices=indices)
        write_csv(out/'history.csv',history)
        print(f'{job} EPOCH_DONE {epoch}/30 step={step} val_nRMSE={m["nRMSE_percent"]:.6f}% best_RMSE={best:.6f} seconds={row["seconds"]:.1f}',flush=True)
    capture.close(); selected=load(out/'best.pt')
    save_json(out/'status.json',dict(**identity,status='completed',epochs_completed=len(history),actual_optimizer_updates=step,
        selected_epoch=selected['epoch'],best_val_rmse=best,checkpoint_sha256=sha(out/'best.pt'),finished=now()))


def evaluate(cfg,device):
    job=cfg['job']; out=directory(job,cfg)
    if (out/'test_metrics.json').exists(): return
    saved=load(out/'best.pt'); assert validate_horizon(saved)==(120,None)
    model=model_for(cfg,job,False).to(device); model.load_state_dict(saved['model_state_dict'])
    p,y,indices,persistence,m=forecast(cfg,model,'test',device)
    export_predictions(out,cfg,out.name,p,y,indices,persistence)
    m.update(horizon_min=120,target_index=None,selected_epoch=saved['epoch'],checkpoint_sha256=sha(out/'best.pt'))
    save_json(out/'test_metrics.json',m)
    with np.load(out/'validation_best.npz') as v:
        val=metrics(v['prediction'],v['target'],np.zeros_like(v['target']))
    save_json(out/'validation_metrics.json',dict(nRMSE_percent=val['nRMSE_percent'],selected_epoch=saved['epoch'],horizon_min=120))
    print('FINAL H120 '+job+' '+json.dumps(m),flush=True)


def job_pipeline(common,job):
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0'); status=HERE/job/'pipeline_status.json'
    if status.exists() and json.loads(status.read_text()).get('status')=='completed': return
    save_json(status,dict(status='running',job=job,gpu=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),started=now()))
    try:
        if job=='student_kd_shuffle': cache_teacher(common,device)
        cfg=prepare_role(common,job); smoke(cfg,device); torch.cuda.empty_cache()
        train(cfg,device); torch.cuda.empty_cache(); evaluate(cfg,device)
        save_json(status,dict(status='completed',job=job,gpu=os.environ['CUDA_VISIBLE_DEVICES'],finished=now()))
    except Exception as error:
        save_json(status,dict(status='failed',job=job,error=repr(error),time=now())); raise


def idle_gpus():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return [int(row[0]) for row in csv.reader(text.splitlines()) if int(row[1])<512 and int(row[2])<=5]


def collect(common):
    rows=[]; reference=None
    for job in JOBS:
        out=directory(job,common); state=json.loads((out/'status.json').read_text())
        assert state['epochs_completed']==30 and state['actual_optimizer_updates']==(len(common['splits']['train']['indices'])//common['batch_size'])*common['epochs']
        m=json.loads((out/'test_metrics.json').read_text()); v=json.loads((out/'validation_metrics.json').read_text())
        assert m['horizon_min']==120 and m['target_index'] is None and sha(out/'best.pt')==m['checkpoint_sha256']
        with np.load(out/'test_predictions.npz') as z: data=dict(z)
        if reference is None: reference=data
        for key in ('target','indices','timestamps','persistence'): np.testing.assert_array_equal(data[key],reference[key])
        assert abs(metrics(data['prediction'],data['target'],data['persistence'])['nRMSE_percent']-m['nRMSE_percent'])<1e-8
        rows.append(dict(job=job,validation_nRMSE_percent=v['nRMSE_percent'],test_nRMSE_percent=m['nRMSE_percent'],
            MAE_Wm2=m['MAE_Wm2'],RMSE_Wm2=m['RMSE_Wm2'],best_epoch=m['selected_epoch']))
    write_csv(HERE/'results.csv',rows)
    lines=['# 单头+120min：监督教师、随机监督学生、随机完整蒸馏学生','',
        '| 配置 | 验证nRMSE (%) | 测试nRMSE (%) | MAE | 最佳轮 |','|---|---:|---:|---:|---:|']
    for row in rows: lines.append(f"| {row['job']} | {row['validation_nRMSE_percent']:.4f} | {row['test_nRMSE_percent']:.4f} | {row['MAE_Wm2']:.3f} | {row['best_epoch']} |")
    lines+=['','三个模型均为30轮、seed2026；两学生同初始化和随机batch顺序。KD使用新120min教师和训练缓存；不继承30/60min预测权重。']
    (HERE/'results.md').write_text('\n'.join(lines)+'\n')
    save_json(HERE/'result_verification.json',dict(passed=True,horizon_min=120,target_index=None,models=3,predictions_aligned=True,time=now()))


def launch(common,gpus_arg):
    allowed=[int(v) for v in gpus_arg.split(',')] if gpus_arg else None
    if allowed is not None and (not 1<=len(allowed)<=2 or len(set(allowed))!=len(allowed)):
        raise ValueError('use one or two distinct GPUs')
    logs=HERE/'logs'; logs.mkdir(exist_ok=True); active={}; codes={}; mapping={}
    def status(phase):
        progress={}
        for job in JOBS:
            path=directory(job,common)/'status.json'; value=json.loads(path.read_text()) if path.exists() else {}
            progress[job]={key:value[key] for key in ('status','epoch','global_step','selected_epoch') if key in value}
        save_json(HERE/'pipeline_status.json',dict(status='running',phase=phase,max_gpus=2,processes=mapping,
            return_codes=codes,active_groups=list(active),progress=progress,updated=now()))
        print('PROGRESS '+json.dumps(progress),flush=True)
    def phase(jobs,name):
        pending=list(jobs)
        while pending or active:
            for job,(process,gpu) in list(active.items()):
                if process.poll() is not None:
                    codes[job]=process.returncode; del active[job]
                    print(f'FINISHED {job}: code={process.returncode}',flush=True)
            if any(codes.values()): pending=[]
            busy=[gpu for _,gpu in active.values()]
            free=[gpu for gpu in idle_gpus() if gpu not in busy and (allowed is None or gpu in allowed)]
            while pending and free and len(active)<2:
                job=pending.pop(0); gpu=free.pop(0)
                with (logs/f'{job}.log').open('a') as stream:
                    process=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--stage','job','--job',job],
                        stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=ROOT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),start_new_session=True)
                active[job]=(process,gpu); mapping[job]=dict(gpu=gpu,pid=process.pid,log=str(logs/f'{job}.log'))
                print(f'START {job}: GPU={gpu} PID={process.pid}',flush=True)
            status(name)
            if pending or active: time.sleep(20)
        if any(codes.values()):
            save_json(HERE/'pipeline_status.json',dict(status='failed',phase=name,return_codes=codes,processes=mapping,time=now()))
            raise RuntimeError('a job failed; checkpoints preserved; later phase not started')
    phase(JOBS[:2],'supervised_teacher_and_student')
    phase(JOBS[2:],'new_teacher_cache_then_full_KD')
    collect(common)
    save_json(HERE/'pipeline_status.json',dict(status='completed',max_gpus=2,processes=mapping,return_codes=codes,finished=now()))
    print('COMPLETE: all three H120 experiments; results.csv/results.md written',flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['prepare','job','launch'],default='launch')
    parser.add_argument('--job',choices=JOBS); parser.add_argument('--gpus'); args=parser.parse_args()
    name=hashlib.sha256((str(HERE)+str(args.job)).encode()).hexdigest()[:16]
    with Path('/tmp/solar_h120_'+name+'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); common=prepare()
        if args.stage=='prepare': return
        if args.stage=='job':
            if args.job is None: raise ValueError('--job required')
            job_pipeline(common,args.job)
        else: launch(common,args.gpus)


if __name__=='__main__': main()
