#!/usr/bin/env python3
"""Two independent single-GPU leave-one-structure-out H60 experiments."""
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
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import torch
import yaml
from solar_kd.tri_distillation import TemporalFeatureCapture
from solar_kd.tri_distillation_ablation import StructuralAblationLoss

PARENT = HERE.parent / 'tri_distill_h60'
PARENT_RUNNER = PARENT / 'run.py'
CONFIG = ROOT / 'configs/folsom_tri_distill_h60_ablation.yaml'
GROUPS = ('no_image_affinity', 'no_micro_ot')
spec = importlib.util.spec_from_file_location('structural_ablation_parent', PARENT_RUNNER)
tri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tri)
sha, now, save_json, write_csv = tri.sha, tri.now, tri.save_json, tri.write_csv
parent_code_hash = tri.code_hash()
original_model_for, original_objective, original_evaluate = tri.model_for, tri.objective, tri.evaluate


def sources():
    return [Path(__file__), CONFIG, PARENT_RUNNER, tri.BASE_FILE] + [ROOT / 'src/solar_kd' / n for n in
        ('tri_distillation_ablation.py', 'tri_distillation.py', 'temporal_replacements.py',
         'vendor/dsd_lmpnet.py', 'models.py', 'data.py', 'engine.py')]


def code_hash():
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + sha(p) for p in sources()).encode()).hexdigest()


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        value = value.detach().cpu().contiguous()
        digest.update((name + str(value.shape) + str(value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def objective(cfg, metadata, device):
    return StructuralAblationLoss(point_scale=cfg['point_scale'], output_mse_scale=metadata['output_mse_scale'],
        reliability_scale=metadata['reliability_scale'], huber_delta=cfg['huber_delta_Wm2'],
        output_weight=cfg['output_weight'], image_cosine_weight=0., image_relation_weight=cfg['image_relation_weight'],
        micro_weight=cfg['micro_weight'], gamma=cfg['gamma'], latent_tokens=cfg['latent_tokens'],
        epsilon=cfg['sinkhorn_epsilon'], iterations=cfg['sinkhorn_iterations']).to(device)


def prepare(group):
    folder = HERE / group
    if (folder / 'protocol.json').exists():
        cfg = json.loads((folder / 'protocol.json').read_text())
        assert cfg['code_sha256'] == code_hash()
        return cfg
    parent = json.loads((PARENT / 'protocol.json').read_text())
    assert parent['code_sha256'] == parent_code_hash, 'parent source changed'
    assert json.loads((PARENT / 'pipeline_status.json').read_text())['status'] == 'completed'
    assert parent['student_initialization_mode'] == 'visual-only' and parent['inherited_student_selected_updates'] == 0
    assert parent['image_cosine_weight'] == 0 and parent['image_relation_weight'] == .05 and parent['micro_weight'] == .1
    cache_path = PARENT / 'cache/teacher_train.pt'
    reference = tri.load(cache_path)
    assert reference['metadata']['protocol_sha256'] == sha(PARENT / 'protocol.json')
    assert reference['metadata']['teacher_sha256'] == parent['teacher_sha256']
    np.testing.assert_array_equal(reference['indices'].numpy(), parent['splits']['train']['indices'])
    assert sha(parent['teacher_checkpoint']) == parent['teacher_sha256']
    assert sha(parent['student_checkpoint']) == parent['student_sha256']
    selected = yaml.safe_load(CONFIG.read_text())['groups'][group]
    cfg = copy.deepcopy(parent)
    cfg.update(selected)
    cfg.update(experiment='tri_distill_h60_ablation', group=group, created=now(), code_sha256=code_hash(),
        parent_protocol_sha256=sha(PARENT / 'protocol.json'), parent_full_code_sha256=parent_code_hash,
        parent_full_checkpoint_sha256=json.loads((PARENT / 'runs/S_TRI_KD_SMALL_LMPNET_H60_seed2026/status.json').read_text())['checkpoint_sha256'],
        teacher_cache_path=str(cache_path), teacher_cache_sha256=sha(cache_path),
        teacher_cache_parent_protocol_sha256=sha(PARENT / 'protocol.json'),
        selection='minimum FP32 validation H60 RMSE including epoch0; 30 full epochs, no early stopping',
        ablation_policy='one structural loss removed; GT=1 and RAAD=1 retained; both temporal branches removed together in no_micro_ot',
        initialization_control='construct same projectors before student, preserving exact initial state and torch RNG order of the completed full run',
        test_policy='test once after each independently frozen validation checkpoint; no test-based configuration changes')
    # Reconstruct the exact initializer ordering of the completed full run,
    # rather than starting from its trained student weights.
    tri.seed_everything(parent)
    full_criterion = original_objective(parent, reference['metadata'], torch.device('cpu'))
    full_student = original_model_for(parent, 'student')
    full_fingerprint = fingerprint(full_student)
    full_rng = torch.get_rng_state().clone()
    del full_criterion, full_student
    tri.seed_everything(cfg)
    ablated_criterion = objective(cfg, reference['metadata'], torch.device('cpu'))
    student = original_model_for(cfg, 'student')
    assert fingerprint(student) == full_fingerprint
    assert torch.equal(torch.get_rng_state(), full_rng)
    cfg['expected_student_initial_state_sha256'] = full_fingerprint
    cfg['expected_post_initialization_torch_rng_sha256'] = hashlib.sha256(full_rng.numpy().tobytes()).hexdigest()
    cfg['trainable_alignment_parameters'] = sum(p.numel() for p in ablated_criterion.parameters() if p.requires_grad)
    save_json(folder / 'protocol.json', cfg)
    save_json(folder / 'initialization_audit.json', dict(exact_initial_state_matches_full=True,
        torch_rng_order_matches_full=True, initial_state_sha256=full_fingerprint,
        inherited_forecast_updates=0, trainable_alignment_parameters=cfg['trainable_alignment_parameters']))
    for path in sources():
        dest = folder / 'code_snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    print(f'PREPARED {group}: image={cfg["image_relation_weight"]} OT={cfg["micro_weight"]}, exact initial state={full_fingerprint}', flush=True)
    return cfg


def read_cache(cfg):
    # Read the immutable original cache; its original protocol hash remains
    # intact. Each ablation explicitly records that cache and parent hash.
    payload = tri.load(cfg['teacher_cache_path'])
    assert sha(cfg['teacher_cache_path']) == cfg['teacher_cache_sha256']
    assert payload['metadata']['teacher_sha256'] == cfg['teacher_sha256']
    assert payload['metadata']['protocol_sha256'] == cfg['teacher_cache_parent_protocol_sha256']
    np.testing.assert_array_equal(payload['indices'].numpy(), cfg['splits']['train']['indices'])
    assert all(torch.isfinite(payload[key]).all() for key in ('prediction', *tri.KEYS))
    return payload


def directory(cfg):
    return HERE / cfg['group'] / 'runs' / f"S_{cfg['group'].upper()}_H60_seed{cfg['seed']}"


def model_for(cfg, role, initialize=True):
    model = original_model_for(cfg, role, initialize)
    if role == 'student' and initialize:
        assert fingerprint(model) == cfg['expected_student_initial_state_sha256']
        assert hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest() == cfg['expected_post_initialization_torch_rng_sha256']
    return model


def bind(cfg):
    tri.HERE = HERE / cfg['group']
    tri.directory, tri.code_hash = directory, code_hash
    tri.read_cache, tri.objective, tri.model_for = read_cache, objective, model_for


def smoke(cfg, device):
    from torch.utils.data._utils.collate import default_collate
    tri.seed_everything(cfg)
    payload = read_cache(cfg)
    criterion = objective(cfg, payload['metadata'], device)
    student = model_for(cfg, 'student').to(device)
    teacher = original_model_for(cfg, 'teacher').to(device)
    fixed = {k:v.detach().clone() for k,v in teacher.state_dict().items()}
    tc,sc = TemporalFeatureCapture(teacher,'teacher'),TemporalFeatureCapture(student,'student')
    data = tri.base.Dataset60(cfg,'train')
    images,history,target,indices = tri.base.move(default_collate([data[i] for i in range(4)]),device)
    data.close()
    with torch.no_grad():
        tp,tf = tc(images,history)
    for key,value in [('prediction',tp), *[(key,tf[key]) for key in tri.KEYS]]:
        torch.testing.assert_close(value,payload[key][:4].to(device),atol=.02,rtol=2e-5)
    student.train()
    optimizer,scheduler = tri.optimizer_for(cfg,student,criterion)
    before = student.predictor[-1].weight.detach().clone()
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['train_bf16']):
        prediction,sf = sc(images,history)
    losses = criterion(prediction,target,tp,sf,tf)
    probes = [('raad',prediction)]
    if cfg['image_relation_weight']:
        probes.append(('image_relation',sf['image']))
    else:
        assert losses['image_relation'].item() == 0
    if cfg['micro_weight']:
        probes.extend([('image_ot',sf['image_tokens']),('ghi_ot',sf['ghi_tokens'])])
    else:
        assert losses['micro'].item() == losses['image_ot'].item() == losses['ghi_ot'].item() == 0
    norms = {}
    for name,feature in probes:
        grad = torch.autograd.grad(losses[name],feature,retain_graph=True)[0]
        norms[name] = float(grad.abs().sum())
        assert norms[name] > 0 and torch.isfinite(grad).all()
    losses['loss'].backward()
    if cfg['micro_weight']:
        assert all(p.grad is not None for p in criterion.micro.parameters())
    else:
        assert all(not p.requires_grad and p.grad is None for p in criterion.micro.parameters())
    torch.nn.utils.clip_grad_norm_([*student.parameters(),*criterion.parameters()],cfg['gradient_clip'],error_if_nonfinite=True)
    optimizer.step()
    assert not torch.equal(before,student.predictor[-1].weight)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(v,fixed[k]) for k,v in teacher.state_dict().items())
    temp = tri.HERE / 'smoke_checkpoint.pt'
    tri.checkpoint(temp,cfg,student,criterion,optimizer,scheduler,1,1,1.,[])
    saved = tri.load(temp)
    replica = original_model_for(cfg,'student',initialize=False)
    replica.load_state_dict(saved['model_state_dict'],strict=True)
    criterion.load_state_dict(saved['aligner_state_dict'],strict=True)
    temp.unlink()
    save_json(tri.HERE / 'smoke.json',dict(passed=True,group=cfg['group'],formal_result=False,
        active_KD_gradient_norms=norms,disabled_losses_exact_zero=True,teacher_frozen_unchanged=True,
        cache_live_agreement=True,checkpoint_roundtrip=True,initialization_matches_full=True,
        losses={k:float(v.detach()) for k,v in losses.items()},time=now(),code_sha256=code_hash()))
    tc.close()
    sc.close()
    print(f'SMOKE {cfg["group"]} passed: active gradients, disabled loss zero, frozen teacher, checkpoint',flush=True)


def pipeline(cfg, device):
    bind(cfg)
    save_json(tri.HERE / 'pipeline_status.json',dict(status='running',group=cfg['group'],gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),started=now()))
    smoke(cfg,device)
    torch.cuda.empty_cache()
    tri.train(cfg,device)
    torch.cuda.empty_cache()
    original_evaluate(cfg,device)
    result_rows = list(csv.DictReader((tri.HERE / 'results.csv').open()))
    result_rows[0]['model'] = cfg['group']
    write_csv(tri.HERE / 'results.csv',result_rows)
    save_json(tri.HERE / 'pipeline_status.json',dict(status='completed',group=cfg['group'],gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),finished=now()))


def collect_results():
    paths = [('full_image_and_ot',PARENT/'runs/S_TRI_KD_SMALL_LMPNET_H60_seed2026')]
    paths += [(group,directory(prepare(group))) for group in GROUPS]
    rows=[]
    reference_indices = reference_truth = None
    for label,folder in paths:
        metrics = json.loads((folder / 'test_metrics.json').read_text())
        predictions = np.load(folder / 'test_predictions.npz')
        if reference_indices is None:
            reference_indices,reference_truth = predictions['indices'],predictions['target']
        np.testing.assert_array_equal(predictions['indices'],reference_indices)
        np.testing.assert_array_equal(predictions['target'],reference_truth)
        rows.append(dict(model=label,**metrics))
    write_csv(HERE / 'results.csv',rows)
    lines=['# 结构蒸馏消融：单头60min','','两组均从视觉预训练初始化、30轮、seed2026；GT和RAAD始终保留。','',
        '| 模型 | RMSE | MAE | 最佳epoch |','|---|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['model']} | {row['RMSE_Wm2']:.3f} | {row['MAE_Wm2']:.3f} | {row['selected_epoch']} |")
    lines+=['','单位W/m²。完整模型为此前已完成的联合蒸馏。移除Micro-OT指两个时序分支同时移除；本次不含RAAD-only或其他新增训练组。']
    (HERE / 'results.md').write_text('\n'.join(lines)+'\n')


def launch(gpus_arg=None):
    query = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    idle = [int(row[0]) for row in csv.reader(query.splitlines()) if int(row[1])<512 and int(row[2])<=5]
    gpus = [int(v) for v in gpus_arg.split(',')] if gpus_arg else idle[:2]
    assert len(gpus)==2 and len(set(gpus))==2 and set(gpus)<=set(idle), f'Need two idle GPUs, available={idle}'
    logs = HERE / 'logs'
    logs.mkdir(parents=True,exist_ok=True)
    processes={}
    for group,gpu in zip(GROUPS,gpus):
        cfg=prepare(group)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
        with (logs / f'{group}.log').open('a') as output:
            proc = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--stage','pipeline','--group',group],
                stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,cwd=ROOT,start_new_session=True)
        processes[group] = proc
        save_json(HERE/group/'process.json',dict(pid=proc.pid,gpu=gpu,log=str(logs/f'{group}.log'),started=now()))
        print(f'START {group}: GPU={gpu} PID={proc.pid} log={logs/group}.log',flush=True)
    save_json(HERE/'pipeline_status.json',dict(status='running',gpus=gpus,pids={k:p.pid for k,p in processes.items()},started=now()))
    while any(proc.poll() is None for proc in processes.values()):
        states={}
        for group in GROUPS:
            file=directory(prepare(group))/'status.json'
            state=json.loads(file.read_text()) if file.exists() else {}
            states[group]={k:state[k] for k in ('status','epoch','batch','global_step','selected_epoch') if k in state}
        print('PROGRESS '+json.dumps(states),flush=True)
        time.sleep(20)
    codes={k:proc.returncode for k,proc in processes.items()}
    if any(code != 0 for code in codes.values()):
        save_json(HERE/'pipeline_status.json',dict(status='failed',return_codes=codes,time=now()))
        raise RuntimeError(f'Ablation child failure: {codes}')
    collect_results()
    save_json(HERE/'pipeline_status.json',dict(status='completed',gpus=gpus,return_codes=codes,finished=now()))
    print('COMPLETE both 30-epoch ablations; results.csv and results.md written',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['prepare','pipeline','launch'],default='launch')
    parser.add_argument('--group',choices=GROUPS)
    parser.add_argument('--gpus')
    args=parser.parse_args()
    if args.stage=='prepare':
        for group in ([args.group] if args.group else GROUPS):
            prepare(group)
        return
    name=hashlib.sha256((str(HERE)+str(args.group)).encode()).hexdigest()[:16]
    with Path(f'/tmp/solar_structural_ablation_{name}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=='launch':
            launch(args.gpus)
        else:
            if args.group is None:
                raise ValueError('--group is required for a pipeline')
            cfg=prepare(args.group)
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            try:
                pipeline(cfg,torch.device('cuda:0'))
            except Exception as error:
                save_json(HERE/args.group/'pipeline_status.json',dict(status='failed',error=repr(error),time=now()))
                raise


if __name__=='__main__':
    main()
