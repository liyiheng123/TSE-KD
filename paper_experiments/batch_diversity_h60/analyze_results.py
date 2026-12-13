#!/usr/bin/env python3
"""Audit fixed predictions from the completed batching/KD factorial study."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE/'comparison'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(errors, truth, timestamps, seed):
    """Paired circular 7-calendar-day blocks; resample denominator jointly."""
    days = np.asarray(timestamps, dtype='datetime64[D]')
    index = (days-days.min()).astype(int)
    n = int(index.max())+1
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(2000, int(np.ceil(n/7))))
    draws = ((starts[...,None]+np.arange(7)) % n).reshape(2000,-1)[:,:n]
    counts = np.bincount(index, minlength=n)[draws].sum(axis=1)
    assert (counts > 0).all()
    mean = np.bincount(index, weights=np.abs(truth), minlength=n)[draws].sum(axis=1)/counts
    return {key:100*np.sqrt(np.bincount(index, weights=e**2, minlength=n)[draws].sum(axis=1)/counts)/mean
            for key,e in errors.items()}


def main():
    """Analyze only the three retained H60 models."""
    paths = {'teacher': EXP/'temporal_swap_h60/runs/T_TRANSFORMER_H60_seed2026',
             'sup_shuffle': HERE/'sup_shuffle/runs/S_SUP_SHUFFLE_H60_seed2026',
             'kd_shuffle': HERE/'kd_shuffle/runs/S_KD_SHUFFLE_H60_seed2026'}
    labels = {'teacher':'监督教师','sup_shuffle':'随机采样监督学生','kd_shuffle':'随机采样完整蒸馏学生'}
    summary, errors, reference, vy_ref, audits = {}, {'test':{},'validation':{}}, None, None, []
    OUT.mkdir(exist_ok=True)
    for key, folder in paths.items():
        state, stored = read(folder/'status.json'), read(folder/'test_metrics.json')
        assert state['status']=='completed' and state['epochs_completed']==30
        assert sha(folder/'best.pt')==state['checkpoint_sha256']==stored['checkpoint_sha256']
        with np.load(folder/'test_predictions.npz') as z: data = dict(z)
        with np.load(folder/'validation_best.npz') as z: val = dict(z)
        if reference is None: reference, vy_ref = data, val
        for field in ('target','indices','persistence','timestamps'):
            np.testing.assert_array_equal(data[field],reference[field])
        for field in ('target','indices'):
            np.testing.assert_array_equal(val[field],vy_ref[field])
        y,p = data['target'].astype(float).reshape(-1),data['prediction'].astype(float).reshape(-1)
        vy,vp = val['target'].astype(float).reshape(-1),val['prediction'].astype(float).reshape(-1)
        e,ve = p-y,vp-vy
        assert len(y)==9944 and len(vy)==6291 and np.isfinite(e).all() and np.isfinite(ve).all()
        rmse,mae,bias = float(np.sqrt(np.mean(e**2))),float(np.abs(e).mean()),float(e.mean())
        nrmse,vnrmse = float(100*rmse/np.abs(y).mean()),float(100*np.sqrt(np.mean(ve**2))/np.abs(vy).mean())
        for field,value in dict(RMSE_Wm2=rmse,MAE_Wm2=mae,Bias_Wm2=bias,nRMSE_percent=nrmse).items():
            np.testing.assert_allclose(value,stored[field],rtol=0,atol=1e-8)
        summary[key] = dict(model=key,label=labels[key],validation_nRMSE_percent=vnrmse,test_nRMSE_percent=nrmse,
            RMSE_Wm2=rmse,MAE_Wm2=mae,Bias_Wm2=bias,best_epoch=state['selected_epoch'])
        errors['test'][key],errors['validation'][key]=e,ve
        audits.append(dict(model=key,best_sha256=state['checkpoint_sha256'],aligned=True,metrics_recomputed=True))
    cfg=read(HERE/'sup_shuffle/protocol.json')
    boots={'test':bootstrap(errors['test'],y,reference['timestamps'],20261112),
           'validation':bootstrap(errors['validation'],vy,cfg['splits']['val']['timestamps'],20261112)}
    differences=[]
    for new,ref in [('kd_shuffle','sup_shuffle'),('kd_shuffle','teacher')]:
        row=dict(new=new,reference=ref)
        for split in ('validation','test'):
            row[split+'_delta_pp']=summary[new][split+'_nRMSE_percent']-summary[ref][split+'_nRMSE_percent']
            lo,hi=np.quantile(boots[split][new]-boots[split][ref],[.025,.975])
            row[split+'_CI95_low_pp'],row[split+'_CI95_high_pp']=float(lo),float(hi)
        differences.append(row)
    result=dict(passed=True,retained_models_only=True,summary=summary,models=audits,paired_differences=differences,
        test_denominator_Wm2=float(np.abs(y).mean()),validation_denominator_Wm2=float(np.abs(vy).mean()),
        recovery=read(HERE/'recovery_20261112.json'),
        uncertainty='2000 paired circular 7-calendar-day block bootstrap draws, seed20261112; jointly resampled denominator; excludes training-seed/run variance')
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    save_csv(OUT/'all_models.csv',list(summary.values()))
    save_csv(OUT/'paired_differences.csv',differences)
    lines=['# 保留的单头60min三组结果','','| 模型 | 验证nRMSE (%) | 测试nRMSE (%) | MAE (W/m²) | 最佳轮 |','|---|---:|---:|---:|---:|']
    for r in summary.values():
        lines.append(f"| {r['label']} | {r['validation_nRMSE_percent']:.4f} | {r['test_nRMSE_percent']:.4f} | {r['MAE_Wm2']:.3f} | {r['best_epoch']} |")
    lines+=['','nRMSE=100×RMSE/mean(abs(该评估集标签))。仅保留教师、随机监督学生、随机完整蒸馏学生；其他版本已按用户要求删除。',
        '单种子2026；KD曾在CUDA错误后从第3轮checkpoint续训，详见recovery_20261112.json。区间不含训练种子/重复运行方差。']
    (OUT/'analysis.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,models=3,summary=summary),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
