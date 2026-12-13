#!/usr/bin/env python3
"""Summarize fixed test predictions; add explicitly defined time-axis RS."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'src'))
from solar_kd.time_axis_rs import time_axis_rs

LABELS = {'teacher':'监督教师','supervised_student_shuffle':'随机采样监督学生',
          'full_kd_student_shuffle':'随机采样完整蒸馏学生'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    catalog = json.loads((ROOT/'retained_models.json').read_text())
    rows, audits, aligned, coverage = [], [], {}, {}
    for entry in catalog:
        folder = ROOT/entry['run_directory']
        horizon, role = entry['horizon_min'], entry['role']
        stored = json.loads((folder/'test_metrics.json').read_text())
        assert stored['checkpoint_sha256'] == entry['best_sha256']
        with np.load(folder/'test_predictions.npz') as z:
            data = dict(z)
        prediction, truth = data['prediction'].astype(float).reshape(-1), data['target'].astype(float).reshape(-1)
        origin = np.asarray(data['timestamps'], dtype='datetime64[s]')
        target_time = origin+np.timedelta64(horizon,'m')
        assert prediction.shape == truth.shape == target_time.shape and np.isfinite(prediction).all() and np.isfinite(truth).all()
        reference = aligned.setdefault(horizon, data)
        for field in ('indices','target','timestamps','persistence'):
            np.testing.assert_array_equal(data[field], reference[field])
        source_csv = ROOT/entry['prediction_csv']
        with source_csv.open() as stream:
            csv_rows = list(csv.DictReader(stream))
        np.testing.assert_array_equal(np.asarray([r[f'target_timestamp_{horizon}'] for r in csv_rows],dtype='datetime64[s]'), target_time)
        np.testing.assert_array_equal([float(r[f'pred_{horizon}_Wm2']) for r in csv_rows], prediction)
        np.testing.assert_array_equal([float(r[f'true_{horizon}_Wm2']) for r in csv_rows], truth)
        error = prediction-truth
        denominator = float(np.abs(truth).mean())
        nrmse, mae = float(100*np.sqrt(np.mean(error**2))/denominator), float(np.abs(error).mean())
        np.testing.assert_allclose([nrmse,mae],[stored['nRMSE_percent'],stored['MAE_Wm2']],rtol=0,atol=1e-8)
        rs = time_axis_rs(prediction, truth, target_time, window_minutes=10,max_gap_minutes=10,sensitivity_percent=5.)
        cov = {k:v for k,v in rs.items() if k!='RS_time_Wm2'}
        assert coverage.setdefault(horizon,cov) == cov
        rows.append(dict(horizon_min=horizon,role=role,model=LABELS[role],test_samples=len(truth),
            nRMSE_percent=nrmse,MAE_Wm2=mae,RS_time_Wm2=rs['RS_time_Wm2'],
            RS_evaluated_samples=rs['evaluated_samples'],RS_duration_minutes=rs['evaluated_duration_minutes'],
            nRMSE_denominator_Wm2=denominator,prediction_csv=entry['prediction_csv']))
        audits.append(dict(horizon_min=horizon,role=role,prediction_csv_sha256=sha(source_csv),
            prediction_npz_sha256=sha(folder/'test_predictions.npz'),recomputed_metrics_match=True,
            target_timestamps_verified=True,RS=rs))
    assert len(rows)==9 and set(aligned)=={30,60,120}
    improvements=[]
    for horizon in (30,60,120):
        sup=next(r for r in rows if r['horizon_min']==horizon and r['role']=='supervised_student_shuffle')
        kd=next(r for r in rows if r['horizon_min']==horizon and r['role']=='full_kd_student_shuffle')
        improvements.append(dict(horizon_min=horizon,**{m+'_relative_reduction_percent':100*(1-kd[m]/sup[m]) for m in ('nRMSE_percent','MAE_Wm2','RS_time_Wm2')}))
    save_csv(HERE/'test_metrics.csv',rows)
    save_csv(HERE/'kd_improvements.csv',improvements)
    metadata=dict(passed=True,models=9,split='test',rows=rows,audits=audits,coverage=coverage,
        nRMSE_definition='100*RMSE/mean(abs(test labels))',
        RS_name='RS_time: single-horizon predictions evaluated along actual target time',
        RS_definition='sum over within-segment 10min windows abs(integral(pred_SDT-true_SDT)dt) / sum(segment duration)',
        RS_direction='lower is better; W/m2; not Ramp Skill percent and not the former multi-horizon row-wise RS',
        RS_protocol=dict(SDT_relative_tolerance_percent=5.,compression='existing SwingingDoor.compress_raw; argument5.0 => internal relative tolerance0.05',
            boundary_handling='retain first two and last original observations; map compressed sample indices to physical target timestamps',
            windows='10min from first timestamp of each segment; include final partial window',
            gap_handling='split at target-date boundaries or observed intervals >10min',
            interpolation='piecewise-linear integration between compressed observations only within retained segments; no new training labels',
            aggregation='total absolute window-integral differences / total evaluated duration',
            isolated_points='omit from RS only; nRMSE/MAE retain every test sample'),
        source_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/solar_kd/time_axis_rs.py',ROOT/'src/solar_kd/tools/swinging_door.py']},
        limitations=['Each run uses seed2026 only.',
            'H120 test set has8440 samples; H30/H60 have9944; comparisons are within each horizon.',
            'Time-axis RS has different support/definition from nRMSE/MAE and the original multi-horizon RS.',
            'Signed errors can cancel within each 10min integral window; RS_time is not a slope error or an event-detection score.'])
    (HERE/'audit.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    lines=['# 30 / 60 / 120min测试指标汇总','','九个模型均为验证集最佳权重，seed2026。监督学生与完整蒸馏学生均使用相同样本级随机采样。全部指标越低越好。','',
        '| 时距 | 模型 | nRMSE (%) | MAE (W/m²) | RS（时间轴，W/m²） |','|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['horizon_min']}min | {r['model']} | {r['nRMSE_percent']:.4f} | {r['MAE_Wm2']:.3f} | {r['RS_time_Wm2']:.3f} |")
    lines+=['','nRMSE=100×RMSE/mean(abs(该时距测试集真实标签))。MAE使用全部测试样本。',
        '', '## RS口径', '',
        '按用户确认，补算单头预测沿实际目标时间轴的积分型RS，记作RS_time。它不同于原程序按单一样本多个预测时距计算的RS；原程序的单头RS=0仅是占位，未用作这里的结果。',
        '', 'RS_time = Σ窗口 |∫(预测SDT轨迹−实测SDT轨迹)dt| / Σ有效连续段时长。',
        '', '使用项目Swinging-Door压缩，显式5%相对容差；首两点与末点保留，压缩断点映射到真实目标时间。10分钟积分窗口从每个连续段首点起算，包含末尾不足10分钟的窗口。跨目标日期或观测间隔大于10分钟即断开。只在连续段内对压缩折线积分，不跨夜间/缺测大间隙连线。',
        '', 'RS单位W/m²，越低越好；不是Ramp Skill百分比，也不是斜率RMSE。每个窗口先积分再取绝对值，窗口内正负误差可以抵消。孤立样本无时长，只从RS排除，nRMSE/MAE仍使用全部样本。',
        '', '| 时距 | 全部测试样本 | RS覆盖样本 | 孤立样本 | 连续段 | 有效分钟数 |', '|---|---:|---:|---:|---:|---:|']
    for h,c in coverage.items():
        n=next(r['test_samples'] for r in rows if r['horizon_min']==h)
        lines.append(f"| {h}min | {n} | {c['evaluated_samples']} | {c['isolated_samples']} | {c['segments']} | {c['evaluated_duration_minutes']:.0f} |")
    lines+=['','## 完整蒸馏相对同采样监督学生的改善','','| 时距 | nRMSE相对降低 (%) | MAE相对降低 (%) | RS_time相对降低 (%) |','|---|---:|---:|---:|']
    for r in improvements:
        lines.append(f"| {r['horizon_min']}min | {r['nRMSE_percent_relative_reduction_percent']:.3f} | {r['MAE_Wm2_relative_reduction_percent']:.3f} | {r['RS_time_Wm2_relative_reduction_percent']:.3f} |")
    lines+=['','120min因标签缺失使用更少样本；跨时距的绝对数值不能视为同样本直接配对比较。完整精度与来源见test_metrics.csv、audit.json。未改动训练权重、冻结协议或原始test_metrics.json。']
    (HERE/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(passed=True,rows=rows,improvements=improvements,coverage=coverage),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
