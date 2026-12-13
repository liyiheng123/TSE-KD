#!/usr/bin/env python3
"""Independently audit completed H120 predictions; never train or select on test."""
import csv
import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from solar_kd.batch_diversity import make_batch_diversity_sampler
from solar_kd.h120_transfer import metrics, training_scales, validate_horizon, load_ghi, joined_targets

spec = importlib.util.spec_from_file_location('previous_analysis', HERE.parent / 'batch_diversity_h60/analyze_results.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
read, sha, save_csv, bootstrap = previous.read, previous.sha, previous.save_csv, previous.bootstrap
JOBS = {'teacher_sup': ('T_TRANSFORMER_H120_seed2026', '监督教师'),
        'student_sup_shuffle': ('S_SUP_SHUFFLE_H120_seed2026', '随机采样监督学生'),
        'student_kd_shuffle': ('S_KD_SHUFFLE_H120_seed2026', '随机采样完整蒸馏学生')}


def load_npz(path):
    with np.load(path) as z:
        return dict(z)


def main():
    out = HERE / 'comparison'
    out.mkdir(exist_ok=True)
    common, pipeline = read(HERE / 'protocol.json'), read(HERE / 'pipeline_status.json')
    assert pipeline['status'] == 'completed'
    assert set(pipeline['return_codes']) == set(JOBS) and not any(pipeline['return_codes'].values())
    assert validate_horizon(common) == (120, None)
    assert sha(Path(common['target_file'])) == common['target_file_sha256']
    assert sha(Path(common['label_source_csv'])) == common['label_source_sha256']
    lookup = load_ghi(common['label_source_csv'])
    source = read(Path(common['source_protocol']))
    raw = {}
    with np.load(common['target_file']) as z, h5py.File(common['dataset'], 'r', locking=False) as h5:
        for split in ('train','val','test'):
            old = source['splits'][split]
            all_y, keep, inside = joined_targets(old['timestamps'],lookup,split)
            ix = np.asarray(old['indices'])[keep]
            stamps = np.asarray(old['timestamps'])[keep]
            y = all_y[keep]
            np.testing.assert_array_equal(ix,common['splits'][split]['indices'])
            np.testing.assert_array_equal(stamps,common['splits'][split]['timestamps'])
            np.testing.assert_array_equal(z[split+'_indices'],ix)
            np.testing.assert_array_equal(z[split+'_timestamps'],stamps)
            np.testing.assert_array_equal(z[split+'_target'].reshape(-1),y)
            persistence = np.asarray(h5[split]['irradiance_log'][:],dtype=np.float32)[ix,0]
            current_csv = np.asarray([lookup[np.datetime64(t)] for t in stamps],dtype=np.float32)
            np.testing.assert_array_equal(current_csv,persistence)
            raw[split]=dict(indices=ix,target=y,persistence=persistence)
            assert np.isfinite(y).all() and len(np.unique(ix))==len(ix)
    scales = training_scales(raw['train']['target'], raw['train']['persistence'])
    for key in ('point_scale', 'output_mse_scale'):
        np.testing.assert_allclose(scales[key], common[key], rtol=1e-12)
    threshold = float(np.quantile(np.abs(raw['train']['target'].astype(float) - raw['train']['persistence']) / 120, .75))
    strong = np.abs(raw['test']['target'].astype(float) - raw['test']['persistence']) / 120 >= threshold
    summaries, audits, errors, predictions, histories = [], [], {'validation': {}, 'test': {}}, {}, {}
    role_cfgs = {}
    for job, (run_id, label) in JOBS.items():
        folder = HERE / job / 'runs' / run_id
        cfg_path = HERE / job / 'protocol.json'
        cfg, state, stored = read(cfg_path), read(folder / 'status.json'), read(folder / 'test_metrics.json')
        role_cfgs[job] = cfg
        assert validate_horizon(cfg) == validate_horizon(state) == (120, None)
        assert cfg['splits'] == common['splits'] and cfg['common_protocol_sha256'] == sha(HERE / 'protocol.json')
        assert state['status'] == 'completed' and state['epochs_completed'] == 30 and state['actual_optimizer_updates'] == 6060
        assert state['protocol_sha256'] == sha(cfg_path) and state['code_sha256'] == common['code_sha256']
        best_sha = sha(folder / 'best.pt')
        assert best_sha == state['checkpoint_sha256'] == stored['checkpoint_sha256']
        saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        assert validate_horizon(saved) == (120, None)
        assert saved['job'] == job and saved['protocol_sha256'] == sha(cfg_path)
        assert saved['code_sha256'] == common['code_sha256']
        selected = int(saved['epoch'])
        assert selected == state['selected_epoch'] == stored['selected_epoch']
        del saved
        test, val = load_npz(folder / 'test_predictions.npz'), load_npz(folder / 'validation_best.npz')
        np.testing.assert_array_equal(test['horizons_min'], [120])
        np.testing.assert_array_equal(test['timestamps'], common['splits']['test']['timestamps'])
        for split, data in (('test', test), ('val', val)):
            for field in ('indices', 'target'):
                np.testing.assert_array_equal(data[field].reshape(-1), raw[split][field])
            assert np.isfinite(data['prediction']).all()
        np.testing.assert_array_equal(test['persistence'].reshape(-1), raw['test']['persistence'])
        m = metrics(test['prediction'], test['target'], test['persistence'])
        vm = metrics(val['prediction'], val['target'], raw['val']['persistence'])
        for key, value in m.items():
            np.testing.assert_allclose(value, stored[key], rtol=0, atol=1e-8)
        stored_val = read(folder / 'validation_metrics.json')
        np.testing.assert_allclose(vm['nRMSE_percent'], stored_val['nRMSE_percent'], rtol=0, atol=1e-8)
        history = list(csv.DictReader((folder / 'history.csv').open()))
        histories[job] = history
        assert [int(r['epoch']) for r in history] == list(range(1, 31))
        assert [int(r['global_step']) for r in history] == list(range(202, 6061, 202))
        candidates = [(0, read(folder / 'initial_validation.json')['RMSE_Wm2'])]
        candidates += [(int(r['epoch']), float(r['val_rmse_Wm2'])) for r in history]
        assert min(candidates, key=lambda v: v[1])[0] == selected
        np.testing.assert_allclose(vm['RMSE_Wm2'], state['best_val_rmse'], rtol=0, atol=1e-8)
        for row in history:
            weighted = float(row['train_true'])
            if job == 'student_kd_shuffle':
                weighted += cfg['output_weight'] * float(row['train_raad']) + cfg['image_relation_weight'] * float(row['train_image_relation']) + cfg['micro_weight'] * float(row['train_micro'])
                np.testing.assert_allclose(float(row['train_micro']), (float(row['train_image_ot']) + float(row['train_ghi_ot'])) / 2, atol=1e-7)
            else:
                assert all(float(row['train_' + k]) == 0 for k in ('raad', 'image_relation', 'micro', 'image_ot', 'ghi_ot'))
            np.testing.assert_allclose(weighted, float(row['train_loss']), rtol=0, atol=1e-6)
            assert float(row['train_image_cosine']) == 0
        smoke = read(HERE / job / 'smoke.json')
        assert smoke['passed'] and smoke['external_exact_120min_target_verified'] and smoke['checkpoint_roundtrip']
        rows = list(csv.DictReader((folder / 'test_predictions_120min.csv').open()))
        assert len(rows) == 8440
        for field, values in [('pred_120_Wm2', test['prediction']), ('true_120_Wm2', test['target']),
                              ('h5_index', test['indices']), ('persistence_Wm2', test['persistence'])]:
            np.testing.assert_array_equal(np.asarray([float(r[field]) for r in rows]), values.reshape(-1))
        assert [r['origin_timestamp'] for r in rows] == list(test['timestamps'])
        assert all(datetime.fromisoformat(r['target_timestamp_120']) - datetime.fromisoformat(r['origin_timestamp']) == timedelta(minutes=120) and r['valid_120'] == '1' for r in rows)
        e = test['prediction'].astype(float).reshape(-1) - raw['test']['target']
        ve = val['prediction'].astype(float).reshape(-1) - raw['val']['target']
        errors['test'][job], errors['validation'][job] = e, ve
        predictions[job] = test['prediction'].reshape(-1)
        adjacent = np.diff(np.asarray(test['timestamps'], dtype='datetime64[s]')).astype(int) == 300
        row = dict(model=job, label=label, validation_nRMSE_percent=vm['nRMSE_percent'], test_nRMSE_percent=m['nRMSE_percent'],
            **{k: m[k] for k in ('RMSE_Wm2', 'MAE_Wm2', 'Bias_Wm2', 'R2')}, best_epoch=selected,
            last_validation_nRMSE_percent=float(history[-1]['val_nRMSE_percent']),
            weak_RMSE_Wm2=float(np.sqrt(np.mean(e[~strong] ** 2))), strong_RMSE_Wm2=float(np.sqrt(np.mean(e[strong] ** 2))),
            strong_SSE_share=float(np.sum(e[strong] ** 2) / np.sum(e ** 2)), P99_AE_Wm2=float(np.quantile(np.abs(e), .99)),
            adjacent_5min_ramp_RMSE_Wm2_per_min=float(np.sqrt(np.mean((np.diff(e)[adjacent] / 5) ** 2))),
            MSE_Wm4=float(np.mean(e ** 2)), bias_squared_Wm4=float(e.mean() ** 2), centered_MSE_Wm4=float(np.var(e)),
            prediction_csv=str(folder / 'test_predictions_120min.csv'))
        summaries.append(row)
        audits.append(dict(model=job, samples=8440, validation_samples=5438, best_sha256=best_sha,
            H120_exact_timestamp_target_verified=True, metrics_recomputed=True, best_epoch_and_loss_verified=True))
    init = common['initialization_audit']
    assert init['student_sup_shuffle'] == init['student_kd_shuffle']
    a, b = role_cfgs['student_sup_shuffle'], role_cfgs['student_kd_shuffle']
    assert a['sampling'] == b['sampling'] == 'sample' and a['seed'] == b['seed']
    sampling_audit = []
    for epoch in range(1, 31):
        orders = [np.asarray(list(make_batch_diversity_sampler(range(25873), mode=c['sampling'], batch_size=c['batch_size'], block_size=512, seed=c['seed'] + epoch * 1009))) for c in (a, b)]
        np.testing.assert_array_equal(*orders)
        assert len(np.unique(orders[0])) == 25873
        sampling_audit.append(dict(epoch=epoch, full_order_sha256=__import__('hashlib').sha256(orders[0].tobytes()).hexdigest(), consumed=25856, dropped=17))
    cache = torch.load(HERE / 'cache/teacher_train_120min.pt', map_location='cpu', weights_only=True)
    metadata = cache['metadata']
    assert validate_horizon(metadata) == (120, None) and metadata['teacher_sha256'] == audits[0]['best_sha256']
    assert metadata['common_protocol_sha256'] == sha(HERE / 'protocol.json')
    assert sha(HERE / 'cache/teacher_train_120min.pt') == b['teacher_cache_sha256']
    np.testing.assert_array_equal(cache['indices'].numpy(), raw['train']['indices'])
    tau = float(np.abs(cache['prediction'].numpy().astype(float).reshape(-1) - raw['train']['target']).mean())
    np.testing.assert_allclose([tau], metadata['reliability_scale'], rtol=1e-12)
    np.testing.assert_allclose(b['reliability_scale'], [tau], rtol=1e-12)
    del cache
    boots = {split: bootstrap(errors[split], raw['val' if split == 'validation' else split]['target'],
        common['splits']['val' if split == 'validation' else split]['timestamps'], 20261117) for split in errors}
    summary = {r['model']: r for r in summaries}
    pairs = [('student_kd_shuffle', 'student_sup_shuffle'), ('student_kd_shuffle', 'teacher_sup'), ('teacher_sup', 'student_sup_shuffle')]
    differences = []
    for new, ref in pairs:
        row = dict(new=new, reference=ref)
        for split in errors:
            row[split + '_delta_pp'] = summary[new][split + '_nRMSE_percent'] - summary[ref][split + '_nRMSE_percent']
            lo, hi = np.quantile(boots[split][new] - boots[split][ref], [.025, .975])
            row[split + '_CI95_low_pp'], row[split + '_CI95_high_pp'] = float(lo), float(hi)
        differences.append(row)
    kd, sup = summary['student_kd_shuffle'], summary['student_sup_shuffle']
    reduction = dict(nRMSE_relative_percent=100 * (1 - kd['test_nRMSE_percent'] / sup['test_nRMSE_percent']),
        MAE_relative_percent=100 * (1 - kd['MAE_Wm2'] / sup['MAE_Wm2']),
        MSE_reduction_Wm4=sup['MSE_Wm4'] - kd['MSE_Wm4'],
        bias_squared_reduction_Wm4=sup['bias_squared_Wm4'] - kd['bias_squared_Wm4'],
        centered_MSE_reduction_Wm4=sup['centered_MSE_Wm4'] - kd['centered_MSE_Wm4'])
    reduction['bias_squared_fraction_of_MSE_reduction'] = reduction['bias_squared_reduction_Wm4'] / reduction['MSE_reduction_Wm4']
    h30 = read(HERE.parent / 'single_horizon_transfer_h30/comparison/audit.json')['summary']
    h60 = read(HERE.parent / 'batch_diversity_h60/comparison/audit.json')['summary']
    cross_horizon = []
    for horizon, teacher, student, distilled in [(30, h30['teacher_sup'], h30['student_sup_shuffle'], h30['student_kd_shuffle']),
            (60, h60['teacher'], h60['sup_shuffle'], h60['kd_shuffle']),
            (120, summary['teacher_sup'], sup, kd)]:
        cross_horizon.append(dict(horizon_min=horizon, teacher_test_nRMSE_percent=teacher['test_nRMSE_percent'],
            supervised_test_nRMSE_percent=student['test_nRMSE_percent'], kd_test_nRMSE_percent=distilled['test_nRMSE_percent'],
            kd_delta_pp=distilled['test_nRMSE_percent'] - student['test_nRMSE_percent'],
            kd_relative_reduction_percent=100 * (1 - distilled['test_nRMSE_percent'] / student['test_nRMSE_percent'])))
    result = dict(passed=True, completed=pipeline['finished'], models=audits, summary=summary,
        paired_differences=differences, matched_reduction=reduction,
        test_denominator_Wm2=float(np.abs(raw['test']['target'].astype(float)).mean()),
        validation_denominator_Wm2=float(np.abs(raw['val']['target'].astype(float)).mean()),
        training_only_net_change_threshold_Wm2_per_min=threshold, strong_test_samples=int(strong.sum()),
        strong_definition='abs(y(t+120)-GHI(t))/120 >= training-only Q75; net change, not all within-window ramps',
        training_scales=scales, train_only_teacher_MAE_tau=tau, student_initialization=init['student_sup_shuffle'],
        matched_student_sampling_orders=sampling_audit, cache_metadata=metadata, cross_horizon=cross_horizon,
        uncertainty='2000 paired circular 7-calendar-day block bootstrap draws per split, seed20261117; denominator resampled jointly',
        limitations=['Single seed2026; bootstrap excludes training-seed/run variability and has no multiplicity correction.',
            'H120 has fewer available target samples than H30/H60, and different labels/normalizers; compare KD gain within each horizon.',
            'H60 was used for repeated exploratory development; H120 is not an independent-time holdout.',
            'Full-KD versus supervision does not isolate individual KD components; H60 ablations do not establish H120 component effects.'])
    (out / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    save_csv(out / 'all_models.csv', summaries)
    save_csv(out / 'paired_differences.csv', differences)
    save_csv(out / 'cross_horizon.csv', cross_horizon)
    lines = ['# 单头120min三组结果核验', '', f"三组均完成30轮、6060次更新，结束于{pipeline['finished']}。最佳模型只按验证集选择。",
        '', f"nRMSE=100×RMSE/mean(abs(该评估集真实标签))。测试分母{result['test_denominator_Wm2']:.6f}、验证分母{result['validation_denominator_Wm2']:.6f} W/m²。",
        '', '| 模型 | 验证nRMSE (%) | 测试nRMSE (%) | MAE (W/m²) | Bias (W/m²) | 最佳轮 |', '|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['label']} | {r['validation_nRMSE_percent']:.4f} | {r['test_nRMSE_percent']:.4f} | {r['MAE_Wm2']:.3f} | {r['Bias_Wm2']:+.3f} | {r['best_epoch']} |")
    lines += ['', '差值均为新模型减参照模型，负数更好。95%区间：2000次配对7日历日循环块重采样，seed20261117，分母共同重采样。',
        '', '| 比较 | 验证差值pp | 验证95%区间 | 测试差值pp | 测试95%区间 |', '|---|---:|---|---:|---|']
    for r in differences:
        lines.append(f"| {JOBS[r['new']][1]} − {JOBS[r['reference']][1]} | {r['validation_delta_pp']:+.4f} | [{r['validation_CI95_low_pp']:+.4f}, {r['validation_CI95_high_pp']:+.4f}] | {r['test_delta_pp']:+.4f} | [{r['test_CI95_low_pp']:+.4f}, {r['test_CI95_high_pp']:+.4f}] |")
    lines += ['', f"强净变化定义：abs(y(t+120)-GHI(t))/120≥训练集Q75={threshold:.6f} W/m²/min，测试集{int(strong.sum())}条；此处不是窗口内所有突变。相邻变化率只计算真实起报时间间隔5min的样本。",
        '', '| 模型 | 弱净变化RMSE | 强净变化RMSE | P99绝对误差 | 相邻5min变化率RMSE |', '|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['label']} | {r['weak_RMSE_Wm2']:.3f} | {r['strong_RMSE_Wm2']:.3f} | {r['P99_AE_Wm2']:.3f} | {r['adjacent_5min_ramp_RMSE_Wm2_per_min']:.3f} |")
    lines += ['', '分析：', '',
        f"1. 同随机采样下，KD测试nRMSE相对降低{reduction['nRMSE_relative_percent']:.3f}%，MAE降低{reduction['MAE_relative_percent']:.3f}%。验证收益需结合其配对区间解读。",
        '2. KD测试nRMSE略低于教师，但教师MAE更低。能否认定KD优于教师应看配对区间，不能只按点估计宣称全面超过。',
        f"3. 测试MSE减少{reduction['MSE_reduction_Wm4']:.3f}，其中平均偏差平方减少{reduction['bias_squared_reduction_Wm4']:.3f}（占{100 * reduction['bias_squared_fraction_of_MSE_reduction']:.2f}%），中心化误差方差减少{reduction['centered_MSE_reduction_Wm4']:.3f}。这是代数分解，不能单独证明训练机制。",
        f"4. KD最佳轮{kd['best_epoch']}的验证nRMSE={kd['validation_nRMSE_percent']:.4f}%，第30轮={kd['last_validation_nRMSE_percent']:.4f}%。后期验证退化；本次报告已使用验证最佳权重。",
        '5. 120min完整组合有效不等于各分量均有效。若下一步验证组件，应保持相同采样、初始化与训练预算，并做多种子对照。',
        '', '| 时距 | 教师测试nRMSE (%) | 监督学生 (%) | KD学生 (%) | KD−监督pp | 相对降低 (%) |', '|---|---:|---:|---:|---:|---:|']
    for r in cross_horizon:
        lines.append(f"| {r['horizon_min']}min | {r['teacher_test_nRMSE_percent']:.4f} | {r['supervised_test_nRMSE_percent']:.4f} | {r['kd_test_nRMSE_percent']:.4f} | {r['kd_delta_pp']:+.4f} | {r['kd_relative_reduction_percent']:.3f} |")
    lines += ['', '120min因实测标签缺失而减少了样本；各时距标签和nRMSE分母不同，只比较各自同样本条件下的KD收益。',
        '', '核验通过：三组8440条测试、5438条验证预测逐ID/标签对齐；CSV/NPZ/原始GHI时间戳查表一致，目标时间为起报+120min，原分割边界清理正确；权重/协议SHA、最佳轮、损失公式、学生初始化/RNG与30轮采样顺序一致；缓存确属新120min教师，tau与归一化尺度仅由训练集计算。',
        '', '单种子；区间不含训练重复方差，未校正多重比较。未重新训练或按测试集重新选择权重。']
    (out / 'analysis.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(passed=True, summary=summaries, paired_differences=differences, reductions=reduction), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
