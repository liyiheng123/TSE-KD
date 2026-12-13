#!/usr/bin/env python3
"""Full-test linear CKA and paired date-cluster bootstrap for H120 models."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/solar_kd_cka_mpl')
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from solar_kd.h120_transfer import SingleHorizonDataset
from solar_kd.temporal_replacements import H60TransformerTeacher, H60LMPStudent

ROLES = ('teacher', 'supervised_student_shuffle', 'full_kd_student_shuffle')
LABELS = ('Teacher', 'Supervised student', 'Distilled student')
ORDERS = ('bgr', 'rgb')
POINTS = ('image', 'temporal', 'fusion')
POINT_LABELS = ('Post-temporal image', 'GHI temporal', 'Fusion')
SEED = 20261117


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def context():
    cfg_path = ROOT / 'paper_experiments/single_horizon_transfer_h120/protocol.json'
    cfg = json.loads(cfg_path.read_text())
    entries = [e for e in json.loads((ROOT / 'retained_models.json').read_text()) if e['horizon_min'] == 120]
    assert tuple(e['role'] for e in entries) == ROLES
    return cfg, entries, cfg_path


def extract(batch_size, workers):
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg, entries, cfg_path = context()
    dataset = SingleHorizonDataset(cfg, 'test')
    indices = np.asarray(cfg['splits']['test']['indices'], dtype=np.int64)
    timestamps = np.asarray(cfg['splits']['test']['timestamps'])
    assert len(indices) == 8440
    loader_options = dict(batch_size=batch_size, shuffle=False, num_workers=workers,
                          pin_memory=True, drop_last=False)
    if workers:
        loader_options.update(multiprocessing_context='spawn', prefetch_factor=2)
    loader = DataLoader(dataset, **loader_options)
    models, references = {}, {}
    for entry in entries:
        role = entry['role']
        checkpoint = ROOT / entry['best_checkpoint']
        assert sha(checkpoint) == entry['best_sha256']
        settings = dict(cfg['teacher_model' if role == ROLES[0] else 'student_model'])
        settings.pop('model_type', None)
        settings['pretrained_backbone'] = False
        model = (H60TransformerTeacher if role == ROLES[0] else H60LMPStudent)(**settings)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert saved['horizons_min'] == [120]
        model.load_state_dict(saved['model_state_dict'], strict=True)
        models[role] = model.cuda().eval().requires_grad_(False)
        del saved
        with np.load(ROOT / entry['run_directory'] / 'test_predictions.npz') as z:
            np.testing.assert_array_equal(z['indices'], indices)
            references[role] = z['prediction'].reshape(-1).copy()
    rgb_reference = {(r['model'], r['h5_index']): r['prediction_Wm2'] for r in json.loads((ROOT / 'paper_experiments/sky_activations_h120_rgb/feature_audit.json').read_text())}
    chunks = {o: {r: {k: [] for k in (*POINTS, 'prediction')} for r in ROLES} for o in ORDERS}
    max_diff = dict.fromkeys(ROLES, 0.)
    max_rgb_diff, seen, rgb_checked = 0., [], 0
    start = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    for step, (images, history, target, ix) in enumerate(loader):
        position = len(seen)
        batch_ids = ix.numpy()
        np.testing.assert_array_equal(batch_ids, indices[position:position + len(ix)])
        seen.extend(batch_ids.tolist())
        bgr = images.cuda(non_blocking=True).float().mul_(1 / 255)
        ghi = history.cuda(non_blocking=True).float()
        for order in ORDERS:
            x = bgr if order == 'bgr' else bgr[:, :, [2, 1, 0]].contiguous()
            if order == 'rgb':
                assert torch.equal(x[:, :, 0], bgr[:, :, 2]) and torch.equal(x[:, :, 2], bgr[:, :, 0])
            for role, model in models.items():
                with torch.inference_mode():
                    prediction, features = model(x, ghi)
                prediction = prediction.float().cpu().numpy().reshape(-1)
                assert np.isfinite(prediction).all()
                chunks[order][role]['prediction'].append(prediction)
                for point in POINTS:
                    value = features[point].float().cpu().numpy()
                    assert value.ndim == 2 and len(value) == len(ix) and np.isfinite(value).all()
                    chunks[order][role][point].append(value)
                if order == 'bgr':
                    ref = references[role][position:position + len(ix)]
                    np.testing.assert_allclose(prediction, ref, rtol=1e-3, atol=.1)
                    max_diff[role] = max(max_diff[role], float(np.max(np.abs(prediction - ref))))
                else:
                    for i, raw_id in enumerate(batch_ids):
                        key = (role, int(raw_id))
                        if key in rgb_reference:
                            assert np.isclose(prediction[i], rgb_reference[key], rtol=1e-3, atol=.1)
                            max_rgb_diff = max(max_rgb_diff, abs(float(prediction[i]) - rgb_reference[key]))
                            rgb_checked += 1
        if (step + 1) % 20 == 0 or len(seen) == len(indices):
            print(f'FULL TEST FEATURES {len(seen)}/{len(indices)} (3 models, BGR+RGB)', flush=True)
    np.testing.assert_array_equal(seen, indices)
    assert rgb_checked == 300
    for order in ORDERS:
        folder = HERE / 'features' / order
        folder.mkdir(parents=True, exist_ok=True)
        for role in ROLES:
            values = {k: np.concatenate(v) for k, v in chunks[order][role].items()}
            assert values['image'].shape == values['temporal'].shape == (8440, 128)
            assert values['fusion'].shape == (8440, 128 if role == ROLES[0] else 256)
            np.savez_compressed(folder / f'{role}.npz', indices=indices, timestamps=timestamps, **values)
    for entry in entries:
        assert sha(ROOT / entry['best_checkpoint']) == entry['best_sha256']
    save_json(HERE / 'extraction_audit.json', dict(passed=True, started=start,
        finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), samples=len(indices),
        dates=len({t[:10] for t in timestamps}),
        actual_dataset=str(dataset.path), protocol_sha256=sha(cfg_path), checkpoints=entries,
        batch_size=batch_size, workers=workers, physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        points=list(POINTS), image_feature='image_norm after image temporal encoder; no additional L2 row normalization',
        BGR_matches_original_test_predictions=True, max_BGR_prediction_difference_Wm2=max_diff,
        RGB_matches_prior_visualization_for_100=True, max_RGB_reference_difference_Wm2=max_rgb_diff,
        weight_training_order='BGR', RGB_retrained=False, checkpoint_hashes_unchanged=True))
    dataset.close()


def linear_cka(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    numerator = np.square(x.T @ y).sum()
    denominator = np.linalg.norm(x.T @ x, 'fro') * np.linalg.norm(y.T @ y, 'fro')
    assert denominator > 0, 'CKA undefined for a constant representation'
    value = float(numerator / denominator)
    assert -1e-10 <= value <= 1 + 1e-10
    return min(1., max(0., value))


def gram_cka(x, y):
    x = np.asarray(x, dtype=np.float64) - np.mean(x, axis=0)
    y = np.asarray(y, dtype=np.float64) - np.mean(y, axis=0)
    a, b = x @ x.T, y @ y.T
    return float(np.sum(a * b) / (np.linalg.norm(a, 'fro') * np.linalg.norm(b, 'fro')))


def date_bootstrap(xs, group_ids, weights):
    """Use exact weighted sufficient moments, re-centering every resample."""
    xs = [np.asarray(x, dtype=np.float64) for x in xs]
    xs = [x - x.mean(axis=0, keepdims=True) for x in xs]
    dims = [x.shape[1] for x in xs]
    widths = [1, *dims, dims[0] ** 2, dims[1] ** 2, dims[2] ** 2,
              dims[0] * dims[1], dims[0] * dims[2]]
    bounds = np.r_[0, np.cumsum(widths)]
    grouped = np.empty((weights.shape[1], int(bounds[-1])), dtype=np.float64)
    for g in range(weights.shape[1]):
        a, b, c = [x[group_ids == g].astype(np.float64) for x in xs]
        parts = [np.asarray([len(a)]), a.sum(0), b.sum(0), c.sum(0),
                 (a.T @ a).ravel(), (b.T @ b).ravel(), (c.T @ c).ravel(),
                 (a.T @ b).ravel(), (a.T @ c).ravel()]
        grouped[g] = np.concatenate(parts)
    result = []
    for start in range(0, len(weights), 32):
        values = weights[start:start + 32].astype(np.float64) @ grouped
        pieces = [values[:, bounds[i]:bounds[i + 1]] for i in range(len(widths))]
        n = pieces[0][:, 0]
        sums = pieces[1:4]
        norms = []
        for j in range(3):
            cov = pieces[4 + j].reshape(-1, dims[j], dims[j]) - sums[j][:, :, None] * sums[j][:, None, :] / n[:, None, None]
            norms.append(np.linalg.norm(cov, axis=(1, 2)))
        pair_values = []
        for j in (1, 2):
            cov = pieces[6 + j].reshape(-1, dims[0], dims[j]) - sums[0][:, :, None] * sums[j][:, None, :] / n[:, None, None]
            assert np.all(norms[0] * norms[j] > 0)
            pair_values.append(np.square(cov).sum((1, 2)) / (norms[0] * norms[j]))
        result.append(np.column_stack((pair_values[0], pair_values[1], pair_values[1] - pair_values[0])))
    values = np.concatenate(result)
    assert np.isfinite(values).all() and values[:, :2].min() >= -1e-8 and values[:, :2].max() <= 1 + 1e-8
    return values


def load_features(order, cfg, entries, audit):
    assert audit['passed'] and audit['protocol_sha256'] == sha(ROOT / 'paper_experiments/single_horizon_transfer_h120/protocol.json')
    assert audit['checkpoints'] == entries
    values = {}
    for role in ROLES:
        with np.load(HERE / 'features' / order / f'{role}.npz') as z:
            np.testing.assert_array_equal(z['indices'], cfg['splits']['test']['indices'])
            np.testing.assert_array_equal(z['timestamps'], cfg['splits']['test']['timestamps'])
            values[role] = {point: z[point].copy() for point in POINTS}
    return values


def plots(rows, matrices):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
    for ax, point, title in zip(axes, POINTS, POINT_LABELS):
        rs = [r for r in rows if r['input_order'] == 'bgr' and r['feature'] == point]
        for x, row in enumerate(rs):
            value = row['linear_CKA']
            low, high = row['date_bootstrap_95CI_lower'], row['date_bootstrap_95CI_upper']
            ax.bar(x, value, color=('#718bb0', '#13888b')[x], width=.55)
            ax.plot([x, x], [low, high], color='black', linewidth=1.4)
            ax.plot([x - .07, x + .07], [low, low], color='black')
            ax.plot([x - .07, x + .07], [high, high], color='black')
            ax.text(x, high + .025, f'{value:.4f}', ha='center', fontsize=11)
        ax.set_xticks([0, 1], ['Teacher vs\nsupervised student', 'Teacher vs\ndistilled student'])
        ax.set_ylim(0, 1.04)
        ax.set_ylabel('Linear CKA')
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('H120 | Full test set (N=8440) | BGR training protocol\n95% paired date-cluster bootstrap intervals; fixed seed2026 checkpoints', fontsize=12)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'cka_full_test_bgr.{ext}', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    for r, order in enumerate(ORDERS):
        for c, (point, title) in enumerate(zip(POINTS, POINT_LABELS)):
            ax = axes[r, c]
            a = matrices[order + '_' + point]
            im = ax.imshow(a, vmin=0, vmax=1, cmap='Blues')
            ax.set_title(f'{order.upper()} | {title}')
            ax.set_xticks(range(3), ['Teacher', 'Sup.', 'KD'])
            ax.set_yticks(range(3), ['Teacher', 'Sup.', 'KD'])
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f'{a[i,j]:.4f}', ha='center', va='center', color='white' if a[i,j] > .55 else 'black')
    fig.colorbar(im, ax=list(axes.flat), label='Linear CKA, shared scale', shrink=.7)
    fig.suptitle('H120 | Full test set | BGR-trained weights; RGB is an input-order sensitivity control', fontsize=13)
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'cka_model_matrices.{ext}', dpi=200)
    plt.close(fig)


def report(rows, differences, subset, audit, repetitions):
    lines = ['# 120min表征相似性：完整测试集线性CKA', '',
        '主分析使用原训练一致的BGR输入、完整8440个测试样本。RGB仅为原BGR权重下的输入顺序对照，未进行RGB重训。所有checkpoint均为seed2026、验证最佳权重。', '',
        '## 主要结果（BGR训练协议）', '',
        '| 特征位置 | 教师–监督学生CKA [95% CI] | 教师–蒸馏学生CKA [95% CI] | 配对差值KD−监督 [95% CI] |',
        '|---|---:|---:|---:|']
    for point, title in zip(POINTS, ('图像时序编码后', 'GHI时序编码后', '融合特征')):
        rs = [r for r in rows if r['input_order'] == 'bgr' and r['feature'] == point]
        delta = next(r for r in differences if r['input_order'] == 'bgr' and r['feature'] == point)
        f = lambda r: f"{r['linear_CKA']:.6f} [{r['date_bootstrap_95CI_lower']:.6f}, {r['date_bootstrap_95CI_upper']:.6f}]"
        lines.append(f"| {title} | {f(rs[0])} | {f(rs[1])} | {delta['delta_CKA']:+.6f} [{delta['date_bootstrap_95CI_lower']:+.6f}, {delta['date_bootstrap_95CI_upper']:+.6f}] |")
    lines += ['', '## 定义与可复现口径', '',
        '使用标准线性CKA：X、Y先按样本维对每个特征通道去均值，计算 ||XcᵀYc||F² / (||XcᵀXc||F ||YcᵀYc||F)。直接使用原始模型返回特征，不额外做逐样本L2归一化，不计算RBF核、不调带宽。', '',
        '图像表示为features[image]，即图像时序聚合及image_norm之后、GHI融合之前的128维向量，与Affinity对应相同特征位置。GHI表示为features[temporal]，均128维；fusion为融合后的表示，教师128维、两个学生256维。CKA允许两侧维数不同。', '',
        '从全部样本的float32前向特征计算全局中心化CKA，统计过程使用float64；不是逐批计算CKA再平均。独立用100样本的中心化Gram矩阵公式交叉核对数值，并核对自相似CKA=1。', '',
        f'按原始起报时间戳的日历日期分组，共{audit["dates"]}个日期簇；固定bootstrap种子{SEED}，有放回抽取同样数量的日期簇{repetitions}次。每次保留簇内所有样本并重新中心化，三个模型、三个特征点和两种输入使用相同重采样权重。区间为2.5%和97.5%百分位。配对差值直接由每次重采样的CKA差计算，不通过两个区间端点相减。', '',
        '日期簇区间反映固定checkpoint下测试日期组成的变化，不是多训练种子的置信区间。日历日期来自存储时间戳，不额外推断时区；邻近日之间仍可能相关，不能将此区间当作完整的时间独立性保证。', '',
        '没有新增天气筛选、改变数据划分、挑选最好结果或用测试结果选择模型。原100张含云图的CKA单独保存在cka_fixed100.csv，仅作原可视化子集对照，不代替完整测试集。', '',
        '## 文件', '',
        '- cka_full_test.csv：两种输入、三个特征位置的教师–学生CKA及日期簇区间。',
        '- cka_paired_differences.csv：KD相对监督的CKA配对差值和区间；不等同于预测误差变化。',
        '- cka_fixed100.csv：之前固定100样本、图像特征位置的结果。',
        '- cka_full_test_bgr.png/.pdf：论文主分析图。',
        '- cka_model_matrices.png/.pdf：三个模型的两两CKA矩阵，含RGB对照。',
        '- cka_model_matrices.npz：原始3×3矩阵；bootstrap_distribution.npz：完整重采样分布、日期及权重。',
        '- features/{bgr,rgb}/*.npz：完整测试集特征、预测、sample ID和时间戳。',
        '- extraction_audit.json、analysis_audit.json：来源SHA、预测一致性和计算核验。', '',
        '## 论文解释范围', '',
        'CKA更高支持所选特征位置的表征结构更相似，不等同于nRMSE更低或云区域关注更正确。CKA与Affinity相关，作为补充表征指标，不是完全独立的蒸馏成功证明。全模型之间的差异不能单独归因于某一项蒸馏损失。', '',
        '若论文方法描述为RGB预处理训练，应先统一RGB流程重训，再更新所有表格与图；本次BGR结果只对应现有模型的真实训练协议。', '',
        '方法引用：Kornblith et al., Similarity of Neural Network Representations Revisited, ICML 2019. https://proceedings.mlr.press/v97/kornblith19a.html', '']
    (HERE / 'report.md').write_text('\n'.join(lines))
    tex = ['% Existing BGR-trained checkpoints, complete H120 test set.', '\\begin{tabular}{lccc}', '\\hline',
           'Feature & Teacher--Sup. CKA & Teacher--KD CKA & Difference \\\\', '\\hline']
    for point, title in zip(POINTS, POINT_LABELS):
        rs = [r for r in rows if r['input_order'] == 'bgr' and r['feature'] == point]
        d = next(r for r in differences if r['input_order'] == 'bgr' and r['feature'] == point)
        tex.append(f"{title} & {rs[0]['linear_CKA']:.4f} & {rs[1]['linear_CKA']:.4f} & {d['delta_CKA']:+.4f} \\\\")
    tex += ['\\hline', '\\end{tabular}', '% 95% paired date-cluster bootstrap intervals are in cka_full_test.csv and cka_paired_differences.csv.']
    (HERE / 'cka_table.tex').write_text('\n'.join(tex) + '\n')


def analyze(repetitions):
    cfg, entries, cfg_path = context()
    audit = json.loads((HERE / 'extraction_audit.json').read_text())
    dates = np.asarray([t[:10] for t in cfg['splits']['test']['timestamps']])
    unique_dates, groups = np.unique(dates, return_inverse=True)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(unique_dates), np.full(len(unique_dates), 1 / len(unique_dates)), size=repetitions)
    rows, differences, matrices, subset, distributions = [], [], {}, [], {}
    crosscheck_error = 0.
    for order in ORDERS:
        values = load_features(order, cfg, entries, audit)
        for point in POINTS:
            xs = [values[r][point] for r in ROLES]
            matrix = np.asarray([[linear_cka(x, y) for y in xs] for x in xs])
            assert np.allclose(np.diag(matrix), 1, atol=1e-10) and np.allclose(matrix, matrix.T, atol=1e-10)
            matrices[order + '_' + point] = matrix
            boot = date_bootstrap(xs, groups, weights)
            distributions[order + '_' + point] = boot
            for j, role in enumerate(ROLES[1:]):
                ci = np.quantile(boot[:, j], [.025, .975])
                rows.append(dict(horizon_min=120, input_order=order, feature=point, pair='teacher_vs_' + role,
                    samples=len(dates), date_clusters=len(unique_dates), teacher_dimension=xs[0].shape[1], student_dimension=xs[j + 1].shape[1],
                    linear_CKA=float(matrix[0, j + 1]), date_bootstrap_95CI_lower=float(ci[0]), date_bootstrap_95CI_upper=float(ci[1]),
                    bootstrap_repetitions=repetitions, bootstrap_seed=SEED, training_seed=2026))
            ci = np.quantile(boot[:, 2], [.025, .975])
            differences.append(dict(horizon_min=120, input_order=order, feature=point, samples=len(dates), date_clusters=len(unique_dates),
                delta_CKA=float(matrix[0, 2] - matrix[0, 1]), date_bootstrap_95CI_lower=float(ci[0]), date_bootstrap_95CI_upper=float(ci[1]), bootstrap_repetitions=repetitions))
            print(f'CKA {order}/{point}: Sup={matrix[0,1]:.6f}, KD={matrix[0,2]:.6f}, delta={matrix[0,2]-matrix[0,1]:+.6f}', flush=True)
        for role in ROLES[1:]:
            source = ROOT / 'paper_experiments/distillation_matrices_h120' / order
            x = np.load(source / 'features_teacher.npz')['image_feature']
            y = np.load(source / f'features_{role}.npz')['image_feature']
            value, gram = linear_cka(x, y), gram_cka(x, y)
            crosscheck_error = max(crosscheck_error, abs(value - gram))
            assert abs(value - gram) < 1e-10
            assert abs(linear_cka(x, x) - 1) < 1e-10
            subset.append(dict(horizon_min=120, input_order=order, feature='image', samples=100,
                pair='teacher_vs_' + role, linear_CKA=value, cohort='Previously fixed cloudy-image visualization subset; not the full test set'))
        del values
    # An exact weighted-moment bootstrap check on one explicit resample.
    values = load_features('bgr', cfg, entries, audit)
    selected = np.concatenate([np.flatnonzero(groups == i) for i, count in enumerate(weights[0]) for _ in range(int(count))])
    xs = [values[r]['image'][selected] for r in ROLES]
    direct = np.asarray([linear_cka(xs[0], xs[1]), linear_cka(xs[0], xs[2])])
    np.testing.assert_allclose(direct, distributions['bgr_image'][0, :2], rtol=1e-9, atol=1e-10)
    write_csv(HERE / 'cka_full_test.csv', rows)
    write_csv(HERE / 'cka_paired_differences.csv', differences)
    write_csv(HERE / 'cka_fixed100.csv', subset)
    np.savez_compressed(HERE / 'cka_model_matrices.npz', **matrices)
    np.savez_compressed(HERE / 'bootstrap_distribution.npz', date_clusters=unique_dates, date_weights=weights, **distributions)
    plots(rows, matrices)
    report(rows, differences, subset, audit, repetitions)
    save_json(HERE / 'analysis_audit.json', dict(passed=True, samples=len(dates), date_clusters=len(unique_dates),
        estimator='standard centered linear CKA using unnormalized model features, FP64 statistics',
        global_centering=True, minibatch_CKA_averaging=False, feature_row_L2_normalization=False,
        feature_vs_Gram_max_difference=crosscheck_error, direct_bootstrap_vs_sufficient_moment_verified=True,
        bootstrap_repetitions=repetitions, paired_date_clusters=True, seed=SEED,
        training_seeds_available=[2026], between_training_seed_uncertainty_measured=False,
        protocol_sha256=sha(cfg_path), feature_file_sha256={str(p.relative_to(HERE)): sha(p) for p in (HERE / 'features').rglob('*.npz')},
        reference='https://proceedings.mlr.press/v97/kornblith19a.html'))
    print('ANALYSIS COMPLETE ' + json.dumps(differences), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('all', 'extract', 'analyze'), default='all')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    assert args.bootstrap >= 1000
    if args.stage in ('all', 'extract'):
        extract(args.batch_size, args.workers)
    if args.stage in ('all', 'analyze'):
        analyze(args.bootstrap)


if __name__ == '__main__':
    main()
