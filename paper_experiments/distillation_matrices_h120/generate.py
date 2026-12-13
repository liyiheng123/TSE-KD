#!/usr/bin/env python3
"""Visualize the actual H120 image-affinity and trained temporal Micro-OT."""
import csv
from datetime import datetime
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/solar_kd_matrix_mpl')
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from solar_kd.temporal_replacements import H60TransformerTeacher, H60LMPStudent
from solar_kd.tri_distillation import TemporalFeatureCapture, MicroOT, cosine_transport

ROLES = ('teacher', 'supervised_student_shuffle', 'full_kd_student_shuffle')
LABELS = ('Teacher', 'Supervised student', 'Distilled student')
ORDERS = ('rgb', 'bgr')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(cfg, entries, selection):
    data = {order: {} for order in ORDERS}
    rgb_reference = {(r['model'], r['h5_index']): r['prediction_Wm2'] for r in json.loads((ROOT / 'paper_experiments/sky_activations_h120_rgb/feature_audit.json').read_text())}
    pixels, history = [], []
    with h5py.File(cfg['dataset'], 'r', locking=False) as h:
        for row in selection:
            i = row['h5_index']
            assert i in cfg['splits']['test']['indices']
            pixels.append(h['test/image_log'][i])
            history.append(h['test/irradiance_log'][i].astype(np.float32))
    pixels, history = np.stack(pixels), np.stack(history)
    prediction_checks = []
    for entry in entries:
        role = entry['role']
        is_teacher = role == 'teacher'
        path = ROOT / entry['best_checkpoint']
        assert sha(path) == entry['best_sha256']
        settings = dict(cfg['teacher_model' if is_teacher else 'student_model'])
        settings.pop('model_type', None)
        settings['pretrained_backbone'] = False
        model = (H60TransformerTeacher if is_teacher else H60LMPStudent)(**settings)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['horizons_min'] == [120]
        model.load_state_dict(saved['model_state_dict'], strict=True)
        model = model.cuda().eval().requires_grad_(False)
        projectors = {}
        if role == ROLES[2]:
            for branch in ('image', 'ghi'):
                micro = MicroOT(latent_tokens=cfg['latent_tokens'], epsilon=cfg['sinkhorn_epsilon'], iterations=cfg['sinkhorn_iterations'])
                prefix = f'micro.{branch}.'
                weights = {k[len(prefix):]: v for k, v in saved['aligner_state_dict'].items() if k.startswith(prefix)}
                assert weights
                micro.load_state_dict(weights, strict=True)
                projectors[branch] = micro.cuda().eval().requires_grad_(False)
        del saved
        capture = TemporalFeatureCapture(model, 'teacher' if is_teacher else 'student')
        with np.load(ROOT / entry['run_directory'] / 'test_predictions.npz') as z:
            bgr_reference = {int(i): float(p) for i, p in zip(z['indices'], z['prediction'].reshape(-1))}
        chunks = {order: {} for order in ORDERS}
        for start in range(0, len(selection), 16):
            end = min(start + 16, len(selection))
            bgr = torch.from_numpy(np.ascontiguousarray(pixels[start:end, ::-1].transpose(0, 1, 4, 2, 3))).cuda().float().mul(1 / 255)
            ghi = torch.from_numpy(np.ascontiguousarray(history[start:end, ::-1])).cuda()
            for order in ORDERS:
                images = bgr[:, :, [2, 1, 0]].contiguous() if order == 'rgb' else bgr
                if order == 'rgb':
                    assert torch.equal(images[:, :, 0], bgr[:, :, 2]) and torch.equal(images[:, :, 2], bgr[:, :, 0])
                with torch.inference_mode():
                    prediction, features = capture(images, ghi)
                    batch = {'image_feature': features['image'].float().cpu(), 'prediction': prediction.float().cpu()}
                    if is_teacher:
                        for branch, key in (('image', 'image_tokens'), ('ghi', 'ghi_tokens')):
                            batch[branch + '_time_tokens'] = features[key].float().cpu()
                    elif projectors:
                        for branch, key in (('image', 'image_tokens'), ('ghi', 'ghi_tokens')):
                            pooled = features[key].float().mean(dim=1)
                            batch[branch + '_latent_tokens'] = projectors[branch].projector(pooled).reshape(end - start, cfg['latent_tokens'], 128).cpu()
                    for key, tensor in batch.items():
                        assert torch.isfinite(tensor).all()
                        chunks[order].setdefault(key, []).append(tensor.clone())
                    for j, row in enumerate(selection[start:end]):
                        reference = rgb_reference[(role, row['h5_index'])] if order == 'rgb' else bgr_reference[row['h5_index']]
                        value = float(prediction[j, 0])
                        assert np.isclose(value, reference, rtol=1e-3, atol=.1), (role, order, row['h5_index'], value, reference)
                        prediction_checks.append(dict(model=role, input_order=order, h5_index=row['h5_index'], prediction_Wm2=value, reference_Wm2=reference, difference_Wm2=abs(value - reference)))
            print(f'FEATURES {role}: {end}/{len(selection)} (RGB+BGR)', flush=True)
        capture.close()
        for order in ORDERS:
            data[order][role] = {key: torch.cat(values).numpy() for key, values in chunks[order].items()}
            assert data[order][role]['image_feature'].shape == (100, 128)
            np.savez_compressed(HERE / order / f'features_{role}.npz', **data[order][role])
        assert sha(path) == entry['best_sha256']
        del model, capture, projectors, chunks
        torch.cuda.empty_cache()
    write_csv(HERE / 'prediction_consistency.csv', prediction_checks)
    return data, max(r['difference_Wm2'] for r in prediction_checks)


def affinity(data, selection, out):
    matrices = {}
    for role in ROLES:
        features = F.normalize(torch.from_numpy(data[role]['image_feature']).float(), dim=-1)
        g = (features @ features.T).numpy()
        assert np.allclose(g, g.T, atol=1e-6) and np.allclose(np.diag(g), 1, atol=2e-5)
        assert np.isfinite(g).all() and g.min() >= -1.00001 and g.max() <= 1.00001
        matrices[role] = g
        with (out / f'affinity_{role}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['h5_index'] + [r['h5_index'] for r in selection])
            writer.writerows([[row['h5_index']] + g[i].tolist() for i, row in enumerate(selection)])
    teacher, sup, kd = [matrices[role] for role in ROLES]
    upper = np.triu_indices(100, 1)
    errors = [np.abs(sup - teacher), np.abs(kd - teacher)]
    metric_rows = []
    for role in ROLES[1:]:
        error = matrices[role] - teacher
        metric_rows.append(dict(model=role, affinity_MSE_all_entries=float(np.mean(error ** 2)),
            affinity_MSE_unique_offdiagonal=float(np.mean(error[upper] ** 2)),
            affinity_MAE_unique_offdiagonal=float(np.abs(error[upper]).mean()),
            pairwise_similarity_Pearson=float(np.corrcoef(matrices[role][upper], teacher[upper])[0, 1])))
    write_csv(out / 'affinity_metrics.csv', metric_rows)
    np.savez_compressed(out / 'affinity_matrices.npz', **matrices,
        supervised_minus_teacher=sup - teacher, distilled_minus_teacher=kd - teacher,
        absolute_error_reduction=errors[0] - errors[1])
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.6), layout='constrained')
    for ax, matrix, name in zip(axes[0], (teacher, sup, kd), LABELS):
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap='coolwarm', interpolation='nearest')
        ax.set_title(name + ' | image Affinity')
    fig.colorbar(im, ax=list(axes[0]), shrink=.85, label='Cosine similarity (shared scale)')
    limit = max(float(e.max()) for e in errors)
    for ax, error, row in zip(axes[1, :2], errors, metric_rows):
        im = ax.imshow(error, vmin=0, vmax=max(limit, 1e-8), cmap='magma', interpolation='nearest')
        ax.set_title(f"|{LABELS[ROLES.index(row['model'])]} - Teacher|\nAffinity MSE = {row['affinity_MSE_all_entries']:.5f}")
    fig.colorbar(im, ax=list(axes[1, :2]), shrink=.85, label='Absolute relation error (shared scale)')
    reduction = errors[0] - errors[1]
    limit = max(float(np.abs(reduction).max()), 1e-8)
    im = axes[1, 2].imshow(reduction, vmin=-limit, vmax=limit, cmap='BrBG', interpolation='nearest')
    axes[1, 2].set_title('Absolute error reduction\nGreen: KD closer; brown: supervised closer')
    fig.colorbar(im, ax=axes[1, 2], shrink=.85, label='|Sup - T| - |KD - T|')
    for ax in axes.flat:
        ax.set_xticks([0, 24, 49, 74, 99], [1, 25, 50, 75, 100])
        ax.set_yticks([0, 24, 49, 74, 99], [1, 25, 50, 75, 100])
        ax.set_xlabel('Sample number (same chronological order)')
        ax.set_ylabel('Sample number')
    fig.suptitle(f"H120 | {out.name.upper()} input | 100 fixed test samples | Post-temporal image features\nExisting BGR-trained checkpoints; RGB is an input-order comparison", fontsize=14)
    fig.savefig(out / 'affinity_comparison.png', dpi=180)
    fig.savefig(out / 'affinity_comparison.pdf')
    plt.close(fig)
    return metric_rows


def draw_ot(ax, matrix, branch, is_plan, annotate=True):
    im = ax.imshow(matrix, vmin=0, vmax=1 / 3 if is_plan else 2,
                   cmap='Blues' if is_plan else 'viridis', interpolation='nearest', aspect='auto')
    ax.set_xticks(range(4), ['H1 oldest', 'H2', 'H3', 'H4 current'], fontsize=8)
    ax.set_yticks(range(3), ['Latent 1', 'Latent 2', 'Latent 3'], fontsize=8)
    ax.set_title(f"{branch} | {'OT transport mass' if is_plan else 'Cosine transport cost'}", fontsize=10)
    if annotate:
        for i in range(3):
            for j in range(4):
                threshold = (1 / 6 if is_plan else 1)
                color = 'white' if (matrix[i, j] > threshold if is_plan else matrix[i, j] < threshold) else 'black'
                ax.text(j, i, f'{matrix[i,j]:.4f}' if is_plan else f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=9, color=color)
    return im


def temporal_ot(data, selection, cfg, out):
    raw, metrics = {}, []
    teacher, student = data[ROLES[0]], data[ROLES[2]]
    for branch in ('image', 'ghi'):
        t = torch.from_numpy(teacher[branch + '_time_tokens']).float()
        s = torch.from_numpy(student[branch + '_latent_tokens']).float()
        assert t.shape == (100, 4, 128) and s.shape == (100, 3, 128)
        with torch.inference_mode():
            loss, plan = cosine_transport(s, t, cfg['sinkhorn_epsilon'], cfg['sinkhorn_iterations'], return_plan=True)
            cost = (1 - F.normalize(s, dim=-1) @ F.normalize(t, dim=-1).transpose(1, 2)).clamp(0, 2)
            torch.testing.assert_close(loss, (plan * cost).sum((1, 2)))
        assert torch.isfinite(plan).all() and (plan >= 0).all()
        assert torch.allclose(plan.sum((1, 2)), torch.ones(100), atol=1e-5)
        raw[branch + '_cost'] = cost.numpy()
        raw[branch + '_plan'] = plan.numpy()
        raw[branch + '_teacher_time_tokens'] = t.numpy()
        raw[branch + '_student_latent_tokens'] = s.numpy()
        for i, row in enumerate(selection):
            metrics.append(dict(branch=branch, h5_index=row['h5_index'], ot_transport_cost=float(loss[i]),
                max_row_marginal_error=float((plan[i].sum(1) - 1 / 3).abs().max()),
                max_column_marginal_error=float((plan[i].sum(0) - 1 / 4).abs().max())))
    np.savez_compressed(out / 'temporal_ot_matrices.npz', **raw)
    write_csv(out / 'temporal_ot_metrics.csv', metrics)
    dest = out / 'temporal_ot'
    dest.mkdir(exist_ok=True)
    for i, row in enumerate(selection):
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), layout='constrained')
        for r, branch in enumerate(('image', 'ghi')):
            for c, is_plan in enumerate((False, True)):
                key = branch + ('_plan' if is_plan else '_cost')
                im = draw_ot(axes[r, c], raw[key][i], branch.upper(), is_plan)
                fig.colorbar(im, ax=axes[r, c], shrink=.85, label='Transport mass' if is_plan else '1 - cosine similarity')
        fig.suptitle(f"H120 | {out.name.upper()} | ID {row['h5_index']} | {row['origin_timestamp']}\nTrained KD projectors: 3 latent tokens to 4 teacher history tokens; epsilon=0.1, 20 iterations", fontsize=11)
        fig.savefig(dest / f"{row['h5_index']:05d}.png", dpi=120)
        plt.close(fig)
        if (i + 1) % 20 == 0:
            print(f'OT PLOTS {out.name}: {i + 1}/100', flush=True)
    fig, axes = plt.subplots(6, 4, figsize=(15, 15), layout='constrained')
    for r, pos in enumerate(np.linspace(0, 99, 6, dtype=int)):
        for c, (branch, is_plan) in enumerate((('image', False), ('image', True), ('ghi', False), ('ghi', True))):
            im = draw_ot(axes[r, c], raw[branch + ('_plan' if is_plan else '_cost')][pos], branch.upper(), is_plan, annotate=False)
            if c == 0:
                axes[r, c].set_ylabel(f"ID {selection[pos]['h5_index']}\nStudent latent token", fontsize=9)
    fig.colorbar(axes[0, 0].images[0], ax=list(axes[:, (0, 2)].flat), shrink=.3, label='Cost, shared [0,2]')
    fig.colorbar(axes[0, 1].images[0], ax=list(axes[:, (1, 3)].flat), shrink=.3, label='Mass, shared [0,1/3]')
    fig.suptitle(f'H120 {out.name.upper()} | Micro-OT | Six fixed examples, same sample positions as activation preview', fontsize=14)
    fig.savefig(out / 'ot_preview_6_samples.png', dpi=140)
    plt.close(fig)
    return dict(mean_image_OT=float(np.mean([r['ot_transport_cost'] for r in metrics if r['branch'] == 'image'])),
        mean_GHI_OT=float(np.mean([r['ot_transport_cost'] for r in metrics if r['branch'] == 'ghi'])),
        max_row_marginal_error=max(r['max_row_marginal_error'] for r in metrics),
        max_column_marginal_error=max(r['max_column_marginal_error'] for r in metrics))


def gallery(selection, all_metrics):
    cards = []
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        cards.append(f'<article data-search="{row["h5_index"]} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · ID {row["h5_index"]} · {row["origin_timestamp"]}</h2><a href="rgb/temporal_ot/{stem}.png"><img loading="lazy" src="rgb/temporal_ot/{stem}.png" alt="RGB image and GHI Micro-OT matrices"></a><p><a href="bgr/temporal_ot/{stem}.png">同一样本BGR训练协议对照</a></p></article>')
    text = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>120min 蒸馏结构矩阵</title><style>body{font:16px system-ui;background:#edf2f7;color:#162538;max-width:1350px;margin:auto;padding:24px}header,article{background:white;padding:22px;border-radius:10px;margin:18px 0}h1{font-size:26px}h2{font-size:18px}p{line-height:1.7}img{width:100%;height:auto}a{color:#175cb7}input{font:inherit;padding:10px;width:90%}</style><header><h1>120 min：真实蒸馏结构矩阵</h1><p>同一批100个样本、71个日期；教师、监督学生、完整蒸馏学生各使用其验证最佳权重。主图为RGB输入对照，另提供BGR训练协议版本。权重均仍为BGR训练，没有RGB重训。</p><p>Affinity = normalize(F) × normalize(F)<sup>T</sup>，F为图像时序聚合后的128维表示。横纵轴是测试样本，不是天空位置。三个矩阵使用同一色标和样本顺序。下排展示学生与教师的绝对差异及蒸馏学生相对监督学生的差异减少。</p><a href="rgb/affinity_comparison.png"><img src="rgb/affinity_comparison.png" alt="RGB image Affinity comparison"></a><p><a href="rgb/affinity_comparison.pdf">RGB版PDF</a> · <a href="bgr/affinity_comparison.png">BGR训练协议版</a> · <a href="bgr/affinity_comparison.pdf">BGR版PDF</a> · <a href="rgb/affinity_metrics.csv">RGB矩阵误差</a> · <a href="bgr/affinity_metrics.csv">BGR矩阵误差</a></p><p>Micro-OT使用最佳蒸馏checkpoint中的真实投影器：3个学生潜在token与4个教师历史token构成3×4矩阵。代价为1−余弦相似度，传输计划为原20轮Sinkhorn结果；不按图单独拉伸。监督学生没有训练对应投影器，因此不伪造其OT对比。</p><p><a href="rgb/ot_preview_6_samples.png">RGB六样本OT预览</a> · <a href="bgr/ot_preview_6_samples.png">BGR六样本OT预览</a> · <a href="selection.csv">样本索引</a> · <a href="README.md">方法与文件说明</a> · <a href="summary.json">数值汇总</a></p><input id="q" placeholder="按样本ID或日期查找OT矩阵"><p id="count">100 / 100</p></header>''' + ''.join(cards) + '''<script>document.getElementById('q').addEventListener('input',e=>{let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!a.dataset.search.includes(e.target.value.trim());if(!a.hidden)n++});document.getElementById('count').textContent=`${n} / 100`})</script></html>'''
    (HERE / 'index.html').write_text(text)


def main():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    source = ROOT / 'paper_experiments/sky_heatmaps_h120'
    selection = json.loads((source / 'selection.json').read_text())
    assert len(selection) == len({r['h5_index'] for r in selection}) == 100
    for name in ('selection.json', 'selection.csv'):
        shutil.copyfile(source / name, HERE / name)
    for order in ORDERS:
        (HERE / order).mkdir(exist_ok=True)
    entries = [e for e in json.loads((ROOT / 'retained_models.json').read_text()) if e['horizon_min'] == 120]
    assert tuple(e['role'] for e in entries) == ROLES
    cfg = json.loads((ROOT / 'paper_experiments/single_horizon_transfer_h120/protocol.json').read_text())
    assert cfg['latent_tokens'] == 3 and cfg['sinkhorn_epsilon'] == .1 and cfg['sinkhorn_iterations'] == 20
    data, max_difference = extract(cfg, entries, selection)
    summary = {}
    for order in ORDERS:
        out = HERE / order
        summary[order] = dict(affinity=affinity(data[order], selection, out), temporal_OT=temporal_ot(data[order], selection, cfg, out))
    save_json(HERE / 'summary.json', summary)
    gallery(selection, summary)
    audit = dict(passed=True, started=started, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        samples=100, dates=len({r['origin_timestamp'][:10] for r in selection}), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        affinity_feature='model return features[image], post-temporal image_norm, dimension 128',
        affinity_formula='G=F.normalize(F,dim=-1) @ F.normalize(F,dim=-1).T; MSE comparison is the exact image_relation formula',
        OT_projectors='Best KD checkpoint aligner_state_dict micro.image and micro.ghi; strict load; no supervised random projector used',
        OT_shape=[100,3,4], epsilon=.1, iterations=20,
        color_orders=list(ORDERS), weight_training_order='BGR', RGB_retrained=False,
        checkpoint_hashes_unchanged=True, max_prediction_reference_difference_Wm2=max_difference,
        source_selection_sha256=sha(source / 'selection.json'), selection_sha256=sha(HERE / 'selection.json'),
        model_checkpoints={e['role']: dict(path=e['best_checkpoint'], sha256=e['best_sha256']) for e in entries},
        OT_png_counts={order:len(list((HERE / order / 'temporal_ot').glob('*.png'))) for order in ORDERS})
    assert audit['OT_png_counts'] == {'rgb':100,'bgr':100}
    save_json(HERE / 'audit.json', audit)
    print('COMPLETE '+json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
