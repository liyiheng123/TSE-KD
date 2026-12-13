#!/usr/bin/env python3
"""Forward-only feature activations; optional explicit RGB-input comparison."""
import argparse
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
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / 'sky_heatmaps_h120'
sys.path.insert(0, str(ROOT / 'src'))
from solar_kd.temporal_replacements import H60TransformerTeacher, H60LMPStudent

STAGES = ('early', 'middle', 'late')
LABELS = {'teacher': 'Teacher', 'supervised_student_shuffle': 'Supervised student',
          'full_kd_student_shuffle': 'Distilled student'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def font(size=14):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)


def upsample(array):
    return cv2.resize(array, (256, 256), interpolation=cv2.INTER_LINEAR)


def normalize(array):
    span = float(np.ptp(array))
    return np.zeros_like(array) if span < 1e-12 else (array - array.min()) / span


def colorize(array):
    return cv2.applyColorMap(np.round(array * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]


def save_png(image, path):
    image.save(path, compress_level=1)


def channel_grid(features, path, title):
    # Select channels by spatial variance, never by labels or teacher similarity.
    ranking = np.argsort(-features.var(axis=(1, 2)), kind='stable')[:16]
    canvas = Image.new('RGB', (4 * 164 + 10, 4 * 185 + 78), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill='#17283d', font=font(15))
    draw.text((10, 31), 'Middle stage: 16 channels ranked by spatial variance', fill='#334155', font=font(13))
    draw.text((10, 51), 'Signed activation: blue < 0, white = 0, red > 0; per-channel scale', fill='#334155', font=font(12))
    for n, channel in enumerate(ranking):
        a = features[channel]
        bound = max(float(np.abs(a).max()), 1e-12)
        signed = cv2.resize(a / bound, (152, 152), interpolation=cv2.INTER_LINEAR)
        strength = np.abs(signed)
        rgb = np.ones((152, 152, 3), dtype=np.float32)
        rgb[..., 0] -= np.maximum(-signed, 0)
        rgb[..., 2] -= np.maximum(signed, 0)
        rgb[..., 1] -= strength
        x, y = 10 + (n % 4) * 164, 78 + (n // 4) * 185
        canvas.paste(Image.fromarray(np.round(rgb * 255).astype(np.uint8)), (x, y))
        draw.text((x, y + 155), f'Ch {channel} | +/-{bound:.3g}', fill='#334155', font=font(12))
    save_png(canvas, path)
    return ranking.tolist()


def render(selection, entries, input_order):
    dest = HERE / 'comparisons'
    dest.mkdir(exist_ok=True)
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        with Image.open(HERE / 'originals' / f'{stem}.png') as original:
            canvas = Image.new('RGB', (1094, 1045), 'white')
            draw = ImageDraw.Draw(canvas)
            draw.text((14, 9), f"H120 features | {input_order.upper()} input | ID {row['h5_index']} | {row['origin_timestamp']}", fill='#17283d', font=font(18))
            subtitle = 'Existing BGR-trained weights; RGB inference only. All four historical images/GHI retained.' if input_order == 'rgb' else 'Forward features of the current image; all four historical images/GHI are used by the model.'
            draw.text((14, 37), subtitle, fill='#334155', font=font(14))
            for col, title in enumerate(['Original'] + [LABELS[e['role']] for e in entries]):
                draw.text((14 + col * 270, 65), title, fill='#17283d', font=font(15))
            for s, stage in enumerate(STAGES):
                y = 92 + s * 302
                canvas.paste(original, (14, y))
                draw.text((14, y + 260), stage.capitalize() + ' visual stage', fill='#17283d', font=font(14))
                for col, entry in enumerate(entries, 1):
                    with Image.open(HERE / 'overlays' / entry['role'] / stage / f'{stem}.png') as im:
                        canvas.paste(im, (14 + col * 270, y))
                    layer = f'blocks.{(3, 7, 11)[s]} output' if entry['role'] == 'teacher' else f'features.{(3, 8, 12)[s]} output'
                    draw.text((14 + col * 270, y + 260), layer, fill='#334155', font=font(12))
            bar = colorize(np.tile(np.linspace(0, 1, 256, dtype=np.float32), (13, 1)))
            canvas.paste(Image.fromarray(bar), (14, 1007))
            draw.text((282, 1005), 'Channel RMS: low to high; each map normalized separately', fill='#334155', font=font(12))
            draw.text((14, 1026), 'Feature response magnitude; independent of forecast gradients. Not a cloud probability map.', fill='#334155', font=font(12))
            save_png(canvas, dest / f'{stem}_three_stages.png')
    canvas = Image.new('RGB', (1024, 1768), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, title in enumerate(['Original'] + [LABELS[e['role']] for e in entries]):
        draw.text((col * 256 + 5, 8), title, fill='black', font=font(15))
    draw.text((5, 26), f'{input_order.upper()} input | Existing BGR-trained weights | Forward activations', fill='#334155', font=font(12))
    for n, pos in enumerate(np.linspace(0, len(selection) - 1, 6, dtype=int)):
        row = selection[pos]
        stem = f"{row['h5_index']:05d}"
        paths = [HERE / 'originals' / f'{stem}.png'] + [HERE / 'overlays' / e['role'] / 'middle' / f'{stem}.png' for e in entries]
        y = 40 + n * 288
        for col, path in enumerate(paths):
            with Image.open(path) as im:
                canvas.paste(im, (col * 256, y))
        draw.text((5, y + 259), f"ID {row['h5_index']} | {row['origin_timestamp']} | Middle-stage channel RMS", fill='black', font=font(12))
    save_png(canvas, HERE / 'preview_6_samples.png')
    if input_order == 'rgb':
        canvas = Image.new('RGB', (1792, 1800), 'white')
        draw = ImageDraw.Draw(canvas)
        titles = ['Original', 'Teacher BGR', 'Teacher RGB', 'Sup. student BGR', 'Sup. student RGB', 'KD student BGR', 'KD student RGB']
        for col, title in enumerate(titles):
            draw.text((col * 256 + 5, 8), title, fill='black', font=font(15))
        draw.text((5, 31), 'Same model weights and scenes; input order changes only. Middle-stage RMS; each map normalized independently.', fill='#334155', font=font(14))
        for n, pos in enumerate(np.linspace(0, len(selection) - 1, 6, dtype=int)):
            row = selection[pos]
            stem = f"{row['h5_index']:05d}"
            paths = [HERE / 'originals' / f'{stem}.png']
            for e in entries:
                paths.extend([ROOT / 'paper_experiments/sky_activations_h120/overlays' / e['role'] / 'middle' / f'{stem}.png', HERE / 'overlays' / e['role'] / 'middle' / f'{stem}.png'])
            y = 64 + n * 288
            for col, path in enumerate(paths):
                with Image.open(path) as im:
                    canvas.paste(im, (col * 256, y))
            draw.text((5, y + 259), f"ID {row['h5_index']} | {row['origin_timestamp']}", fill='black', font=font(12))
        save_png(canvas, HERE / 'rgb_vs_bgr_preview.png')
    cards = []
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        links = ' · '.join(f'<a href="channels/{e["role"]}/{stem}_middle_channels.png">{LABELS[e["role"]]}: 16通道</a>' for e in entries)
        cards.append(f'<article data-search="{row["h5_index"]} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · ID {row["h5_index"]} · {row["origin_timestamp"]}</h2><a href="comparisons/{stem}_three_stages.png"><img loading="lazy" src="comparisons/{stem}_three_stages.png" alt="Three-model feature activation comparison"></a><p>{links}</p></article>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>120min 特征激活图册</title><style>body{font:16px system-ui;background:#edf2f7;color:#162538;max-width:1180px;margin:auto;padding:24px}header,article{background:white;padding:20px;border-radius:10px;margin-bottom:20px}h1{font-size:26px}h2{font-size:16px}p{line-height:1.7}img{width:100%;height:auto}a{color:#175cb7}input{font:inherit;padding:10px;width:90%}</style><header><h1>120 min：100张天空图像的特征激活</h1><p>列顺序：原图、监督教师、随机采样监督学生、完整蒸馏学生。每张含浅、中、深三层。直接汇总前向特征的通道RMS，不计算预测梯度。各图单独归一化，颜色不能用于比较模型间的绝对激活强弱。</p><p>点击各样本下方链接，可查看对应模型中层的16个独立通道，按空间方差排序，红色为正、蓝色为负。样本沿用之前固定的100张，覆盖71个日期；没有按激活效果更换样本。</p><p><a href="preview_6_samples.png">六样本预览</a> · <a href="selection.csv">样本清单</a> · <a href="README.md">方法说明</a> · <a href="../sky_heatmaps_h120/index.html">之前的Grad-CAM图册</a></p><input id="q" placeholder="按测试ID或日期搜索"><p id="count">100 / 100</p></header>''' + ''.join(cards) + '''<script>document.getElementById('q').addEventListener('input',e=>{let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!a.dataset.search.includes(e.target.value.trim());if(!a.hidden)n++});document.getElementById('count').textContent=`${n} / 100`})</script></html>'''
    if input_order == 'rgb':
        page = page.replace('<title>120min 特征激活图册</title>', '<title>120min RGB输入特征激活图册</title>')
        page = page.replace('<h1>120 min：100张天空图像的特征激活</h1>', '<h1>120 min：RGB输入特征激活图册</h1><p><strong>输入已在进入模型前由BGR转换为RGB，然后执行ImageNet归一化。</strong>沿用现有BGR训练权重，本图册是输入顺序对照，未进行RGB重训。</p><p><a href="rgb_vs_bgr_preview.png">BGR/RGB并排预览</a> · <a href="rgb_prediction_comparison.csv">同一批样本的预测变化</a> · <a href="../sky_activations_h120/index.html">原BGR输入图册</a></p>')
    (HERE / 'index.html').write_text(page)


def main():
    global HERE
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-order', choices=('bgr', 'rgb'), default='bgr')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.output_dir:
        HERE = args.output_dir.resolve()
    elif args.input_order == 'rgb':
        HERE = HERE.with_name('sky_activations_h120_rgb')
    HERE.mkdir(parents=True, exist_ok=True)
    if args.input_order == 'rgb':
        assert HERE != Path(__file__).resolve().parent, 'RGB diagnostics must preserve the original BGR outputs'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selection = json.loads((SOURCE / 'selection.json').read_text())
    assert len(selection) == len({r['h5_index'] for r in selection}) == 100
    for name in ('selection.json', 'selection.csv'):
        shutil.copyfile(SOURCE / name, HERE / name)
    entries = [e for e in json.loads((ROOT / 'retained_models.json').read_text()) if e['horizon_min'] == 120]
    assert [e['role'] for e in entries] == ['teacher', 'supervised_student_shuffle', 'full_kd_student_shuffle']
    cfg = json.loads((ROOT / 'paper_experiments/single_horizon_transfer_h120/protocol.json').read_text())
    (HERE / 'originals').mkdir(exist_ok=True)
    pixels, ghis = [], []
    with h5py.File(cfg['dataset'], 'r', locking=False) as h:
        for row in selection:
            index = row['h5_index']
            assert index in cfg['splits']['test']['indices']
            pixels.append(h['test/image_log'][index])
            ghis.append(h['test/irradiance_log'][index].astype(np.float32))
            save_png(Image.fromarray(pixels[-1][0, ..., ::-1].copy()), HERE / 'originals' / f'{index:05d}.png')
    records = []
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    for entry in entries:
        role = entry['role']
        teacher = role == 'teacher'
        path = ROOT / entry['best_checkpoint']
        assert sha(path) == entry['best_sha256']
        settings = dict(cfg['teacher_model' if teacher else 'student_model'])
        settings.pop('model_type', None)
        settings['pretrained_backbone'] = False
        model = (H60TransformerTeacher if teacher else H60LMPStudent)(**settings)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['horizons_min'] == [120]
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        del checkpoint
        model = model.cuda().eval().requires_grad_(False)
        layers = {stage: (f'image_encoder.blocks.{n}', model.image_encoder.blocks[n]) for stage, n in zip(STAGES, (3, 7, 11))} if teacher else {stage: (f'image_encoder.{n}', model.image_encoder[n]) for stage, n in zip(STAGES, (3, 8, 12))}
        captured, handles = {}, []
        input_capture = {}
        if args.input_order == 'rgb':
            def capture_encoder_input(module, inputs):
                input_capture['normalized'] = inputs[0].detach().clone()
            handles.append(model.image_encoder.register_forward_pre_hook(capture_encoder_input))
        for stage, (_, module) in layers.items():
            def hook(module, inputs, output, key=stage):
                captured[key] = output.detach().clone()
            handles.append(module.register_forward_hook(hook))
        with np.load(ROOT / entry['run_directory'] / 'test_predictions.npz') as saved:
            stored = {int(i): float(p) for i, p in zip(saved['indices'], saved['prediction'].reshape(-1))}
            targets = {int(i): float(y) for i, y in zip(saved['indices'], saved['target'].reshape(-1))}
        for n, (row, bgr, ghi) in enumerate(zip(selection, pixels, ghis), 1):
            index = row['h5_index']
            stem = f'{index:05d}'
            x = torch.from_numpy(np.ascontiguousarray(bgr[::-1].transpose(0, 3, 1, 2))).unsqueeze(0).cuda().float().mul(1 / 255)
            z = torch.from_numpy(np.ascontiguousarray(ghi[::-1])).unsqueeze(0).cuda()
            reference = stored[index]
            if args.input_order == 'rgb':
                with torch.inference_mode():
                    baseline, _ = model(x, z)
                reference = float(baseline[0, 0])
                assert np.isclose(reference, stored[index], rtol=1e-3, atol=.1), 'BGR baseline must reproduce the original predictions'
                original_bgr = x
                x = x[:, :, [2, 1, 0], :, :].contiguous()
                assert torch.equal(x[:, :, 0], original_bgr[:, :, 2])
                assert torch.equal(x[:, :, 1], original_bgr[:, :, 1])
                assert torch.equal(x[:, :, 2], original_bgr[:, :, 0])
                del original_bgr
            with torch.inference_mode():
                prediction, _ = model(x, z)
            prediction = float(prediction[0, 0])
            if args.input_order == 'bgr':
                assert np.isclose(prediction, stored[index], rtol=1e-3, atol=.1)
            else:
                expected = x.reshape(4, 3, 256, 256)
                if teacher:
                    expected = torch.nn.functional.interpolate(expected, size=(model.vision_input_size, model.vision_input_size), mode='bicubic', align_corners=False, antialias=True)
                if model.imagenet_normalize:
                    expected = (expected - model._image_mean) / model._image_std
                torch.testing.assert_close(input_capture['normalized'], expected, rtol=1e-6, atol=1e-6)
                input_capture.clear()
                del expected
            raw, layers_audit = {}, {}
            rgb = bgr[0, ..., ::-1].copy()
            for stage in STAGES:
                tensor = captured[stage]
                if teacher:
                    assert tuple(tensor.shape) == (4, 257, 384)
                    current = tensor[-1, 1:].transpose(0, 1).reshape(384, 16, 16)
                else:
                    assert tensor.ndim == 4 and tensor.shape[0] == 4
                    current = tensor[-1]
                a = current.float().cpu().numpy()
                assert np.isfinite(a).all()
                rms = np.sqrt(np.mean(np.square(a), axis=0))
                heat = normalize(upsample(rms))
                assert np.isfinite(heat).all() and np.ptp(heat) > 0
                color = colorize(heat)
                mixed = np.round(.6 * rgb + .4 * color).clip(0, 255).astype(np.uint8)
                for kind, image in (('overlays', mixed), ('heatmaps', color)):
                    folder = HERE / kind / role / stage
                    folder.mkdir(parents=True, exist_ok=True)
                    save_png(Image.fromarray(image), folder / f'{stem}.png')
                raw[stage + '_features_current'] = a
                raw[stage + '_rms_native'] = rms
                raw[stage + '_normalized_256'] = heat
                layers_audit[stage] = dict(layer=layers[stage][0], feature_shape=list(a.shape),
                    rms_min=float(rms.min()), rms_max=float(rms.max()), feature_min=float(a.min()), feature_max=float(a.max()))
                if stage == 'middle':
                    folder = HERE / 'channels' / role
                    folder.mkdir(parents=True, exist_ok=True)
                    layers_audit[stage]['displayed_channels'] = channel_grid(a, folder / f'{stem}_middle_channels.png', f"{LABELS[role]} {args.input_order.upper()} | ID {index} | {row['origin_timestamp']}")
            folder = HERE / 'raw_features' / role
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f'{stem}.npz', **raw)
            records.append(dict(model=role, h5_index=index, origin_timestamp=row['origin_timestamp'], prediction_Wm2=prediction,
                input_color_order=args.input_order.upper(), target_Wm2=targets[index], bgr_reference_prediction_Wm2=reference,
                stored_prediction_Wm2=stored[index], prediction_difference_Wm2=abs(prediction - stored[index]),
                bgr_reference_difference_Wm2=abs(reference - stored[index]), layers=layers_audit))
            captured.clear()
            del x, z
            if n % 20 == 0:
                print(f'ACTIVATIONS {role}: {n}/100', flush=True)
        for handle in handles:
            handle.remove()
        assert sha(path) == entry['best_sha256']
        del model
        torch.cuda.empty_cache()
    save_json(HERE / 'feature_audit.json', records)
    if args.input_order == 'rgb':
        rows = [{key: r[key] for key in ('model', 'h5_index', 'origin_timestamp', 'target_Wm2', 'prediction_Wm2', 'bgr_reference_prediction_Wm2', 'stored_prediction_Wm2', 'prediction_difference_Wm2', 'bgr_reference_difference_Wm2')} for r in records]
        with (HERE / 'rgb_prediction_comparison.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    render(selection, entries, args.input_order)
    audit = dict(passed=True, started=started, finished=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        samples=100, dates=len({r['origin_timestamp'][:10] for r in selection}), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        method='Forward-only channel RMS: sqrt(mean_c(A_c**2)); upsample native RMS, then per-map minmax.',
        middle_channel_grid='Top 16 channels by spatial variance; signed activation with symmetric per-channel limits.',
        inference_mode=True, gradient_computed=False, checkpoint_hashes_unchanged=True,
        input_color_order=args.input_order.upper(), stored_color_order='BGR',
        input_conversion='BGR to RGB via channel permutation [2,1,0] on all four history frames before model resize/ImageNet normalization' if args.input_order == 'rgb' else 'Original BGR protocol retained',
        normalized_encoder_input_verified=args.input_order == 'rgb',
        weight_training_input_order='BGR', retrained=False,
        max_bgr_reference_difference_Wm2=max(r['bgr_reference_difference_Wm2'] for r in records),
        sample_selection_sha256=sha(HERE / 'selection.json'), source_selection_sha256=sha(SOURCE / 'selection.json'),
        max_prediction_difference_Wm2=max(r['prediction_difference_Wm2'] for r in records),
        models={e['role']: {'checkpoint': e['best_checkpoint'], 'sha256': e['best_sha256']} for e in entries},
        counts={kind: len(list((HERE / kind).rglob('*.png'))) for kind in ('originals', 'overlays', 'heatmaps', 'comparisons', 'channels')})
    assert audit['counts'] == dict(originals=100, overlays=900, heatmaps=900, comparisons=100, channels=300)
    save_json(HERE / 'audit.json', audit)
    print('COMPLETE ' + json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
