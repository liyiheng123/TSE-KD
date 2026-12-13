#!/usr/bin/env python3
"""Add Eigen-CAM and regression Score-CAM to the H30 comparison gallery."""

import argparse
import csv
from datetime import datetime
import html
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.dont_write_bytecode = True

import h5py
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import generate_latest_gradcam as base
from solar_kd.paths import normalize_config_paths
from solar_kd.single_horizon_transfer import build_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_experiments/sky_cam_latest_h30"
STAGES = base.STAGES
TOP_CHANNELS = 32
MASK_BATCH = 8


def spatial_activation(value, is_teacher):
    if is_teacher:
        assert value.shape[0] == 4 and value.shape[1] == 257
        return value[-1, 1:].transpose(0, 1).reshape(-1, 16, 16).float()
    assert value.shape[0] == 4 and value.ndim == 4
    return value[-1].float()


def eigen_cam(feature):
    """First singular component; deterministic sign so its strongest pixel is positive."""
    channels, height, width = feature.shape
    matrix = feature.reshape(channels, -1).T
    u, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
    projection = u[:, 0] * singular[0]
    pivot = torch.argmax(projection.abs())
    if projection[pivot] < 0:
        projection = -projection
    return F.relu(projection.reshape(height, width)), float(singular[0])


def score_cam(model, x, z, feature):
    """Top-32 regression Score-CAM with scaled softmax of masked GHI scores."""
    channels, height, width = feature.shape
    variance = feature.flatten(1).var(dim=1, unbiased=False)
    chosen = torch.topk(variance, min(TOP_CHANNELS, channels)).indices
    selected = feature[chosen]
    masks = F.interpolate(selected[:, None], size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
    low = masks.amin(dim=(-2, -1), keepdim=True)
    high = masks.amax(dim=(-2, -1), keepdim=True)
    valid = (high - low).flatten() > 1e-8
    masks = (masks[valid] - low[valid]) / (high[valid] - low[valid])
    chosen = chosen[valid]
    if len(chosen) == 0:
        empty = torch.empty(0, device=x.device)
        return torch.zeros((height, width), device=x.device), chosen, empty, empty, 0.0, 1.0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        black = x.clone()
        black[:, -1] = 0
        baseline = float(model(black, z)[0][0, 0])
        scores = []
        for start in range(0, len(chosen), MASK_BATCH):
            batch_masks = masks[start:start + MASK_BATCH]
            n = len(batch_masks)
            masked = x.expand(n, -1, -1, -1, -1).clone()
            masked[:, -1] *= batch_masks[:, None]
            predicted = model(masked, z.expand(n, -1))[0][:, 0]
            scores.append(predicted)
        lift = torch.cat(scores) - baseline
        temperature = max(float(lift.std(unbiased=False)), 1.0)
        weights = torch.softmax(lift / temperature, dim=0)
        native = F.relu((weights[:, None, None] * selected[valid]).sum(dim=0))
    return native, chosen, lift, weights, baseline, temperature


def overlay_and_store(kind, role, stage, stem, rgb, native):
    native = native.detach().float().cpu()
    up = F.interpolate(native[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = base.cam_math.normalized_map(up)
    path = OUT / kind / "overlays" / role / stage / f"{stem}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base.cam_math.overlay(rgb, heat)).save(path, compress_level=1)
    return native.numpy(), bool(float(np.ptp(heat)) == 0)


def write_gallery(selection, entries, audit):
    cards = []
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        cards.append(f'<article data-search="{row["h5_index"]} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · ID {row["h5_index"]} · {row["origin_timestamp"]}</h2><a class="panel-link" href="../gradcam/comparisons/{stem}_four_stages.png"><img class="panel" loading="lazy" src="../gradcam/comparisons/{stem}_four_stages.png" data-stem="{stem}" alt="CAM comparison"></a></article>')
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>30min CAM 方法对比</title><style>body{{font:16px system-ui;max-width:1440px;margin:auto;padding:24px;background:#edf2f7;color:#162538}}header,article{{background:white;padding:20px;border-radius:10px;margin-bottom:20px}}p{{line-height:1.7}}h1{{font-size:26px}}h2{{font-size:17px}}img{{width:100%;height:auto}}input,select{{font:inherit;padding:10px;margin:6px}}a{{color:#175cb7}}</style><header><h1>30分钟：Grad-CAM、Eigen-CAM、Score-CAM</h1><p>与<a href="../index.html">原 30 分钟图库</a>使用相同的100个样本、4个模型和4个阶段。选择方法后，下方全部对比图同步切换。</p><p><b>Grad-CAM：</b>对预测 GHI 求梯度，显示正向响应。<b>Eigen-CAM：</b>取特征图的第一主方向，不使用预测目标或梯度，因此显示主导特征结构，不能解释预测值的正负贡献。<b>Regression Score-CAM (top 32)：</b>按空间方差选最多32个特征通道，把各通道特征放大为遮罩，只遮住最新图像帧；与最新帧全黑、其他帧和 GHI 历史不变的预测相比，将 GHI 变化按样本内标准差缩放后 softmax 赋权。这里展示相对得分，不保证每个通道都提高预测值。这是计算受限的回归适配版，不是原论文的完整分类 Score-CAM。</p><p>所有热图分别归一化，颜色仅表示单图内部相对强弱。预测分支：FPN学生显示 image_fpn，其他模型重复深层特征。<a href="audit.json">方法和核验记录</a> · <a href="../selection.csv">样本列表</a> · <a href="../models.json">模型权重</a> · <a href="../preview_eigencam_prediction_6_samples.png">Eigen-CAM 六样本预览</a> · <a href="../preview_scorecam_prediction_6_samples.png">Score-CAM 六样本预览</a></p><label>方法 <select id="kind"><option value="gradcam">标准 Grad-CAM</option><option value="eigencam">Eigen-CAM</option><option value="scorecam">Regression Score-CAM (top 32)</option></select></label><input id="q" placeholder="按ID或日期搜索"><p id="count">{len(selection)} / {len(selection)}</p></header>{''.join(cards)}<script>const q=document.getElementById('q');q.addEventListener('input',()=>{{let n=0;document.querySelectorAll('article').forEach(a=>{{a.hidden=!a.dataset.search.includes(q.value.trim());if(!a.hidden)n++}});document.getElementById('count').textContent=`${{n}} / {len(selection)}`}});document.getElementById('kind').addEventListener('change',e=>document.querySelectorAll('.panel').forEach(img=>{{const p=`../${{e.target.value}}/comparisons/${{img.dataset.stem}}_four_stages.png`;img.src=p;img.parentElement.href=p}}));</script></html>'''
    page = page.replace("所有热图分别归一化", f"审计显示 {audit['score_no_positive_channel_maps']} / {len(selection) * len(entries) * len(STAGES)} 幅 Score-CAM 的候选遮罩均未提高 GHI；这些图仍只表示通道间相对得分。所有热图分别归一化", 1)
    gallery = OUT / "methods"
    gallery.mkdir(exist_ok=True)
    (gallery / "index.html").write_text(page)
    base.write_json(gallery / "audit.json", audit)
    original = (OUT / "index.html").read_text()
    link = '<a href="methods/index.html">Eigen-CAM / Score-CAM 对比图库</a> · '
    if link not in original:
        original = original.replace('<a href="selection.csv">', link + '<a href="selection.csv">', 1)
        (OUT / "index.html").write_text(original)


def main(limit=None, gpu=4):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    entries = json.loads((OUT / "models.json").read_text())
    selection = json.loads((OUT / "selection.json").read_text())
    if limit:
        selection = selection[:limit]
    full_records = json.loads((OUT / "layer_audit.json").read_text())
    lookup = {(r["role"], r["h5_index"]): r for r in full_records}
    cfg = normalize_config_paths(json.loads((ROOT / entries[-1]["run_directory"] / "protocol.json").read_text()))
    source = cfg["local_mirror"] if Path(cfg["local_mirror"]).is_file() else cfg["dataset"]
    pixels, histories = [], []
    with h5py.File(source, "r", locking=False) as h:
        for row in selection:
            i = row["h5_index"]
            pixels.append(h["test/image_log"][i])
            histories.append(h["test/irradiance_log"][i].astype(np.float32))
    device = torch.device("cuda:0")
    records = []
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    for entry in entries:
        role = entry["role"]
        teacher = role == "teacher"
        folder = ROOT / entry["run_directory"]
        assert base.digest(folder / "best.pt") == entry["checkpoint_sha256"]
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        model_role = "teacher" if teacher else "student"
        model_cfg = saved.get("config", cfg)
        if "model_config" in saved:
            model_cfg = {**model_cfg, model_role + "_model": saved["model_config"]}
        model = build_model(model_cfg, model_role, pretrained=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        del saved
        model = model.to(device).eval().requires_grad_(False)
        if teacher:
            layers = {s: (f"image_encoder.blocks.{n}.norm1", model.image_encoder.blocks[n].norm1) for s, n in zip(STAGES, (3, 7, 11))}
        else:
            layers = {s: (f"image_encoder.{n}", model.image_encoder[n]) for s, n in zip(STAGES, (3, 8, 12))}
        layers["prediction"] = ("image_fpn", model.image_fpn) if getattr(model, "image_fpn", None) is not None else layers["late"]
        captured, handles = {}, []
        for stage, (_, module) in layers.items():
            def hook(module, inputs, output, key=stage):
                captured[key] = output
            handles.append(module.register_forward_hook(hook))
        for n, (row, bgr, ghi) in enumerate(zip(selection, pixels, histories), 1):
            i, stem = row["h5_index"], f"{row['h5_index']:05d}"
            x = torch.from_numpy(np.ascontiguousarray(bgr[::-1].transpose(0, 3, 1, 2))).unsqueeze(0).to(device).float().mul_(1 / 255)
            z = torch.from_numpy(np.ascontiguousarray(ghi[::-1])).unsqueeze(0).to(device)
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                prediction = float(model(x, z)[0][0, 0])
            original = lookup[(role, i)]
            assert abs(prediction - original["prediction_Wm2"]) < 0.01, (role, i, prediction, original["prediction_Wm2"])
            features = {stage: spatial_activation(captured[stage].detach().clone(), teacher) for stage in STAGES}
            captured.clear()
            rgb = bgr[0, ..., ::-1].copy()
            raw_eigen, raw_score = {}, {}
            late_maps = None
            for stage in STAGES:
                feature = features[stage]
                if stage == "prediction" and layers[stage][1] is layers["late"][1]:
                    eigen, singular, score, chosen, lift, weights, black, temperature = late_maps
                else:
                    eigen, singular = eigen_cam(feature)
                    score, chosen, lift, weights, black, temperature = score_cam(model, x, z, feature)
                    if stage == "late":
                        late_maps = (eigen, singular, score, chosen, lift, weights, black, temperature)
                eigen_np, eigen_flat = overlay_and_store("eigencam", role, stage, stem, rgb, eigen)
                score_np, score_flat = overlay_and_store("scorecam", role, stage, stem, rgb, score)
                raw_eigen[stage + "_native"] = eigen_np
                raw_score[stage + "_native"] = score_np
                raw_score[stage + "_channels"] = chosen.cpu().numpy()
                raw_score[stage + "_GHI_lift_Wm2"] = lift.cpu().numpy()
                raw_score[stage + "_weights"] = weights.cpu().numpy()
                records.append(dict(role=role, h5_index=i, stage=stage, layer=layers[stage][0],
                                    eigen_first_singular_value=singular, eigen_flat=eigen_flat,
                                    score_channels=len(chosen), score_positive_channels=int((lift > 0).sum()),
                                    score_black_frame_prediction_Wm2=black, score_temperature_Wm2=temperature, score_flat=score_flat,
                                    original_prediction_Wm2=prediction))
            for kind, raw in (("eigencam", raw_eigen), ("scorecam", raw_score)):
                raw_dir = OUT / kind / "raw_maps" / role
                raw_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(raw_dir / f"{stem}.npz", **raw)
            if n % 10 == 0 or n == len(selection):
                print(f"H30 {role}: {n}/{len(selection)}", flush=True)
        for handle in handles:
            handle.remove()
        assert base.digest(folder / "best.pt") == entry["checkpoint_sha256"]
        del model
        torch.cuda.empty_cache()
    if limit:
        print("SMOKE_COMPLETE", len(records), flush=True)
        return
    (OUT / "methods").mkdir(exist_ok=True)
    with (OUT / "methods" / "layer_audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    base.render(OUT, 30, entries, selection, full_records, kind="eigencam")
    base.render(OUT, 30, entries, selection, full_records, kind="scorecam")
    expected_overlays = len(selection) * len(entries) * len(STAGES)
    for kind in ("eigencam", "scorecam"):
        assert len(list((OUT / kind / "overlays").glob("*/*/*.png"))) == expected_overlays
        assert len(list((OUT / kind / "comparisons").glob("*.png"))) == len(selection)
    audit = dict(passed=True, started=started, finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                 horizon_min=30, samples=len(selection), models=len(entries), stages=STAGES,
                 methods=["eigencam", "scorecam"], overlays_per_method=expected_overlays,
                 comparison_panels_per_method=len(selection), physical_gpu=gpu,
                 eigen_formula="first singular component of native spatial activation; sign chosen so strongest pixel positive; ReLU then bilinear/minmax",
                 eigen_target_specific=False,
                 score_formula="top 32 channels by spatial variance; minmax upsampled channel mask on newest frame; softmax of (masked GHI - black newest frame GHI)/max(std of channel deltas,1 W/m2), keeping older frames and GHI fixed; ReLU weighted activation then bilinear/minmax",
                 score_is_regression_adaptation=True, score_full_channels=False,
                 score_max_channels=TOP_CHANNELS, score_mask_batch=MASK_BATCH,
                 prediction_consistency_max_Wm2=max(abs(r["original_prediction_Wm2"] - lookup[(r["role"], r["h5_index"])]["prediction_Wm2"]) for r in records),
                 flat_eigen_maps=sum(r["eigen_flat"] for r in records), flat_score_maps=sum(r["score_flat"] for r in records),
                 score_no_positive_channel_maps=sum(r["score_positive_channels"] == 0 for r in records),
                 checkpoint_sha256={e["role"]: e["checkpoint_sha256"] for e in entries},
                 reference_gradcam_audit="../audit.json")
    write_gallery(selection, entries, audit)
    print("COMPLETE " + json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    main(args.limit, args.gpu)
