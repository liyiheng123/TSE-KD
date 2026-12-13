#!/usr/bin/env python3
"""Compare H60 models with standard Grad-CAM and historical visualization modes."""

import argparse
import csv
from datetime import datetime
import html
import importlib.util
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.dont_write_bytecode = True

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDENT_RUN = ROOT / "paper_experiments/reverse_spatial_head_kd_h60"
sys.path.insert(0, str(ROOT / "src"))
from solar_kd.paths import normalize_config_paths, resolve_project_path
from solar_kd.single_horizon_transfer import build_model

# Reuse the original mathematics rather than silently changing CAM variants.
spec = importlib.util.spec_from_file_location(
    "historical_cam", ROOT / "paper_experiments/sky_heatmaps_h120/generate.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
STAGES = previous.STAGES
KINDS = {"gradcam": "Grad-CAM (native ReLU, then resize)",
         "cam_magnitude": "Regression |Grad-CAM|",
         "cam_positive": "Positive CAM (resize then ReLU)",
         "activation_rms": "Forward feature RMS"}
LABELS = {"teacher": "Teacher", "supervised_student_shuffle": "Supervised student",
          "full_kd_student_shuffle": "Previous KD student", "new_kd_student": "New KD student (epoch 9)"}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_png(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = array if isinstance(array, Image.Image) else Image.fromarray(array)
    image.save(path, compress_level=1)


def standard_gradcam(signed_native):
    """Apply Grad-CAM's ReLU at native resolution, before interpolation."""
    positive = np.maximum(np.asarray(signed_native, dtype=np.float32), 0)
    up = F.interpolate(torch.from_numpy(positive)[None, None], size=(256, 256),
                       mode="bilinear", align_corners=False)[0, 0].numpy()
    return positive, previous.normalized_map(up)


class DeterministicGridAverage(torch.nn.Module):
    """Nonoverlapping block means equal adaptive averages on divisible grids."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, frames):
        batch, channels, height, width = frames.shape
        if height % self.size or width % self.size:
            raise ValueError("deterministic grid pooling requires divisible spatial dimensions")
        return frames.reshape(batch, channels, self.size, height // self.size,
                              self.size, width // self.size).mean(dim=(3, 5))


def entries_for_comparison(reference_run=None):
    entries = [e for e in json.loads((ROOT / "retained_models.json").read_text())
               if e["horizon_min"] == 60]
    if reference_run is not None:
        reference_run = resolve_project_path(reference_run)
        reference_metrics = json.loads((reference_run / "test_metrics.json").read_text())
        reference_folder = str(reference_run.relative_to(ROOT))
        entries[-1] = dict(role="full_kd_student_shuffle", horizon_min=60,
                          run_directory=reference_folder, best_checkpoint=reference_folder + "/best.pt",
                          best_sha256=reference_metrics["checkpoint_sha256"])
        LABELS["full_kd_student_shuffle"] = f"Previous KD (epoch {reference_metrics['selected_epoch']})"
    folder = str(STUDENT_RUN.relative_to(ROOT))
    metrics = json.loads((ROOT / folder / "test_metrics.json").read_text())
    LABELS["new_kd_student"] = f"Latest KD student (epoch {metrics['selected_epoch']})"
    if "prediction" in STAGES:
        LABELS["new_kd_student"] = f"FPN KD (epoch {metrics['selected_epoch']})"
    entries.append(dict(role="new_kd_student", horizon_min=60, run_directory=folder,
                        best_checkpoint=folder + "/best.pt", best_sha256=metrics["checkpoint_sha256"]))
    assert [e["role"] for e in entries] == list(LABELS)
    for entry in entries:
        entry["label"] = LABELS[entry["role"]]
    return entries


def panel_suffix():
    return "four_stages" if "prediction" in STAGES else "three_stages"


def render(selection, entries, records, kind):
    lookup = {(r["model"], r["h5_index"]): r for r in records}
    width, height = 5 * 256 + 6 * 14, 106 + len(STAGES) * 302 + 58
    small, regular = previous.font(12), previous.font(15)
    for row in selection:
        index = row["h5_index"]
        stem = f"{index:05d}"
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        first = lookup[(entries[0]["role"], index)]
        draw.text((14, 9), f"H60 | ID {index} | {row['origin_timestamp']} | {KINDS[kind]}", fill="#162538", font=regular)
        draw.text((14, 34), f"Target +60min: {first['target_timestamp']} | True GHI: {first['true_Wm2']:.2f} W/m2", fill="#334155", font=regular)
        for col, label in enumerate(["Original current image"] + [LABELS[e["role"]] for e in entries]):
            draw.text((14 + col * 270, 62), label, fill="#162538", font=regular)
            if col:
                rec = lookup[(entries[col - 1]["role"], index)]
                draw.text((14 + col * 270, 83), f"Prediction {rec['prediction_Wm2']:.2f} | Error {rec['prediction_Wm2'] - rec['true_Wm2']:+.2f}", fill="#526173", font=small)
        with Image.open(HERE / "originals" / f"{stem}.png") as original:
            for pos, stage in enumerate(STAGES):
                y = 108 + pos * 302
                canvas.paste(original, (14, y))
                row_label = "Prediction input map" if stage == "prediction" else stage.capitalize() + " visual stage"
                draw.text((14, y + 261), row_label, fill="#162538", font=regular)
                for col, entry in enumerate(entries, 1):
                    role = entry["role"]
                    with Image.open(HERE / kind / "overlays" / role / stage / f"{stem}.png") as overlay:
                        canvas.paste(overlay, (14 + col * 270, y))
                    field = "feature_layer" if kind == "activation_rms" else "cam_layer"
                    desc = lookup[(role, index)]["layers"][stage][field].replace("image_encoder.", "")
                    draw.text((14 + col * 270, y + 261), desc, fill="#334155", font=small)
        bar = np.linspace(0, 1, 256, dtype=np.float32)[None].repeat(13, axis=0)
        color = cv2.applyColorMap((bar * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
        canvas.paste(Image.fromarray(color), (14, height - 43))
        draw.text((285, height - 44), "Low to high; each map normalized independently. A flat zero map is explicitly recorded in the audit.", fill="#334155", font=small)
        draw.text((14, height - 22), "All models predict +60min with the same four input frames/GHI. Display: newest frame. Input: training BGR; display: RGB.", fill="#526173", font=small)
        save_png(canvas, HERE / kind / "comparisons" / f"{stem}_{panel_suffix()}.png")
    # Keep the same six positions as the previous gallery; never select by gain.
    for stage in (("middle", "late", "prediction") if "prediction" in STAGES else ("middle", "late")):
        canvas = Image.new("RGB", (5 * 256, 6 * 288 + 62), "white")
        draw = ImageDraw.Draw(canvas)
        for col, label in enumerate(["Original"] + [LABELS[e["role"]] for e in entries]):
            draw.text((col * 256 + 5, 7), label, fill="#162538", font=regular)
        draw.text((5, 31), f"H60 | {KINDS[kind]} | {stage} layer | individually normalized", fill="#334155", font=regular)
        for n, position in enumerate(np.linspace(0, len(selection) - 1, 6, dtype=int)):
            row = selection[position]
            stem = f"{row['h5_index']:05d}"
            paths = [HERE / "originals" / f"{stem}.png"] + [
                HERE / kind / "overlays" / e["role"] / stage / f"{stem}.png" for e in entries]
            y = 62 + n * 288
            for col, path in enumerate(paths):
                with Image.open(path) as im:
                    canvas.paste(im, (col * 256, y))
            draw.text((5, y + 260), f"ID {row['h5_index']} | {row['origin_timestamp']} | True {lookup[('teacher', row['h5_index'])]['true_Wm2']:.2f} W/m2", fill="#334155", font=small)
        save_png(canvas, HERE / f"preview_{kind}_{stage}_6_samples.png")


def write_gallery(selection):
    cards = []
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        path = f"gradcam/comparisons/{stem}_three_stages.png"
        cards.append(f'<article data-search="{row["h5_index"]} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · ID {row["h5_index"]} · {row["origin_timestamp"]}</h2><a class="panel-link" href="{path}"><img class="panel" loading="lazy" src="{path}" data-stem="{stem}" alt="Four H60 models, three visual stages"></a></article>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>60min 新旧蒸馏CAM对比</title><style>body{font:16px system-ui;max-width:1440px;margin:auto;padding:24px;background:#edf2f7;color:#162538}header,article{background:white;padding:20px;border-radius:10px;margin-bottom:20px}p{line-height:1.7}h1{font-size:26px}h2{font-size:17px}img{width:100%;height:auto}input,select{font:inherit;padding:10px;margin:6px}a{color:#175cb7}</style><header><h1>60min：新蒸馏学生与教师、监督学生、旧蒸馏学生对比</h1><p>固定沿用之前100个样本，覆盖71个日期。全部模型使用各自60min验证最佳权重；新学生为第9轮。列顺序：原图、教师、监督学生、旧蒸馏学生、新蒸馏学生；行为浅、中、深三层。</p><p>默认是之前的回归Grad-CAM幅值：对GHI(t+60)求梯度，对有符号CAM先插值再取绝对值。可切换正贡献CAM（先插值再ReLU）或前向RMS激活。教师CAM取norm1，RMS取整个block输出；两者含义不同。所有图独立归一化，颜色仅表示图内相对强弱。热图不是云分割或因果证据。</p><p>四帧输入保留训练BGR顺序，仅显示原图时转RGB；展示最新历史帧。未按预测改善或CAM效果筛样本。</p><p><a href="README.md">原理与复现</a> · <a href="selection.csv">固定样本</a> · <a href="predictions_and_cam_audit.csv">预测核验</a> · <a href="audit.json">生成核验</a> · <a href="preview_cam_magnitude_middle_6_samples.png">中层预览</a> · <a href="preview_cam_magnitude_late_6_samples.png">深层预览</a></p><label>显示方式<select id="kind"><option value="cam_magnitude">回归 |Grad-CAM|（沿用之前定义）</option><option value="cam_positive">正贡献Grad-CAM（先插值，再ReLU）</option><option value="activation_rms">前向通道 RMS 激活</option></select></label><input id="q" placeholder="按ID或日期搜索"><p id="count">100 / 100</p></header>''' + "".join(cards) + '''<script>const q=document.getElementById('q');q.addEventListener('input',()=>{let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!a.dataset.search.includes(q.value.trim());if(!a.hidden)n++});document.getElementById('count').textContent=`${n} / 100`});document.getElementById('kind').addEventListener('change',e=>document.querySelectorAll('.panel').forEach(img=>{const p=`${e.target.value}/comparisons/${img.dataset.stem}_three_stages.png`;img.src=p;img.parentElement.href=p}));</script></html>'''
    page = page.replace(
        "默认是之前的回归Grad-CAM幅值：对GHI(t+60)求梯度，对有符号CAM先插值再取绝对值。可切换正贡献CAM（先插值再ReLU）或前向RMS激活。",
        "默认是标准Grad-CAM：对GHI(t+60)求梯度，通道梯度空间平均后加权求和，在原生网格先取ReLU，再双线性放大及归一化，只显示正向支持预测的区域。可切换之前的幅值CAM、插值后ReLU或前向RMS激活。")
    page = page.replace('<option value="cam_magnitude">',
                        '<option value="gradcam">标准 Grad-CAM（原生ReLU，再放大）</option><option value="cam_magnitude">')
    page = page.replace('href="audit.json"', 'href="gradcam/audit.json"')
    page = page.replace('href="preview_cam_magnitude_', 'href="preview_gradcam_')
    page = page.replace("60min 新旧蒸馏CAM对比", "60min 标准Grad-CAM对比")
    entry = next(e for e in json.loads((HERE / "models.json").read_text()) if e["role"] == "new_kd_student")
    metrics = json.loads((ROOT / entry["run_directory"] / "test_metrics.json").read_text())
    description = "去RAAD、四项蒸馏权重×10" if "no_raad_x10" in entry["run_directory"] else "空间/Head OT/MMD蒸馏"
    if metrics.get("method") == "fpn_frozen_teacher_decoder_h60":
        description = "FPN与4×4区域池化、冻结教师decoder、融合特征及预测MSE对齐"
    page = page.replace("新学生为第9轮。", f"最新蒸馏学生：{description}，第{metrics['selected_epoch']}轮，完整测试集nRMSE={metrics['nRMSE_percent']:.4f}%。")
    if "prediction" in STAGES:
        page = page.replace("_three_stages.png", "_four_stages.png")
        page = page.replace("行为浅、中、深三层。", "前3行是骨干浅、中、深层，第4行是进入预测分支的空间图。FPN学生第4行取image_fpn输出，其他模型沿用深层。")
        page = page.replace("去RAAD、四项蒸馏权重×10", "FPN融合、去RAAD、四项蒸馏权重×10")
        page = page.replace("旧蒸馏学生", "上一版逐层蒸馏学生")
        page = page.replace('href="README.md"', 'href="audit.json"').replace("原理与复现", "生成记录")
        page = page.replace('<a href="preview_gradcam_middle_6_samples.png">中层预览</a>',
                            '<a href="preview_gradcam_prediction_6_samples.png">FPN融合层预览</a> · <a href="preview_activation_rms_prediction_6_samples.png">融合层RMS预览</a>')
        page = page.replace("Four H60 models, three visual stages", "Four H60 models, backbone and prediction feature maps")
    (HERE / "index.html").write_text(page)


def regenerate_gradcam():
    """Rebuild standard CAM from audited native weighted sums, without new gradients."""
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    source_audit_path = HERE / "audit.json"
    source_audit = json.loads(source_audit_path.read_text())
    assert source_audit["passed"] and source_audit["horizon_min"] == 60
    selection = json.loads((HERE / "selection.json").read_text())
    entries = json.loads((HERE / "models.json").read_text())
    for entry in entries:
        LABELS[entry["role"]] = entry.get("label", LABELS[entry["role"]])
    latest = next(e for e in entries if e["role"] == "new_kd_student")
    selected = json.loads((ROOT / latest["run_directory"] / "test_metrics.json").read_text())["selected_epoch"]
    LABELS["new_kd_student"] = f"Latest KD student (epoch {selected})"
    records = json.loads((HERE / "layer_audit.json").read_text())
    assert len(selection) == 100 and len(records) == len(selection) * len(entries) == 400
    assert previous.sha(ROOT / "paper_experiments/sky_heatmaps_h120/selection.json") == source_audit["selection_sha256"]
    source_hash = previous.sha(source_audit_path)
    flat_maps = 0
    for entry in entries:
        role = entry["role"]
        assert previous.sha(ROOT / entry["best_checkpoint"]) == entry["best_sha256"]
        for row in selection:
            stem = f"{row['h5_index']:05d}"
            with Image.open(HERE / "originals" / f"{stem}.png") as im:
                rgb = np.asarray(im.convert("RGB"))
            raw = {}
            with np.load(HERE / "raw_maps" / role / f"{stem}.npz") as stored:
                for stage in STAGES:
                    signed = stored[stage + "_signed_all_frames"]
                    assert signed.ndim == 3 and signed.shape[0] == 4 and np.isfinite(signed).all()
                    native, heat = standard_gradcam(signed[-1])
                    assert np.isfinite(heat).all() and heat.min() >= 0 and heat.max() <= 1
                    raw[stage + "_positive_native_current"] = native
                    raw[stage + "_normalized_current"] = heat
                    flat_maps += int(np.ptp(heat) == 0)
                    save_png(previous.overlay(rgb, heat), HERE / "gradcam/overlays" / role / stage / f"{stem}.png")
            dest = HERE / "gradcam/raw_maps" / role
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / f"{stem}.npz", **raw)
        print(f"STANDARD_GRADCAM {role}: {len(selection)}/{len(selection)}", flush=True)
    render(selection, entries, records, "gradcam")
    write_gallery(selection)
    assert len(list((HERE / "gradcam/overlays").glob("*/*/*.png"))) == 100 * len(entries) * len(STAGES)
    assert len(list((HERE / "gradcam/comparisons").glob("*.png"))) == 100
    audit = dict(passed=True, method="standard Grad-CAM: native ReLU before upsampling",
        started=started, finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        horizon_min=60, samples=100, models=4, layers_per_model=len(STAGES),
        overlays_generated=100 * len(entries) * len(STAGES), comparison_panels_generated=100, flat_maps=flat_maps,
        formula="alpha_k=mean_spatial(d yhat_60/d A_k); L_native=ReLU(sum_k(alpha_k*A_k)); display=minmax(bilinear(L_native))",
        gradient_source="Previously audited float32 native signed CAM for all four frames; reused without re-running model forward/backward",
        source_gradient_audit=str(source_audit_path), source_gradient_audit_sha256=source_hash,
        checkpoint_sha256={e["role"]: e["best_sha256"] for e in entries},
        source_prediction_deviations_Wm2=source_audit["max_prediction_deviation_by_model_Wm2"],
        reference="https://arxiv.org/html/1610.02391v4#S3",
        normalization="Per model/layer/sample minmax; colors show relative within-map positive support")
    previous.save_json(HERE / "gradcam/audit.json", audit)
    print("COMPLETE " + json.dumps(audit, ensure_ascii=False), flush=True)


def main():
    global HERE, STUDENT_RUN, STAGES
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--student-run", type=Path, default=STUDENT_RUN,
                        help="H60 distilled student run containing best.pt and test metrics")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--reference-student-run", type=Path,
                        help="replace the older KD comparison column with this H60 student")
    parser.add_argument("--render-gradcam", action="store_true",
                        help="rebuild standard Grad-CAM from the audited native signed CAM; CPU only")
    args = parser.parse_args()
    STUDENT_RUN = resolve_project_path(args.student_run).resolve()
    HERE = resolve_project_path(args.output_dir).resolve()
    if not HERE.is_relative_to(ROOT / "paper_experiments"):
        raise ValueError("visualization output must be inside paper_experiments")
    HERE.mkdir(parents=True, exist_ok=True)
    cfg = normalize_config_paths(json.loads((STUDENT_RUN / "protocol.json").read_text()))
    if cfg["student_model"].get("fpn_channels") is not None:
        STAGES = (*previous.STAGES, "prediction")
    if args.render_gradcam:
        regenerate_gradcam()
        return
    # Share the training runner's idle-GPU check before CUDA initialization.
    runner_spec = importlib.util.spec_from_file_location("pointwise_runner", ROOT / "scripts/train_pointwise_kd.py")
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    gpu = runner.select_idle_gpu(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    torch.manual_seed(20261117)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    selection_path = ROOT / "paper_experiments/sky_heatmaps_h120/selection.json"
    selection = json.loads(selection_path.read_text())
    assert len(selection) == len({r["h5_index"] for r in selection}) == 100
    stamps = dict(zip(cfg["splits"]["test"]["indices"], cfg["splits"]["test"]["timestamps"]))
    for row in selection:
        assert stamps[row["h5_index"]] == row["origin_timestamp"]
    previous.save_json(HERE / "selection.json", selection)
    write_csv(HERE / "selection.csv", [dict(selection_id=r["selection_id"], h5_index=r["h5_index"],
              origin_timestamp=r["origin_timestamp"], horizon_min=60, source="unchanged historical 100-image selection") for r in selection])
    entries = entries_for_comparison(args.reference_student_run)
    previous.save_json(HERE / "models.json", entries)
    pixels, histories, targets = [], [], []
    source = cfg["local_mirror"] if Path(cfg["local_mirror"]).is_file() else cfg["dataset"]
    with h5py.File(source, "r", locking=False) as handle:
        for row in selection:
            i = row["h5_index"]
            pixels.append(handle["test/image_log"][i])
            histories.append(handle["test/irradiance_log"][i].astype(np.float32))
            targets.append(float(handle["test/irradiance_pred"][i, 5]))
            save_png(pixels[-1][0, ..., ::-1].copy(), HERE / "originals" / f"{i:05d}.png")
    records, flat_records = [], []
    for entry in entries:
        role = entry["role"]
        teacher = role == "teacher"
        path = ROOT / entry["best_checkpoint"]
        assert previous.sha(path) == entry["best_sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["horizons_min"] == [60] and saved["target_indices"] == [5]
        model_role = "teacher" if teacher else "student"
        model_cfg = saved.get("config", cfg)
        if "model_config" in saved:
            model_cfg = {**model_cfg, model_role + "_model": saved["model_config"]}
        model = build_model(model_cfg, model_role, pretrained=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        epoch = saved["epoch"] if "epoch" in saved else saved.get("selected_epoch")
        del saved
        model = model.to(device).eval().requires_grad_(False)
        original_pool = None
        grid_pool = None
        grid_size = model_cfg[model_role + "_model"].get("fpn_pool_size", 1)
        if not teacher and grid_size > 1:
            original_pool = model.image_pool[0]
            grid_pool = DeterministicGridAverage(grid_size)
            model.image_pool[0] = grid_pool
        if teacher:
            cam_layers = {s: (f"image_encoder.blocks.{n}.norm1", model.image_encoder.blocks[n].norm1) for s, n in zip(STAGES, (3, 7, 11))}
            feature_layers = {s: (f"image_encoder.blocks.{n}", model.image_encoder.blocks[n]) for s, n in zip(STAGES, (3, 7, 11))}
        else:
            cam_layers = {s: (f"image_encoder.{n}", model.image_encoder[n]) for s, n in zip(STAGES, (3, 8, 12))}
            feature_layers = cam_layers
        if "prediction" in STAGES:
            # The extra row exposes the actual fused map of the FPN student.
            # Reference columns repeat their deepest map, with explicit tap labels.
            cam_layers = dict(cam_layers)
            feature_layers = dict(feature_layers)
            cam_layers["prediction"] = cam_layers["late"]
            feature_layers["prediction"] = feature_layers["late"]
            if getattr(model, "image_fpn", None) is not None:
                cam_layers["prediction"] = ("image_fpn", model.image_fpn)
                feature_layers["prediction"] = cam_layers["prediction"]
        captured, features, handles = {}, {}, []
        for destination, layers in ((captured, cam_layers), (features, feature_layers)):
            for stage, (_, module) in layers.items():
                def hook(module, inputs, output, key=stage, dest=destination):
                    dest[key] = output
                handles.append(module.register_forward_hook(hook))
        with np.load(ROOT / entry["run_directory"] / "test_predictions.npz") as z:
            stored = {int(i): (float(p), float(y)) for i, p, y in zip(z["indices"], z["prediction"].reshape(-1), z["target"].reshape(-1))}
        for pos, (row, bgr, ghi, target) in enumerate(zip(selection, pixels, histories, targets), 1):
            index = row["h5_index"]
            stem = f"{index:05d}"
            rgb = bgr[0, ..., ::-1].copy()
            x = torch.from_numpy(np.ascontiguousarray(bgr[::-1].transpose(0, 3, 1, 2))).unsqueeze(0).to(device).float().mul_(1 / 255)
            z = torch.from_numpy(np.ascontiguousarray(ghi[::-1])).unsqueeze(0).to(device)
            pooling_deviation = 0.
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                if original_pool is not None:
                    model.image_pool[0] = original_pool
                    original_prediction = float(model(x, z)[0][0, 0])
                    model.image_pool[0] = grid_pool
                baseline, _ = model(x, z)
                baseline = float(baseline[0, 0])
                if original_pool is not None:
                    pooling_deviation = abs(baseline - original_prediction)
                    assert pooling_deviation < .01, (index, pooling_deviation)
            captured.clear()
            features.clear()
            if teacher:
                model.freeze_backbone = False
            x = x.detach().requires_grad_(True)
            try:
                with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                    prediction, _ = model(x, z)
                    gradients = torch.autograd.grad(prediction[0, 0], [captured[s] for s in STAGES])
            finally:
                if teacher:
                    model.freeze_backbone = True
            value = float(prediction.detach()[0, 0])
            reference, original_target = stored[index]
            assert target == original_target
            assert abs(value - baseline) < .01
            within_legacy_tolerance = bool(np.isclose(value, reference, rtol=1e-3, atol=.1))
            # Stored batch inference may use cuDNN TF32, unlike this uniform
            # FP32 gradient path. Audit deviations for every checkpoint; the
            # strict consistency check above uses the same current FP32 path.
            raw, layer_records = {}, {}
            for stage, gradient in zip(STAGES, gradients):
                activation = captured[stage]
                assert torch.isfinite(gradient).all() and torch.isfinite(activation).all()
                current_gradient = float(gradient[-1].abs().sum())
                assert current_gradient > 0, (role, index, stage)
                signed = previous.native_gradcam(activation.detach(), gradient.detach(), teacher).float().cpu().numpy()
                up = F.interpolate(torch.from_numpy(signed[-1])[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
                feature = features[stage].detach()[-1]
                if teacher:
                    feature = feature[1:].transpose(0, 1).reshape(384, 16, 16)
                rms = feature.float().square().mean(dim=0).sqrt().cpu().numpy()
                _, gradcam = standard_gradcam(signed[-1])
                maps = {"gradcam": gradcam,
                        "cam_magnitude": previous.normalized_map(np.abs(up)),
                        "cam_positive": previous.normalized_map(np.maximum(up, 0)),
                        "activation_rms": previous.normalized_map(cv2.resize(rms, (256, 256), interpolation=cv2.INTER_LINEAR))}
                raw[stage + "_signed_all_frames"] = signed
                raw[stage + "_rms_native"] = rms
                for kind, heat in maps.items():
                    assert np.isfinite(heat).all()
                    raw[stage + "_" + kind + "_current"] = heat
                    save_png(previous.overlay(rgb, heat), HERE / kind / "overlays" / role / stage / f"{stem}.png")
                layer_records[stage] = dict(cam_layer=cam_layers[stage][0], feature_layer=feature_layers[stage][0],
                    cam_activation_shape=list(activation.shape), feature_shape=list(feature.shape),
                    current_frame_gradient_abs_sum=current_gradient, signed_min=float(signed[-1].min()), signed_max=float(signed[-1].max()),
                    flat_magnitude=bool(np.ptp(maps["cam_magnitude"]) == 0), flat_positive=bool(np.ptp(maps["cam_positive"]) == 0),
                    flat_gradcam=bool(np.ptp(maps["gradcam"]) == 0),
                    flat_rms=bool(np.ptp(maps["activation_rms"]) == 0))
            raw_dir = HERE / "raw_maps" / role
            raw_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw_dir / f"{stem}.npz", **raw)
            flat = dict(model=role, h5_index=index, origin_timestamp=row["origin_timestamp"],
                target_timestamp=str(np.datetime64(row["origin_timestamp"]) + np.timedelta64(60, "m")),
                selected_epoch=epoch, true_Wm2=target, prediction_Wm2=value, stored_prediction_Wm2=reference,
                prediction_deviation_Wm2=abs(value - reference), gradient_forward_deviation_Wm2=abs(value - baseline),
                pooling_forward_deviation_Wm2=pooling_deviation,
                within_historical_prediction_tolerance=within_legacy_tolerance)
            flat_records.append(flat)
            records.append(dict(**flat, layers=layer_records))
            captured.clear()
            features.clear()
            del x, z, prediction, gradients, activation, gradient, feature
            if pos % 20 == 0:
                print(f"CAM+RMS {role}: {pos}/{len(selection)}", flush=True)
        for handle in handles:
            handle.remove()
        assert previous.sha(path) == entry["best_sha256"]
        del model
        torch.cuda.empty_cache()
    write_csv(HERE / "predictions_and_cam_audit.csv", flat_records)
    previous.save_json(HERE / "layer_audit.json", records)
    finish_gallery(selection, entries, records, flat_records, gpu, started, selection_path)


def finish_gallery(selection, entries, records, flat_records, gpu, started, selection_path):
    for entry in entries:
        assert previous.sha(ROOT / entry["best_checkpoint"]) == entry["best_sha256"]
    for kind in KINDS:
        render(selection, entries, records, kind)
        print(f"RENDERED {kind}", flush=True)
    write_gallery(selection)
    for kind in KINDS:
        assert len(list((HERE / kind / "overlays").glob("*/*/*.png"))) == len(selection) * len(entries) * len(STAGES)
        assert len(list((HERE / kind / "comparisons").glob("*.png"))) == 100
    audit = dict(passed=True, started=started, finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        physical_gpu=gpu, horizon_min=60, samples=len(selection), dates=len({r["origin_timestamp"][:10] for r in selection}),
        models=4, layers_per_model=len(STAGES), maps_per_kind=len(selection) * len(entries) * len(STAGES), comparison_panels_per_kind=100,
        stages=list(STAGES),
        prediction_map="FPN student: image_fpn output; reference models: repeat their deepest tap",
        selection_source=str(selection_path), selection_sha256=previous.sha(selection_path),
        formula="alpha_k=mean_spatial(d yhat_60/d A_k); L_native=ReLU(sum_k(alpha_k*A_k)); display=minmax(bilinear(L_native))",
        magnitude_cam="minmax(abs(bilinear(signed_CAM_current))); historical magnitude variant",
        positive_cam="minmax(ReLU(bilinear(signed_CAM_current))); all-zero maps retained and counted",
        rms="minmax(bilinear(sqrt(mean_c(A_c^2)))); teacher whole-block output, CNN feature output",
        input_order="training BGR; four frames oldest to newest; display RGB newest frame only",
        normalization="Each model/layer/sample independently minmax normalized; colors cannot compare absolute importance",
        teacher_cam_layers="blocks[3,7,11].norm1 (before attention); NOT the block outputs used by spatial distillation",
        teacher_rms_layers="blocks[3,7,11] outputs",
        gradient_target="final scalar predicted GHI(t+60), without using labels as backward targets",
        max_prediction_deviation_Wm2=max(r["prediction_deviation_Wm2"] for r in flat_records),
        max_gradient_forward_deviation_Wm2=max(r["gradient_forward_deviation_Wm2"] for r in flat_records),
        max_pooling_forward_deviation_Wm2=max(r.get("pooling_forward_deviation_Wm2", 0.) for r in flat_records),
        grid_pooling="For divisible grids, reshape and block mean replace adaptive average pooling during CAM gradients. Original-pooling forward predictions are checked per sample within 0.01 W/m2.",
        historical_prediction_mismatches={role: sum(not r["within_historical_prediction_tolerance"] for r in flat_records if r["model"] == role) for role in LABELS},
        max_prediction_deviation_by_model_Wm2={role: max(r["prediction_deviation_Wm2"] for r in flat_records if r["model"] == role) for role in LABELS},
        numerical_note="Stored batch prediction deviations are reported, not silently treated as agreement. Every displayed prediction is a fresh FP32 forward from the hashed checkpoint, verified against the same gradient path within 0.01 W/m2. Stored batch inference may use different cuDNN TF32 or attention paths. No original full-test prediction or metric file is changed.",
        student_run=str(STUDENT_RUN),
        checkpoint_sha256={e["role"]: e["best_sha256"] for e in entries},
        selected_epochs={e["role"]: next(r["selected_epoch"] for r in records if r["model"] == e["role"]) for e in entries},
        flat_magnitude_maps=sum(v["flat_magnitude"] for r in records for v in r["layers"].values()),
        flat_gradcam_maps=sum(v["flat_gradcam"] for r in records for v in r["layers"].values()),
        flat_positive_maps=sum(v["flat_positive"] for r in records for v in r["layers"].values()),
        flat_rms_maps=sum(v["flat_rms"] for r in records for v in r["layers"].values()),
        current_frame_gradients_nonzero=True, stored_targets_match_hdf5=True, checkpoint_hashes_unchanged=True)
    previous.save_json(HERE / "audit.json", audit)
    previous.save_json(HERE / "gradcam/audit.json", dict(audit, method="standard Grad-CAM: native ReLU before upsampling"))
    print("COMPLETE " + json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
