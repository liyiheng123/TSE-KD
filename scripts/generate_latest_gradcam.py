#!/usr/bin/env python3
"""Generate four-stage standard Grad-CAM galleries for the latest horizon runs."""

import argparse
import csv
import hashlib
import html
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.dont_write_bytecode = True

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from solar_kd.paths import normalize_config_paths
from solar_kd.single_horizon_transfer import build_model
from solar_kd.temporal_replacements import H60TransformerTeacher, H60LMPStudent

spec = importlib.util.spec_from_file_location("sky_cam_math", ROOT / "paper_experiments/sky_heatmaps_h120/generate.py")
cam_math = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cam_math)

RUNS = {
    30: [
        ("teacher", "Teacher", "single_horizon_transfer_h30/teacher_sup/runs/T_TRANSFORMER_H30_seed2026"),
        ("supervised_student", "Supervised student", "single_horizon_transfer_h30/student_sup_shuffle/runs/S_SUP_SHUFFLE_H30_seed2026"),
        ("previous_kd", "Previous KD", "single_horizon_transfer_h30/student_kd_shuffle/runs/S_KD_SHUFFLE_H30_seed2026"),
        ("latest_kd", "FPN KD", "fpn_grid4_frozen_decoder_h30_e20"),
    ],
    120: [
        ("teacher", "Teacher", "continue_h120_best_e20_20261210/teacher_sup"),
        ("supervised_student", "Supervised student", "single_horizon_transfer_h120/student_sup_shuffle/runs/S_SUP_SHUFFLE_H120_seed2026"),
        ("previous_kd", "Previous KD", "single_horizon_transfer_h120/student_kd_shuffle/runs/S_KD_SHUFFLE_H120_seed2026"),
        ("latest_kd", "FPN KD", "fpn_grid4_frozen_decoder_h120_e20"),
    ],
    240: [
        ("teacher", "Teacher", "single_horizon_fpn_h240_e20_20261210/teacher_sup"),
        ("supervised_student", "Supervised student", "single_horizon_fpn_h240_e20_20261210/student_sup"),
        ("latest_kd", "FPN KD", "single_horizon_fpn_h240_e20_20261210/student_kd"),
    ],
}
STAGES = ("early", "middle", "late", "prediction")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def entries_for(horizon):
    entries = []
    for role, label, rel in RUNS[horizon]:
        folder = ROOT / "paper_experiments" / rel
        assert (folder / "best.pt").is_file() and (folder / "test_predictions.npz").is_file(), folder
        metrics = json.loads((folder / "test_metrics.json").read_text())
        ckpt_hash = digest(folder / "best.pt")
        assert ckpt_hash == metrics["checkpoint_sha256"], folder
        entries.append(dict(role=role, label=f"{label} (epoch {metrics['selected_epoch']})",
                            run_directory=str(folder.relative_to(ROOT)), checkpoint_sha256=ckpt_hash,
                            selected_epoch=metrics["selected_epoch"], nRMSE_percent=metrics["nRMSE_percent"]))
    return entries


def make_selection(horizon, entries):
    source = ROOT / "paper_experiments/sky_cam_frozen_decoder_h60/selection.json"
    original = json.loads(source.read_text())
    valid = []
    for entry in entries:
        with np.load(ROOT / entry["run_directory"] / "test_predictions.npz") as z:
            valid.append(set(map(int, z["indices"])))
    selected = [row for row in original if all(row["h5_index"] in ids for ids in valid)]
    assert len(selected) == (57 if horizon == 240 else 100), (horizon, len(selected))
    return selected, source


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def render(out, horizon, entries, selection, records, kind="gradcam"):
    by_key = {(r["role"], r["h5_index"]): r for r in records}
    display_name = {"gradcam": "Grad-CAM", "eigencam": "Eigen-CAM", "scorecam": "Regression Score-CAM"}.get(kind, kind)
    cols = len(entries) + 1
    width, height = 14 + cols * 270, 106 + 4 * 302 + 58
    regular, small = font(15), font(12)
    comparison_dir = out / kind / "comparisons"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    for row in selection:
        index = row["h5_index"]
        stem = f"{index:05d}"
        canvas = Image.new("RGB", (width, height), "white")
        d = ImageDraw.Draw(canvas)
        truth = by_key[(entries[0]["role"], index)]["true_Wm2"]
        d.text((14, 9), f"H{horizon} | ID {index} | {row['origin_timestamp']} | {display_name}", fill="#162538", font=regular)
        d.text((14, 34), f"Target +{horizon}min | True GHI {truth:.2f} W/m2", fill="#334155", font=regular)
        for col, label in enumerate(["Original current image"] + [e["label"] for e in entries]):
            x = 14 + col * 270
            d.text((x, 62), label, fill="#162538", font=regular)
            if col:
                rec = by_key[(entries[col - 1]["role"], index)]
                d.text((x, 83), f"Prediction {rec['prediction_Wm2']:.2f} | Error {rec['prediction_Wm2'] - truth:+.2f}", fill="#526173", font=small)
        with Image.open(out / "originals" / f"{stem}.png") as original:
            for row_no, stage in enumerate(STAGES):
                y = 108 + row_no * 302
                canvas.paste(original, (14, y))
                d.text((14, y + 261), "Prediction input map" if stage == "prediction" else stage.capitalize() + " visual stage", fill="#162538", font=regular)
                for col, entry in enumerate(entries, 1):
                    rec = by_key[(entry["role"], index)]
                    with Image.open(out / kind / "overlays" / entry["role"] / stage / f"{stem}.png") as overlay:
                        canvas.paste(overlay, (14 + col * 270, y))
                    d.text((14 + col * 270, y + 261), rec["layers"][stage].replace("image_encoder.", ""), fill="#334155", font=small)
        bar = np.linspace(0, 1, 256, dtype=np.float32)[None].repeat(13, axis=0)
        canvas.paste(Image.fromarray(cv2.applyColorMap((bar * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]), (14, height - 43))
        d.text((285, height - 44), "Low to high; each map normalized independently", fill="#334155", font=small)
        d.text((14, height - 22), f"All models predict +{horizon}min from the same four frames and GHI history. Display: newest RGB frame; model input: BGR.", fill="#526173", font=small)
        canvas.save(comparison_dir / f"{stem}_four_stages.png", compress_level=1)
    for stage in ("middle", "late", "prediction"):
        preview = Image.new("RGB", (cols * 256, 6 * 288 + 62), "white")
        d = ImageDraw.Draw(preview)
        for col, label in enumerate(["Original"] + [e["label"] for e in entries]):
            d.text((col * 256 + 5, 7), label, fill="#162538", font=regular)
        d.text((5, 31), f"H{horizon} | {display_name} | {stage} | independently normalized", fill="#334155", font=regular)
        for n, pos in enumerate(np.linspace(0, len(selection) - 1, 6, dtype=int)):
            row = selection[pos]
            stem = f"{row['h5_index']:05d}"
            paths = [out / "originals" / f"{stem}.png"] + [out / kind / "overlays" / e["role"] / stage / f"{stem}.png" for e in entries]
            y = 62 + n * 288
            for col, path in enumerate(paths):
                with Image.open(path) as im:
                    preview.paste(im, (col * 256, y))
            d.text((5, y + 260), f"ID {row['h5_index']} | {row['origin_timestamp']}", fill="#334155", font=small)
        preview.save(out / f"preview_{kind}_{stage}_6_samples.png", compress_level=1)


def write_gallery(out, horizon, entries, selection):
    cards = []
    for row in selection:
        stem = f"{row['h5_index']:05d}"
        path = f"gradcam/comparisons/{stem}_four_stages.png"
        cards.append(f'<article data-search="{row["h5_index"]} {html.escape(row["origin_timestamp"])}"><h2>#{row["selection_id"]:03d} · ID {row["h5_index"]} · {row["origin_timestamp"]}</h2><a href="{path}"><img loading="lazy" src="{path}" alt="Four-stage Grad-CAM comparison"></a></article>')
    note = "与60分钟图库共享全部100个样本。" if horizon != 240 else "与60分钟图库共有57个样本具有有效的+240分钟标签，因此这里只展示这57个样本。"
    columns = "、".join(["原图"] + [e["label"] for e in entries])
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{horizon}min Grad-CAM</title><style>body{{font:16px system-ui;max-width:1440px;margin:auto;padding:24px;background:#edf2f7;color:#162538}}header,article{{background:white;padding:20px;border-radius:10px;margin-bottom:20px}}p{{line-height:1.7}}h1{{font-size:26px}}h2{{font-size:17px}}img{{width:100%;height:auto}}input{{font:inherit;padding:10px;margin:6px}}a{{color:#175cb7}}</style><header><h1>{horizon}分钟：最新模型 Grad-CAM 对比</h1><p>{note}列：{columns}。行：浅层、中层、深层、预测分支。FPN学生最后一行是 image_fpn，其他模型最后一行重复深层并标注层名。</p><p>标准 Grad-CAM 对预测 GHI(t+{horizon}) 求梯度，原生特征网格上先取 ReLU，再放大。每幅热图分别归一化；颜色只能比较同一幅图中的相对位置。显示最新历史帧，预测使用4帧图像和GHI历史。</p><p><a href="selection.csv">样本</a> · <a href="models.json">模型权重</a> · <a href="predictions_and_cam_audit.csv">预测核验</a> · <a href="audit.json">生成核验</a> · <a href="preview_gradcam_prediction_6_samples.png">六样本预览</a></p><input id="q" placeholder="按ID或日期搜索"><p id="count">{len(selection)} / {len(selection)}</p></header>{''.join(cards)}<script>const q=document.getElementById('q');q.addEventListener('input',()=>{{let n=0;document.querySelectorAll('article').forEach(a=>{{a.hidden=!a.dataset.search.includes(q.value.trim());if(!a.hidden)n++}});document.getElementById('count').textContent=`${{n}} / {len(selection)}`}})</script></html>'''
    (out / "index.html").write_text(page)


def run(horizon, gpu):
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
    entries = entries_for(horizon)
    selection, selection_source = make_selection(horizon, entries)
    out = ROOT / "paper_experiments" / f"sky_cam_latest_h{horizon}"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "selection.json", selection)
    write_json(out / "models.json", entries)
    with (out / "selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["selection_id", "h5_index", "origin_timestamp", "horizon_min"])
        writer.writeheader()
        writer.writerows({"selection_id": r["selection_id"], "h5_index": r["h5_index"], "origin_timestamp": r["origin_timestamp"], "horizon_min": horizon} for r in selection)
    cfg = normalize_config_paths(json.loads((ROOT / entries[-1]["run_directory"] / "protocol.json").read_text()))
    source = cfg["local_mirror"] if Path(cfg["local_mirror"]).is_file() else cfg["dataset"]
    pixels, histories = [], []
    with h5py.File(source, "r", locking=False) as h:
        for row in selection:
            i = row["h5_index"]
            pixels.append(h["test/image_log"][i])
            histories.append(h["test/irradiance_log"][i].astype(np.float32))
            p = out / "originals" / f"{i:05d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels[-1][0, ..., ::-1].copy()).save(p, compress_level=1)
    records = []
    start = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    for entry in entries:
        role = entry["role"]
        is_teacher = role == "teacher"
        folder = ROOT / entry["run_directory"]
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        assert saved["horizons_min"] == [horizon]
        model_role = "teacher" if is_teacher else "student"
        model_cfg = saved.get("config", cfg)
        if "model_config" in saved:
            model_cfg = {**model_cfg, model_role + "_model": saved["model_config"]}
        if horizon <= 60:
            model = build_model(model_cfg, model_role, pretrained=False)
        else:
            # The shared builder validates only HDF5 label columns through 60 min.
            # H120/H240 use external exact-timestamp labels but the same scalar model.
            settings = dict(model_cfg[model_role + "_model"])
            settings.pop("model_type", None)
            settings["pretrained_backbone"] = False
            model = (H60TransformerTeacher if is_teacher else H60LMPStudent)(**settings)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        assert saved.get("epoch", saved.get("selected_epoch")) == entry["selected_epoch"]
        del saved
        model = model.to(device).eval().requires_grad_(False)
        original_pool = grid_pool = None
        pool_size = model_cfg[model_role + "_model"].get("fpn_pool_size", 1)
        if not is_teacher and pool_size > 1:
            original_pool = model.image_pool[0]
            from importlib.util import spec_from_file_location, module_from_spec
            s = spec_from_file_location("h60_cam", ROOT / "paper_experiments/sky_cam_comparison_h60/generate.py")
            m = module_from_spec(s)
            s.loader.exec_module(m)
            grid_pool = m.DeterministicGridAverage(pool_size)
            model.image_pool[0] = grid_pool
        if is_teacher:
            layers = {stage: (f"image_encoder.blocks.{n}.norm1", model.image_encoder.blocks[n].norm1) for stage, n in zip(STAGES, (3, 7, 11))}
        else:
            layers = {stage: (f"image_encoder.{n}", model.image_encoder[n]) for stage, n in zip(STAGES, (3, 8, 12))}
        layers["prediction"] = ("image_fpn", model.image_fpn) if getattr(model, "image_fpn", None) is not None else layers["late"]
        captured, handles = {}, []
        for stage, (_, layer) in layers.items():
            def hook(module, inputs, output, key=stage):
                captured[key] = output
            handles.append(layer.register_forward_hook(hook))
        with np.load(folder / "test_predictions.npz") as z:
            stored = {int(i): (float(p), float(y)) for i, p, y in zip(z["indices"], z["prediction"].reshape(-1), z["target"].reshape(-1))}
        for n, (row, bgr, ghi) in enumerate(zip(selection, pixels, histories), 1):
            index = row["h5_index"]
            stem = f"{index:05d}"
            rgb = bgr[0, ..., ::-1].copy()
            x = torch.from_numpy(np.ascontiguousarray(bgr[::-1].transpose(0, 3, 1, 2))).unsqueeze(0).to(device).float().mul_(1 / 255)
            z = torch.from_numpy(np.ascontiguousarray(ghi[::-1])).unsqueeze(0).to(device)
            pooling_delta = 0.0
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                if original_pool is not None:
                    model.image_pool[0] = original_pool
                    original = float(model(x, z)[0][0, 0])
                    model.image_pool[0] = grid_pool
                baseline = float(model(x, z)[0][0, 0])
                if original_pool is not None:
                    pooling_delta = abs(original - baseline)
                    assert pooling_delta < 0.01, (role, index, pooling_delta)
            captured.clear()
            if is_teacher:
                model.freeze_backbone = False
            x = x.detach().requires_grad_(True)
            try:
                with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                    prediction, _ = model(x, z)
                    grads = torch.autograd.grad(prediction[0, 0], [captured[stage] for stage in STAGES])
            finally:
                if is_teacher:
                    model.freeze_backbone = True
            value = float(prediction.detach()[0, 0])
            assert abs(value - baseline) < 0.01, (role, index, value, baseline)
            reference, target = stored[index]
            raw, layer_names, zero_maps = {}, {}, 0
            for stage, grad in zip(STAGES, grads):
                activation = captured[stage]
                assert torch.isfinite(activation).all() and torch.isfinite(grad).all() and float(grad[-1].abs().sum()) > 0
                signed = cam_math.native_gradcam(activation.detach(), grad.detach(), is_teacher).float().cpu().numpy()
                native = np.maximum(signed[-1], 0)
                up = F.interpolate(torch.from_numpy(native)[None, None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].numpy()
                heat = cam_math.normalized_map(up)
                zero_maps += int(float(np.ptp(heat)) == 0)
                raw[stage + "_signed_all_frames"] = signed
                layer_names[stage] = layers[stage][0]
                path = out / "gradcam/overlays" / role / stage / f"{stem}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(cam_math.overlay(rgb, heat)).save(path, compress_level=1)
            raw_dir = out / "gradcam/raw_maps" / role
            raw_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(raw_dir / f"{stem}.npz", **raw)
            records.append(dict(role=role, h5_index=index, origin_timestamp=row["origin_timestamp"],
                                true_Wm2=target, prediction_Wm2=value, stored_prediction_Wm2=reference,
                                prediction_deviation_Wm2=abs(value-reference), gradient_forward_deviation_Wm2=abs(value-baseline),
                                pooling_forward_deviation_Wm2=pooling_delta, flat_maps=zero_maps, layers=layer_names))
            captured.clear()
            del x, z, prediction, grads
            if n % 20 == 0 or n == len(selection):
                print(f"H{horizon} {role}: {n}/{len(selection)}", flush=True)
        for handle in handles:
            handle.remove()
        assert digest(folder / "best.pt") == entry["checkpoint_sha256"]
        del model
        torch.cuda.empty_cache()
    with (out / "predictions_and_cam_audit.csv").open("w", newline="") as f:
        fields = [k for k in records[0] if k != "layers"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in records)
    write_json(out / "layer_audit.json", records)
    render(out, horizon, entries, selection, records)
    write_gallery(out, horizon, entries, selection)
    expected = len(selection) * len(entries) * len(STAGES)
    assert len(list((out / "gradcam/overlays").glob("*/*/*.png"))) == expected
    assert len(list((out / "gradcam/comparisons").glob("*.png"))) == len(selection)
    audit = dict(passed=True, started=start, finished=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                 horizon_min=horizon, physical_gpu=gpu, samples=len(selection), models=len(entries), stages=STAGES,
                 overlays_generated=expected, comparison_panels_generated=len(selection),
                 selection_source=str(selection_source), selection_sha256=digest(selection_source),
                 formula=f"alpha_k=mean_spatial(d yhat_{horizon}/d A_k); L_native=ReLU(sum_k(alpha_k*A_k)); display=minmax(bilinear(L_native))",
                 gradient_target=f"predicted GHI(t+{horizon}), not true label",
                 input_order="four frames oldest to newest; training BGR; display newest RGB frame",
                 normalization="per model/layer/sample minmax; colors compare relative positions within one map only",
                 prediction_map="FPN student: image_fpn output; reference models: repeat their deepest tap",
                 checkpoint_sha256={e["role"]: e["checkpoint_sha256"] for e in entries},
                 max_prediction_deviation_Wm2=max(r["prediction_deviation_Wm2"] for r in records),
                 max_gradient_forward_deviation_Wm2=max(r["gradient_forward_deviation_Wm2"] for r in records),
                 max_pooling_forward_deviation_Wm2=max(r["pooling_forward_deviation_Wm2"] for r in records),
                 flat_maps=sum(r["flat_maps"] for r in records), checkpoint_hashes_unchanged=True)
    write_json(out / "audit.json", audit)
    print("COMPLETE " + json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, choices=RUNS, required=True)
    parser.add_argument("--gpu", type=int, default=4)
    args = parser.parse_args()
    run(args.horizon, args.gpu)
