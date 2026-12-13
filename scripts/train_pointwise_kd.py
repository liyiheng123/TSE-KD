#!/usr/bin/env python3
"""Train single-horizon KD with fused image features and temporal-head OT/MMD.

The frozen teacher runs online on the student's batch. Spatial losses emphasize
distant corresponding points; the two temporal heads use Micro-OT and batch
distribution alignment. The default stage is a small real-data smoke test.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from datetime import datetime
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from solar_kd.batch_diversity import make_batch_diversity_sampler
from solar_kd.paths import normalize_config_paths, resolve_project_path
from solar_kd.pointwise_distillation import SpatialFeatureCapture
from solar_kd.pointwise_objective import PointwiseDistillationLoss
from solar_kd import h120_transfer
from solar_kd.single_horizon_transfer import (
    SingleHorizonDataset, build_model as scalar_build_model,
    export_predictions as scalar_export_predictions, metrics,
    validate_horizon as scalar_validate_horizon,
)

METHOD = "reverse_weighted_multiscale_spatial_head_ot_mmd_h60"
FPN_METHOD = "resize_concat_fpn_spatial_head_ot_mmd_h60"
FROZEN_DECODER_METHOD = "fpn_frozen_teacher_decoder_h60"
DEFAULT_CONFIG = ROOT / "configs/folsom_pointwise_kd_h60.yaml"


def validate_horizon(cfg):
    return (h120_transfer.validate_horizon(cfg) if cfg["horizons_min"] in ([120], [240])
            else scalar_validate_horizon(cfg))


def build_model(cfg, role, pretrained):
    factory = h120_transfer.build_model if cfg["horizons_min"] in ([120], [240]) else scalar_build_model
    return factory(cfg, role, pretrained)


def export_predictions(folder, cfg, run_id, prediction, target, indices, persistence):
    exporter = h120_transfer.export_predictions if cfg["horizons_min"] in ([120], [240]) else scalar_export_predictions
    return exporter(folder, cfg, run_id, prediction, target, indices, persistence)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_config(path=DEFAULT_CONFIG):
    selected = normalize_config_paths(yaml.safe_load(resolve_project_path(path).read_text()))
    source = Path(selected["source_protocol"])
    previous = normalize_config_paths(json.loads(source.read_text()))
    # Carry data/model/training settings, not obsolete alignment descriptions,
    # aligner state or source-run initialization fingerprints.
    retained = (
        "seed", "epochs", "batch_size", "workers", "head_lr", "backbone_lr",
        "weight_decay", "warmup_epochs", "eta_min", "gradient_clip", "train_bf16",
        "huber_delta_Wm2", "dataset", "local_mirror", "splits", "teacher_model",
        "student_model", "initialization_reference", "teacher_checkpoint",
        "teacher_sha256", "point_scale",
    )
    cfg = {key: previous[key] for key in retained}
    for key in ("target_file", "target_file_sha256", "label_source_csv", "label_source_sha256"):
        if key in previous:
            cfg[key] = previous[key]
    cfg["output_mse_scale"] = previous.get("output_mse_scale", previous.get("supervised_mse_scale"))
    cfg["reliability_scale"] = previous.get("reliability_scale", previous.get("effective_reliability_scale_Wm2"))
    student_model = {**cfg["student_model"], **selected.get("student_model", {})}
    cfg.update(selected, student_model=student_model)
    cfg.pop("pointwise_weight", None)
    cfg.pop("history", None)
    method = FPN_METHOD if student_model.get("fpn_channels") is not None else METHOD
    if student_model.get("freeze_teacher_decoder", False):
        method = FROZEN_DECODER_METHOD
        student_model["teacher_decoder_dropout"] = cfg["teacher_model"]["dropout"]
    horizons = selected.get("horizons_min", previous.get("horizons_min", [60]))
    indices = selected.get("target_indices", previous.get("target_indices", [5]))
    if horizons != previous.get("horizons_min", [60]) or indices != previous.get("target_indices", [5]):
        raise ValueError("selected horizon must match the source teacher protocol")
    method = method.removesuffix("h60") + f"h{horizons[0]}"
    cfg.update(method=method, horizons_min=horizons, target_indices=indices,
               source_protocol_sha256=file_sha(source))
    validate_horizon(cfg)
    if cfg["horizons_min"] in ([120], [240]) and file_sha(cfg["target_file"]) != cfg["target_file_sha256"]:
        raise ValueError("external targets checksum mismatch")
    return cfg


def output_directory(value, method=METHOD):
    """Keep writes in this checkout and reject existing historical runs."""
    path = resolve_project_path(value).resolve()
    if not path.is_relative_to(ROOT) or path == ROOT:
        raise ValueError("output directory must be inside this project")
    if path.parts[len(ROOT.parts)] in {"src", "tests", "scripts", "configs", "weights"}:
        raise ValueError("output directory cannot be a source or weight directory")
    protocol = path / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()).get("method") != method:
            raise ValueError("refusing to overwrite an existing historical experiment")
    elif any((path / name).exists() for name in ("best.pt", "last.pt", "test_predictions.npz")):
        raise ValueError("refusing to overwrite an existing historical run")
    return path


def select_idle_gpu(requested=None):
    query = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True)
    available = {}
    for line in csv.reader(query.splitlines()):
        if len(line) == 3:
            available[int(line[0])] = (int(line[1]), int(line[2]))
    idle = [index for index, (memory, utilization) in available.items()
            if memory < 512 and utilization <= 5]
    if requested is not None:
        if requested not in idle:
            raise RuntimeError(f"GPU {requested} is not idle; idle GPUs: {idle}")
        return requested
    if not idle:
        raise RuntimeError("no idle GPU available (requires memory <512 MiB and utilization <=5%)")
    return idle[0]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_teacher(cfg, device):
    path = Path(cfg["teacher_checkpoint"])
    if file_sha(path) != cfg["teacher_sha256"]:
        raise ValueError("teacher checkpoint does not match the source protocol")
    model = build_model(cfg, "teacher", pretrained=False)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("horizons_min") != cfg["horizons_min"] or saved.get("target_indices") != cfg["target_indices"]:
        raise ValueError("teacher checkpoint horizon must match the training labels")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def build_student(cfg, device, initialize=True):
    # Initialize from the explicit local weight file; never download weights.
    model = build_model(cfg, "student", pretrained=False)
    if initialize:
        reference = cfg["initialization_reference"]["student"]
        if file_sha(reference["path"]) != reference["sha256"]:
            raise ValueError("student visual initialization checksum mismatch")
        official = torch.load(reference["path"], map_location="cpu", weights_only=True)
        features = {key.removeprefix("features."): value for key, value in official.items()
                    if key.startswith("features.")}
        model.image_encoder.load_state_dict(features, strict=True)
        if cfg["student_model"].get("freeze_teacher_decoder", False):
            teacher_path = Path(cfg["teacher_checkpoint"])
            if file_sha(teacher_path) != cfg["teacher_sha256"]:
                raise ValueError("teacher decoder checkpoint checksum mismatch")
            saved_teacher = torch.load(teacher_path, map_location="cpu", weights_only=True)
            decoder = {key.removeprefix("predictor."): value
                       for key, value in saved_teacher["model_state_dict"].items()
                       if key.startswith("predictor.")}
            model.predictor.load_state_dict(decoder, strict=True)
    return model.to(device)


def make_objective(cfg, device):
    settings = {key: cfg[key] for key in (
        "point_scale", "output_mse_scale", "reliability_scale", "output_weight",
        "image_relation_weight", "spatial_weight", "head_matching_weight",
        "head_distribution_weight", "teacher_channels", "spatial_temperature", "temporal_dim",
        "latent_tokens", "sinkhorn_epsilon", "sinkhorn_iterations", "distribution_bandwidth",
    )}
    fpn_channels = cfg.get("student_model", {}).get("fpn_channels")
    if fpn_channels is None:
        settings.update(student_channels=cfg["student_channels"],
                        spatial_stage_weights=cfg["spatial_stage_weights"])
    return PointwiseDistillationLoss(
        **settings, fpn_channels=fpn_channels, huber_delta=cfg["huber_delta_Wm2"],
        fusion_alignment_weight=cfg.get("fusion_alignment_weight", 0.),
        prediction_alignment_weight=cfg.get("prediction_alignment_weight", 0.),
    ).to(device)


def optimizer_for(cfg, model, objective):
    head = [p for name, p in model.named_parameters()
            if p.requires_grad and not name.startswith("image_encoder.")]
    backbone = [p for name, p in model.named_parameters()
                if p.requires_grad and name.startswith("image_encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": head + list(objective.parameters()), "lr": cfg["head_lr"]},
        {"params": backbone, "lr": cfg["backbone_lr"]},
    ], weight_decay=cfg["weight_decay"])

    def schedule(rate):
        def factor(epoch):
            if epoch < cfg["warmup_epochs"]:
                return .1 + .9 * epoch / cfg["warmup_epochs"]
            progress = (epoch - cfg["warmup_epochs"]) / max(1, cfg["epochs"] - cfg["warmup_epochs"])
            minimum = cfg["eta_min"] / rate
            return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2
        return factor

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [schedule(group["lr"]) for group in optimizer.param_groups]
    )
    return optimizer, scheduler


def loader(cfg, split, epoch=0, device=None):
    dataset_class = h120_transfer.SingleHorizonDataset if cfg["horizons_min"] in ([120], [240]) else SingleHorizonDataset
    dataset = dataset_class(cfg, split)
    training = split == "train"
    epoch_seed = cfg["seed"] + epoch * 1009
    sampler = make_batch_diversity_sampler(
        dataset, mode=cfg.get("sampling", "sample"), batch_size=cfg["batch_size"], block_size=512,
        seed=epoch_seed,
    ) if training else None
    return DataLoader(
        dataset, batch_size=cfg["batch_size"], sampler=sampler, shuffle=False,
        num_workers=cfg["workers"], pin_memory=device is not None and device.type == "cuda",
        drop_last=training, generator=torch.Generator().manual_seed(epoch_seed),
        **({"prefetch_factor": 2} if cfg["workers"] else {}),
    )


def move(batch, device):
    images, history, target, indices = batch
    return (images.to(device).float().mul_(1 / 255), history.to(device).float(),
            target.to(device).float(), indices)


def forecast(cfg, model, split, device, fusion_ranges=None):
    """Student-only prediction; no feature capture or teacher forward."""
    batches = loader(cfg, split, device=device)
    model.eval()
    chunks = [[], [], [], []]
    try:
        with torch.inference_mode():
            for batch in batches:
                images, history, target, indices = move(batch, device)
                prediction, features = model(images, history)
                if fusion_ranges is not None:
                    image, ghi = features.get("concat", features["fusion"]).chunk(2, dim=-1)
                    for key, tensor in (("raw_ghi_Wm2", history), ("encoded_image", features["image"]),
                                        ("encoded_ghi", features["temporal"]), ("concat_image", image),
                                        ("concat_ghi", ghi)):
                        low, high = torch.aminmax(tensor)
                        previous = fusion_ranges.get(key, [math.inf, -math.inf])
                        fusion_ranges[key] = [min(float(low), previous[0]), max(float(high), previous[1])]
                for bucket, value in zip(chunks, (
                    prediction.float().cpu().numpy(), target.cpu().numpy(),
                    indices.numpy(), history[:, -1:].cpu().numpy(),
                )):
                    bucket.append(value)
    finally:
        batches.dataset.close()
    arrays = [np.concatenate(values) for values in chunks]
    return (*arrays, metrics(arrays[0], arrays[1], arrays[3]))


def fingerprint(module):
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        value = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path, cfg, model, objective, optimizer, scheduler,
                    epoch, step, best, history):
    numpy_state = np.random.get_state()
    payload = dict(
        method=cfg.get("method", METHOD), config=cfg,
        horizons_min=cfg.get("horizons_min", [60]), target_indices=cfg.get("target_indices", [5]),
        model_state_dict=model.state_dict(), objective_state_dict=objective.state_dict(),
        optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
        epoch=epoch, global_step=step, best_val_rmse=float(best), history=history,
        torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
        numpy_rng=torch.from_numpy(numpy_state[1].astype(np.int64)),
        numpy_rng_pos=int(numpy_state[2]), numpy_rng_has_gauss=int(numpy_state[3]),
        numpy_rng_cached_gaussian=float(numpy_state[4]),
        cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
    )
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, objective=None, optimizer=None, scheduler=None,
                       restore_rng=False, method=METHOD, horizons_min=(60,)):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("method") != method or saved.get("horizons_min") != list(horizons_min)
            or saved.get("target_indices") != [None if horizon in (120, 240) else horizon // 10 - 1
                                                for horizon in horizons_min]):
        raise ValueError("checkpoint method or horizon does not match the requested experiment")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    if objective is not None:
        objective.load_state_dict(saved["objective_state_dict"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(saved["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(saved["scheduler_state_dict"])
    if restore_rng:
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(("MT19937", saved["numpy_rng"].numpy().astype(np.uint32),
                             saved["numpy_rng_pos"], saved["numpy_rng_has_gauss"],
                             saved["numpy_rng_cached_gaussian"]))
        if saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved


def gradient_norm(module):
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    if not gradients or not all(torch.isfinite(value).all() for value in gradients):
        raise AssertionError("missing or nonfinite student/projector gradients")
    return sum(float(value.detach().float().square().sum()) for value in gradients) ** .5


def feature_captures(teacher, student, objective):
    teacher_kwargs = {"teacher_layers": (11,)} if objective.fused_spatial else {}
    return (SpatialFeatureCapture(teacher, "teacher", **teacher_kwargs),
            SpatialFeatureCapture(student, "student"))


def update(cfg, teacher_capture, student_capture, objective, optimizer, batch, device):
    images, history, target, _ = move(batch, device)
    with torch.no_grad():
        teacher_prediction, teacher_features = teacher_capture(images, history)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and cfg["train_bf16"]):
        prediction, student_features = student_capture(images, history)
    values = objective(prediction, target, teacher_prediction, student_features, teacher_features)
    if not torch.isfinite(values["loss"]):
        raise RuntimeError("nonfinite pointwise training loss")
    values["loss"].backward()
    parameters = [*student_capture.model.parameters(), *objective.parameters()]
    torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {key: float(value.detach()) for key, value in values.items()}


def smoke(cfg, output, device, steps=2):
    """Real input/label updates, frozen teacher, checkpoint and inference check."""
    seed_everything(cfg["seed"])
    teacher, student = build_teacher(cfg, device), build_student(cfg, device)
    objective = make_objective(cfg, device)
    optimizer, scheduler = optimizer_for(cfg, student, objective)
    teacher_before = fingerprint(teacher)
    frozen_decoder = cfg.get("student_model", {}).get("freeze_teacher_decoder", False)
    if frozen_decoder:
        decoder_before = fingerprint(student.predictor)
        if decoder_before != fingerprint(teacher.predictor):
            raise AssertionError("student decoder differs from the selected teacher decoder")
    tc, sc = feature_captures(teacher, student, objective)
    batches = loader(cfg, "train", 1, device=device)
    records, norms = [], []
    student.train()
    try:
        for index, batch in enumerate(batches):
            records.append(update(cfg, tc, sc, objective, optimizer, batch, device))
            spatial_modules = ({"student_fpn": student.image_fpn, "spatial_fused_projector": objective.spatial}
                               if objective.fused_spatial else
                               {f"spatial_{stage}_projector": layer
                                for stage, layer in objective.spatial.layers.items()})
            if cfg.get("student_model", {}).get("fpn_pool_size", 1) > 1:
                spatial_modules["student_spatial_readout"] = student.image_pool
            if frozen_decoder:
                spatial_modules["student_fusion_projection"] = student.fusion_projection
            norms.append({
                "student_backbone": gradient_norm(student.image_encoder),
                **{name: gradient_norm(layer) for name, layer in spatial_modules.items()},
                "image_ot_projector": gradient_norm(objective.micro["image"]),
                "ghi_ot_projector": gradient_norm(objective.micro["ghi"]),
                "student_image_temporal": gradient_norm(student.image_temporal),
                "student_ghi_temporal": gradient_norm(student.temporal_encoder),
            })
            if not all(value > 0 for value in norms[-1].values()):
                raise AssertionError("distillation gradient did not reach a backbone/head/projector")
            if any(parameter.grad is not None for parameter in teacher.parameters()):
                raise AssertionError("frozen teacher received gradients")
            if frozen_decoder and (student.predictor.training or any(
                    parameter.requires_grad or parameter.grad is not None
                    for parameter in student.predictor.parameters())):
                raise AssertionError("student teacher-derived decoder must stay frozen in eval mode")
            print(f"SMOKE step={index + 1}/{steps} loss={records[-1]['loss']:.6f}", flush=True)
            if index + 1 == steps:
                break
    finally:
        batches.dataset.close()
        tc.close()
        sc.close()
    if len(records) != steps:
        raise ValueError("not enough complete training batches for the requested smoke steps")
    if fingerprint(teacher) != teacher_before:
        raise AssertionError("teacher state changed during student updates")
    if frozen_decoder and fingerprint(student.predictor) != decoder_before:
        raise AssertionError("frozen student decoder weights changed during updates")
    scheduler.step()
    prediction, target, indices, persistence, validation = forecast(cfg, student, "val", device)
    path = output / "smoke_checkpoint.pt"
    save_checkpoint(path, cfg, student, objective, optimizer, scheduler, 0, steps,
                    validation["RMSE_Wm2"], [])
    replica = build_student(cfg, device, initialize=False)
    replica_objective = make_objective(cfg, device)
    method = cfg.get("method", METHOD)
    restore_checkpoint(path, replica, replica_objective, method=method,
                       horizons_min=cfg["horizons_min"])
    if fingerprint(replica_objective) != fingerprint(objective):
        raise AssertionError("projector checkpoint roundtrip changed state")
    replica_prediction, *_ = forecast(cfg, replica, "val", device)
    np.testing.assert_allclose(replica_prediction, prediction, rtol=1e-6, atol=1e-5)
    summary = dict(
        passed=True, formal_training=False, method=method, steps=steps,
        batch_size=cfg["batch_size"], teacher_frozen_unchanged=True,
        checkpoint_roundtrip=True, student_only_inference=True,
        spatial_layers=["fused"] if objective.fused_spatial else ["early", "middle", "late"],
        spatial_weighting="softmax(+distance/temperature) at fixed image coordinates",
        temporal_heads="image and GHI: original Micro-OT plus RBF MMD on head vectors",
        gradient_norms=norms, losses=records, validation=validation,
        device=str(device), physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch_version=str(torch.__version__), time=now(),
    )
    if frozen_decoder:
        summary.update(teacher_decoder_frozen_unchanged=True,
                       teacher_decoder_fingerprint=decoder_before,
                       teacher_decoder_matches_selected_teacher=True,
                       student_fusion_projection=[student.fusion_projection.in_features,
                                                  student.fusion_projection.out_features])
    save_json(output / "smoke.json", summary)
    np.savez_compressed(output / "smoke_validation.npz", prediction=prediction,
                        target=target, indices=indices, persistence=persistence)
    print("SMOKE PASSED: " + json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def train(cfg, output, device, resume=False):
    seed_everything(cfg["seed"])
    teacher = build_teacher(cfg, device)
    student = build_student(cfg, device, initialize=not resume)
    objective = make_objective(cfg, device)
    optimizer, scheduler = optimizer_for(cfg, student, objective)
    history, step, start, best = [], 0, 1, float("inf")
    if resume:
        saved = restore_checkpoint(output / "last.pt", student, objective, optimizer,
                                   scheduler, restore_rng=True, method=cfg["method"],
                                   horizons_min=cfg["horizons_min"])
        if saved["config"] != cfg:
            raise ValueError("resume configuration differs from the saved pointwise run")
        history, step = saved["history"], saved["global_step"]
        start, best = saved["epoch"] + 1, saved["best_val_rmse"]
    else:
        if (output / "last.pt").exists():
            raise ValueError("last.pt already exists; use --resume or a new output directory")
        *_, initial = forecast(cfg, student, "val", device)
        best = initial["RMSE_Wm2"]
        for name in ("last.pt", "best.pt"):
            save_checkpoint(output / name, cfg, student, objective, optimizer,
                            scheduler, 0, 0, best, history)
        save_json(output / "initial_validation.json", initial)
    for epoch in range(start, cfg["epochs"] + 1):
        student.train()
        objective.train()
        tc, sc = feature_captures(teacher, student, objective)
        batches = loader(cfg, "train", epoch, device=device)
        totals, count = {}, 0
        try:
            for index, batch in enumerate(batches, 1):
                record = update(cfg, tc, sc, objective, optimizer, batch, device)
                size = len(batch[-1])
                for key, value in record.items():
                    totals[key] = totals.get(key, 0.) + value * size
                count += size
                step += 1
                if index == 1 or index % 50 == 0:
                    print(f"EPOCH {epoch}/{cfg['epochs']} batch={index}/{len(batches)} loss={record['loss']:.6f}", flush=True)
        finally:
            batches.dataset.close()
            tc.close()
            sc.close()
        if count == 0:
            raise ValueError("training split has no complete batch")
        *_, validation = forecast(cfg, student, "val", device)
        row = dict(epoch=epoch, global_step=step,
                   **{f"train_{key}": value / count for key, value in totals.items()},
                   **{f"val_{key}": value for key, value in validation.items()})
        improved = validation["RMSE_Wm2"] < best
        best = min(best, validation["RMSE_Wm2"])
        scheduler.step()
        history.append(row)
        save_checkpoint(output / "last.pt", cfg, student, objective, optimizer,
                        scheduler, epoch, step, best, history)
        if improved:
            save_checkpoint(output / "best.pt", cfg, student, objective, optimizer,
                            scheduler, epoch, step, best, history)
        save_json(output / "history.json", history)
        with (output / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        save_json(output / "status.json", dict(status="training", epoch=epoch,
                  global_step=step, best_val_rmse=best, time=now()))
        print(f"EPOCH_DONE {epoch} validation_nRMSE={validation['nRMSE_percent']:.6f}%", flush=True)
    save_json(output / "status.json", dict(status="completed", epochs=cfg["epochs"],
              global_step=step, best_val_rmse=best, method=cfg["method"], time=now()))


def evaluate(cfg, output, device):
    student = build_student(cfg, device, initialize=False)
    saved = restore_checkpoint(output / "best.pt", student, method=cfg["method"],
                               horizons_min=cfg["horizons_min"])
    ranges = {} if cfg["student_model"].get("fpn_channels") is not None else None
    prediction, target, indices, persistence, result = forecast(cfg, student, "test", device, ranges)
    export_predictions(output, cfg, output.name, prediction, target, indices, persistence)
    result.update(method=cfg["method"], selected_epoch=saved["epoch"], horizon_min=cfg["horizons_min"][0],
                  checkpoint_sha256=file_sha(output / "best.pt"))
    save_json(output / "test_metrics.json", result)
    if ranges is not None:
        save_json(output / "test_fusion_ranges.json", dict(
            samples=len(indices), selected_epoch=saved["epoch"],
            checkpoint_sha256=result["checkpoint_sha256"], ranges=ranges,
        ))
    print("EVALUATION: " + json.dumps(result), flush=True)
    return result


def limited_config(cfg, max_train_samples, max_val_samples):
    result = copy.deepcopy(cfg)
    for split, maximum in (("train", max_train_samples), ("val", max_val_samples)):
        for key in ("indices", "timestamps"):
            if key in result["splits"][split]:
                result["splits"][split][key] = result["splits"][split][key][:maximum]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="use the explicitly selected GPU even when another process is present")
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--steps", type=int, default=2, help="smoke updates only")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.steps <= 0 or (args.batch_size is not None and args.batch_size <= 0):
        parser.error("steps and batch size must be positive")
    if args.workers is not None and args.workers < 0:
        parser.error("workers must be nonnegative")
    if args.stage != "smoke" and (args.max_train_samples or args.max_val_samples):
        parser.error("sample limits are available only for smoke tests")
    if args.resume and args.stage != "train":
        parser.error("--resume is available only for training")
    cfg = load_config(args.config)
    cfg["batch_size"] = args.batch_size or (4 if args.stage == "smoke" else cfg["batch_size"])
    cfg["workers"] = args.workers if args.workers is not None else (0 if args.stage == "smoke" else cfg["workers"])
    output = output_directory(args.output_dir or cfg["output_dir"], cfg["method"])
    if args.stage == "smoke":
        cfg = limited_config(cfg, args.max_train_samples or args.steps * cfg["batch_size"],
                             args.max_val_samples or cfg["batch_size"])
        output = output_directory(output / "smoke", cfg["method"])
    cfg["output_dir"] = str(output)
    output.mkdir(parents=True, exist_ok=True)
    runtime_paths = {
        "TMPDIR": ROOT / "outputs" / "pointwise_tmp",
        "TORCH_HOME": ROOT / "outputs" / "torch_cache",
        "CUDA_CACHE_PATH": ROOT / "outputs" / "cuda_cache",
        "TRITON_CACHE_DIR": ROOT / "outputs" / "triton_cache",
    }
    for name, path in runtime_paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = str(runtime_paths["TMPDIR"])
    if args.device == "cuda":
        gpu = args.gpu if args.allow_shared_gpu else select_idle_gpu(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this process")
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    protocol = output / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != cfg:
        raise ValueError("output directory already has a different configuration")
    save_json(protocol, cfg)
    print(f"POINTWISE method={cfg['method']} stage={args.stage} output={output} device={device}", flush=True)
    if args.stage == "smoke":
        smoke(cfg, output, device, args.steps)
    elif args.stage == "train":
        train(cfg, output, device, args.resume)
    else:
        evaluate(cfg, output, device)


if __name__ == "__main__":
    main()
