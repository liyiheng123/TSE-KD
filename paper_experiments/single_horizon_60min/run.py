#!/usr/bin/env python3
"""Independent single-horizon supervised teacher/student training, one GPU each."""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MPLBACKEND", "Agg")
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "configs/folsom_single_horizon_60min.yaml"
sys.path.insert(0, str(ROOT / "src"))
from solar_kd.data import SolarH5Dataset, BlockShuffleSampler
from solar_kd.engine import build_model


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources():
    return [Path(__file__), CONFIG] + [ROOT / "src/solar_kd" / n for n in ("models.py", "data.py", "engine.py")]


def code_hash():
    return hashlib.sha256("".join(str(p.relative_to(ROOT)) + sha(p) for p in sources()).encode()).hexdigest()


def config():
    return json.loads((HERE / "protocol.json").read_text())


def directory(cfg, role):
    name = "T_SUP_H60" if role == "teacher" else "S_SUP_CONCAT_H60"
    return HERE / "runs" / f"{name}_seed{cfg['seed']}"


def prepare():
    if (HERE / "protocol.json").exists():
        assert config()["horizons_min"] == [60]
        assert json.loads((HERE / "code_version.json").read_text())["sha256"] == code_hash()
        print("Existing single-horizon protocol preserved", flush=True)
        return
    cfg = yaml.safe_load(CONFIG.read_text())
    source = ROOT / cfg["source_protocol"]
    base = json.loads(source.read_text())
    prior_path = ROOT / cfg["teacher_source_protocol"]
    prior = json.loads(prior_path.read_text())
    assert base["splits"] == prior["splits"]
    for k in ("dataset", "local_mirror", "splits", "channel_order", "timestamp_source", "timestamp_source_sha256",
              "source_timezone", "normalizer_fit", "split_policy", "augmentation"):
        cfg[k] = copy.deepcopy(base[k])
    cfg["student_model"] = copy.deepcopy(base["student_model"])
    teacher_payload = torch.load(prior["teacher_checkpoint"], map_location="cpu", weights_only=True)
    cfg["teacher_model"] = copy.deepcopy(teacher_payload["model_config"])
    for role in ("teacher", "student"):
        cfg[f"{role}_model"]["num_outputs"] = 1
        cfg[f"{role}_model"]["pretrained_backbone"] = True
        for key in ("irradiance_mean", "irradiance_std"):
            cfg[f"{role}_model"][key] = base["student_model"][key]
    cfg["teacher_model"]["freeze_backbone"] = cfg["teacher_freeze_backbone"]
    cfg["student_model"]["fusion_type"] = cfg["student_fusion"]
    cfg["initialization_reference"] = {
        "teacher_architecture_checkpoint": prior["teacher_checkpoint"],
        "teacher_architecture_checkpoint_sha256": sha(prior["teacher_checkpoint"]),
        "trained_forecasting_weights_loaded": False,
        "teacher": {"path": cfg["teacher_model"]["pretrained_path"],
                    "sha256": sha(cfg["teacher_model"]["pretrained_path"])},
        "student": {"path": str(Path.home() / ".cache/torch/hub/checkpoints/mobilenet_v3_large-5c1a4163.pth")},
    }
    cfg["initialization_reference"]["student"]["sha256"] = sha(cfg["initialization_reference"]["student"]["path"])
    data_path = cfg["local_mirror"] if Path(cfg["local_mirror"]).is_file() else cfg["dataset"]
    with h5py.File(data_path, "r", swmr=True) as handle:
        train_indices = cfg["splits"]["train"]["indices"]
        target = handle["train/irradiance_pred"][:, 5].astype(float)[train_indices]
        persistence = handle["train/irradiance_log"][:, 0].astype(float)[train_indices]
    valid = np.isfinite(target) & np.isfinite(persistence)
    error = abs(target[valid] - persistence[valid])
    delta = cfg["huber_delta_Wm2"]
    cfg["point_scale"] = float(np.mean(np.where(error <= delta, 0.5 * error**2, delta*(error-0.5*delta))))
    assert cfg["point_scale"] > 0
    cfg.update(created=now(), source_protocol_sha256=sha(source), teacher_source_protocol_sha256=sha(prior_path),
               history_order="newest_first stored; reversed to oldest-first for both images and GHI",
               target_description="Only HDF5 irradiance_pred column 5: future 60 minutes",
               output_shape="[batch,1]; no 10/30-minute targets used by loss or validation selection",
               loss="Final-prediction physical Huber(delta=25)/train-only H60 persistence Huber scale; teacher also retains 0.2 auxiliary true-label expert supervision",
               comparison_status="Exploratory single-horizon experiment after prior test review; no test-based selection")
    save_json(HERE / "protocol.json", cfg)
    (HERE / "protocol.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    for path in sources():
        destination = HERE / "code_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    save_json(HERE / "code_version.json", {"sha256": code_hash(), "created": now()})
    print(f"Prepared H60, seed={cfg['seed']}, splits=" + str({s: len(v['indices']) for s,v in cfg['splits'].items()}), flush=True)


class Dataset60(SolarH5Dataset):
    def __init__(self, cfg, split):
        source = cfg["local_mirror"] if Path(cfg["local_mirror"]).is_file() else cfg["dataset"]
        super().__init__(source, split, raw_images=True, history_order="newest_first")
        self.indices = cfg["splits"][split]["indices"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        raw = self.indices[index]
        images, history, targets = super().__getitem__(raw)
        return images, history, targets[[5]], raw


def loader(cfg, split, epoch=0):
    dataset = Dataset60(cfg, split)
    training = split == "train"
    sampler = BlockShuffleSampler(dataset, block_size=512, seed=cfg["seed"] + epoch*1009) if training else None
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch*1009)
    return DataLoader(dataset, batch_size=cfg["batch_size"], sampler=sampler, shuffle=False,
                      num_workers=cfg["workers"], pin_memory=True, drop_last=training,
                      generator=generator, **({"prefetch_factor": 2} if cfg["workers"] else {}))


def move(batch, device):
    images, history, target, indices = batch
    return images.to(device).float().mul_(1/255), history.to(device).float(), target.to(device).float(), indices


def model_for(cfg, role, pretrained=True):
    settings = dict(cfg[f"{role}_model"])
    settings["pretrained_backbone"] = pretrained
    model = build_model({}, role, model_config=settings)
    if pretrained:
        reference = cfg["initialization_reference"][role]
        assert sha(reference["path"]) == reference["sha256"]
        if role == "student":
            official = torch.load(reference["path"], map_location="cpu", weights_only=True)
            assert torch.equal(model.image_encoder[0][0].weight.detach().cpu(), official["features.0.0.weight"])
    return model


def loss_values(cfg, role, prediction, target, features):
    assert prediction.shape == target.shape and target.shape[1] == 1
    valid = torch.isfinite(target)
    if not valid.any():
        raise ValueError("No valid H60 labels in batch")
    point = F.huber_loss(prediction.float()[valid], target[valid], delta=cfg["huber_delta_Wm2"])
    aux = point.new_zeros(())
    if role == "teacher":
        experts = features["expert_predictions"].float()
        assert experts.shape == (len(target), 1, 3)
        aux = F.huber_loss(experts[valid], target[valid, None].expand(-1, 3), delta=cfg["huber_delta_Wm2"])
    total = (point + (cfg["teacher_auxiliary_expert_weight"]*aux if role == "teacher" else 0))/cfg["point_scale"]
    return total, point/cfg["point_scale"], aux/cfg["point_scale"]


def forecast(model, batches, device):
    model.eval()
    predictions, targets, indices, persistence = [], [], [], []
    with torch.inference_mode():
        for batch in batches:
            images, history, target, row = move(batch, device)
            prediction, _ = model(images, history)
            assert prediction.shape == target.shape and prediction.shape[1] == 1
            predictions.append(prediction.float().cpu().numpy())
            targets.append(target.cpu().numpy())
            indices.append(row.numpy())
            persistence.append(history[:, -1:].cpu().numpy())
    p, y = np.concatenate(predictions), np.concatenate(targets)
    assert np.isfinite(p).all()
    valid = np.isfinite(y)
    rmse = float(np.sqrt(np.mean((p.astype(float)[valid]-y.astype(float)[valid])**2)))
    return p, y, np.concatenate(indices), np.concatenate(persistence), rmse


def optimizer_for(cfg, model):
    backbone, heads = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith("image_encoder.") else heads).append(parameter)
    groups = [{"params": heads, "lr": cfg["head_lr"], "name": "heads"}]
    if backbone:
        groups.append({"params": backbone, "lr": cfg["backbone_lr"], "name": "backbone"})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    def schedule(base):
        def factor(epoch):
            if epoch < cfg["warmup_epochs"]:
                return 0.1 + 0.9*epoch/cfg["warmup_epochs"]
            progress = (epoch-cfg["warmup_epochs"])/max(1, cfg["epochs"]-cfg["warmup_epochs"])
            return cfg["eta_min"]/base + (1-cfg["eta_min"]/base)*(1+math.cos(math.pi*progress))/2
        return factor
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(g["lr"]) for g in groups])


def smoke(cfg, role, device):
    torch.manual_seed(cfg["seed"])
    model = model_for(cfg, role).to(device)
    dataset = Dataset60(cfg, "train")
    from torch.utils.data._utils.collate import default_collate
    batch = default_collate([dataset[i] for i in range(4)])
    images, history, target, indices = move(batch, device)
    assert images.shape[1:] == (4, 3, 256, 256) and target.shape == (4, 1)
    with h5py.File(dataset.path, "r", swmr=True) as handle:
        np.testing.assert_array_equal(target.cpu().numpy()[:, 0], handle["train/irradiance_pred"][indices.numpy(), 5])
        np.testing.assert_array_equal(history[:, -1].cpu().numpy(), handle["train/irradiance_log"][indices.numpy(), 0])
    model.eval()
    with torch.no_grad():
        pred, features = model(images, history)
        torch.testing.assert_close(pred, history[:, -1:], atol=1e-3, rtol=1e-6)
        if role == "student":
            assert model.fusion is None and "fusion_gate" not in features
    model.train()
    optimizer, _ = optimizer_for(cfg, model)
    name = "fusion_expert.3.weight" if role == "teacher" else "predictor.3.weight"
    before = dict(model.named_parameters())[name].detach().clone()
    # Zero-initialized residual heads need a few bf16 updates before gradients
    # reach the image LSTM; the first update is intentionally head-only.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["train_bf16"]):
            pred, features = model(images, history)
        total, _, _ = loss_values(cfg, role, pred.float(), target, features)
        assert torch.isfinite(total)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
        optimizer.step()
    assert not torch.equal(before, dict(model.named_parameters())[name])
    assert model.image_lstm.weight_ih_l0.grad is not None
    assert model.image_lstm.weight_ih_l0.grad.abs().sum() > 0
    if role == "teacher":
        assert all(not p.requires_grad and p.grad is None for p in model.image_encoder.parameters())
    else:
        assert model.image_encoder[0][0].weight.grad is not None
        assert model.image_encoder[0][0].weight.grad.abs().sum() > 0
    # Strict checkpoint round trip with one output and no legacy forecasting weights.
    state_path = HERE / f"smoke_{role}.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": cfg[f"{role}_model"]}, state_path)
    saved = torch.load(state_path, map_location="cpu", weights_only=True)
    replica = model_for(cfg, role, pretrained=False)
    compatible = replica.load_state_dict(saved["model_state_dict"], strict=True)
    assert not compatible.missing_keys and not compatible.unexpected_keys
    state_path.unlink()
    dataset.close()
    report = {"passed": True, "formal_result": False, "role": role, "seed": cfg["seed"],
              "real_training_samples": 4, "optimizer_updates": 3, "output_shape": [4, 1],
              "target_indices": [5], "horizons_min": [60], "head_updated": True,
              "image_lstm_gradient_nonzero": True, "strict_checkpoint_roundtrip": True,
              "teacher_backbone_frozen": role == "teacher", "student_fusion": cfg["student_fusion"] if role == "student" else None,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "loss": float(total.detach()), "time": now(), "code_sha256": code_hash()}
    save_json(HERE / f"smoke_{role}.json", report)
    print(json.dumps(report, indent=2), flush=True)


def checkpoint(path, cfg, role, model, optimizer, scheduler, metadata, history):
    payload = {**metadata, "role": role, "model_state_dict": model.state_dict(),
               "model_config": cfg[f"{role}_model"], "model_variant": "raw", "target_indices": [5],
               "horizons_min": [60], "data_history_order": "newest_first",
               "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
               "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
               "numpy_rng": torch.from_numpy(np.random.get_state()[1].astype(np.int64)),
               "numpy_rng_pos": np.random.get_state()[2], "python_rng": random.getstate(),
               "history": history, "protocol_sha256": sha(HERE / "protocol.json"), "code_sha256": code_hash()}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(cfg, role, device):
    output = directory(cfg, role)
    output.mkdir(parents=True, exist_ok=True)
    status_file = output / "status.json"
    if status_file.exists() and json.loads(status_file.read_text())["status"] == "completed":
        print(f"Reusing completed {output.name}", flush=True)
        return
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model_for(cfg, role).to(device)
    optimizer, scheduler = optimizer_for(cfg, model)
    start, step, best, bad, history = 1, 0, float("inf"), 0, []
    last = output / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        assert saved["protocol_sha256"] == sha(HERE / "protocol.json")
        assert saved["code_sha256"] == code_hash()
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        np.random.set_state(("MT19937", saved["numpy_rng"].cpu().numpy().astype(np.uint32), saved["numpy_rng_pos"], 0, 0.0))
        random.setstate(saved["python_rng"])
        start, step, best, bad, history = saved["epoch"]+1, saved["global_step"], saved["best_val_rmse"], saved["bad_epochs"], saved["history"]
    identity = {"run_id": output.name, "role": role, "seed": cfg["seed"], "horizons_min": [60],
                "target_indices": [5], "teacher_used_for_student": False,
                "initialization": cfg["initialization"], "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "protocol_sha256": sha(HERE / "protocol.json"), "code_sha256": code_hash(),
                "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "started_or_resumed": now()}
    save_json(output / "run.json", identity)
    validation = loader(cfg, "val")
    for epoch in range(start, cfg["epochs"]+1):
        started = time.monotonic()
        model.train()
        sums, count = np.zeros(3), 0
        batches = loader(cfg, "train", epoch)
        save_json(status_file, {**identity, "status": "training", "epoch": epoch, "batch": 0, "global_step": step, "updated": now()})
        for number, batch in enumerate(batches, 1):
            images, ghi, target, _ = move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["train_bf16"]):
                prediction, features = model(images, ghi)
            total, point, aux = loss_values(cfg, role, prediction.float(), target, features)
            assert torch.isfinite(total)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            optimizer.step()
            step += 1
            count += len(images)
            sums += np.array([float(v.detach()) for v in (total, point, aux)]) * len(images)
            if number == 1 or number % 50 == 0:
                print(f"{output.name} epoch {epoch}/{cfg['epochs']} batch {number}/{len(batches)} step={step} loss={float(total.detach()):.6f}", flush=True)
                save_json(status_file, {**identity, "status": "training", "epoch": epoch, "batch": number,
                                       "global_step": step, "updated": now()})
        batches.dataset.close()
        p, y, indices, persistence, rmse = forecast(model, validation, device)
        row = {"epoch": epoch, "global_step": step, "train_loss": sums[0]/count,
               "train_true_loss": sums[1]/count, "train_aux_loss": sums[2]/count,
               "val_rmse_Wm2": rmse, "head_lr": optimizer.param_groups[0]["lr"],
               "seconds": time.monotonic()-started}
        improved = rmse < best
        if improved:
            best, bad = rmse, 0
        else:
            bad += 1
        scheduler.step()
        history.append(row)
        metadata = {**identity, "epoch": epoch, "global_step": step, "best_val_rmse": best,
                    "validation_rmse": rmse, "bad_epochs": bad}
        checkpoint(last, cfg, role, model, optimizer, scheduler, metadata, history)
        if improved:
            shutil.copy2(last, output / "best.pt")
            np.savez_compressed(output / "validation_best.npz", prediction=p, target=y, indices=indices)
        write_csv(output / "history.csv", history)
        save_json(status_file, {**metadata, "status": "training", "updated": now()})
        print(f"{output.name} EPOCH_DONE {epoch}/{cfg['epochs']} step={step} valRMSE={rmse:.5f} best={best:.5f} sec={row['seconds']:.1f}", flush=True)
        if bad >= cfg["patience"]:
            print(f"Validation early stopping, patience={cfg['patience']}", flush=True)
            break
    validation.dataset.close()
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    save_json(status_file, {**identity, "status": "completed", "epochs_completed": len(history),
                           "actual_optimizer_updates": step, "selected_epoch": selected["epoch"],
                           "selected_global_step": selected["global_step"], "best_val_rmse": best,
                           "checkpoint": str(output / "best.pt"), "checkpoint_sha256": sha(output / "best.pt"), "finished": now()})


def evaluate(cfg, role, device):
    output = directory(cfg, role)
    assert json.loads((output / "status.json").read_text())["status"] == "completed"
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    assert selected["protocol_sha256"] == sha(HERE / "protocol.json")
    model = model_for(cfg, role, pretrained=False).to(device)
    model.load_state_dict(selected["model_state_dict"], strict=True)
    batches = loader(cfg, "test")
    prediction, target, indices, persistence, rmse = forecast(model, batches, device)
    batches.dataset.close()
    np.testing.assert_array_equal(indices, cfg["splits"]["test"]["indices"])
    timestamps = cfg["splits"]["test"]["timestamps"]
    checkpoint_hash = sha(output / "best.pt")
    np.savez_compressed(output / "test_predictions.npz", prediction=prediction, target=target, indices=indices,
                        persistence=persistence, checkpoint_sha256=checkpoint_hash, timestamps=timestamps, horizons_min=[60])
    rows = []
    for i, stamp in enumerate(timestamps):
        rows.append({"run_id": output.name, "seed": cfg["seed"], "h5_index": int(indices[i]),
                     "origin_timestamp": stamp,
                     "target_timestamp_60": str(datetime.fromisoformat(stamp)+timedelta(minutes=60)),
                     "pred_60_Wm2": float(prediction[i,0]), "true_60_Wm2": float(target[i,0]),
                     "persistence_Wm2": float(persistence[i,0]), "valid_60": int(np.isfinite(target[i,0]))})
    write_csv(output / "test_predictions_60min.csv", rows)
    valid = np.isfinite(target[:,0])
    p, y, base = prediction[valid,0].astype(float), target[valid,0].astype(float), persistence[valid,0].astype(float)
    error = p-y
    baseline_rmse = float(np.sqrt(np.mean((base-y)**2)))
    sys.path.insert(0, str(ROOT.parent / "Time_LLM_base"))
    from utils.ramp_score import get_ramp_score
    metrics = {"samples": int(valid.sum()), "horizon_min": 60, "RMSE_Wm2": rmse,
               "MAE_Wm2": float(np.mean(abs(error))), "Bias_Wm2": float(error.mean()),
               "nRMSE_percent": float(100*rmse/np.mean(abs(y))),
               "R2": float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
               "persistence_RMSE_Wm2": baseline_rmse, "ForecastSkill_percent": 100*(1-rmse/baseline_rmse),
               "RS_legacy": float(get_ramp_score(y.tolist(), p.tolist(), avg_mins=2, sens=5.0)),
               "RS_limitation": "Legacy sample-index diagnostic including date gaps; not a within-origin ramp metric",
               "checkpoint_sha256": checkpoint_hash, "selected_epoch": selected["epoch"], "evaluation_dtype": "float32"}
    save_json(output / "test_metrics.json", metrics)
    print("FINAL " + json.dumps(metrics), flush=True)


def launch(cfg):
    for role in ("teacher", "student"):
        smoke_report = json.loads((HERE / f"smoke_{role}.json").read_text())
        assert smoke_report["passed"] and smoke_report["code_sha256"] == code_hash()
    lock = open(f"/tmp/solar_kd_h60_{sha(HERE/'protocol.json')[:16]}.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (HERE / "pipeline.pid").write_text(str(os.getpid())+"\n")
    children = {}
    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    for role in ("teacher", "student"):
        gpu = cfg[f"{role}_gpu"]
        stream = (logs / f"{role}.log").open("a")
        child = subprocess.Popen([sys.executable, "-u", str(Path(__file__)), "--stage", "train", "--role", role, "--device", "cuda:0"],
                                 cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                 stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        stream.close()
        children[role] = child
        print(f"Started {role} single-H60 supervision: GPU{gpu}, PID{child.pid}", flush=True)
    while any(child.poll() is None for child in children.values()):
        save_json(HERE / "pipeline_status.json", {"status": "training", "pid": os.getpid(), "updated": now(),
                  "jobs": {role: {"pid": child.pid, "gpu": cfg[f"{role}_gpu"], "returncode": child.poll()} for role,child in children.items()}})
        time.sleep(15)
    codes = {role: child.returncode for role,child in children.items()}
    if any(code != 0 for code in codes.values()):
        save_json(HERE / "pipeline_status.json", {"status": "failed", "returncodes": codes, "updated": now()})
        raise RuntimeError(f"Training failures: {codes}; resume preserves completed runs")
    # Both validation selections are final before either test evaluation starts.
    save_json(HERE / "pipeline_status.json", {"status": "evaluating", "updated": now()})
    for role in ("teacher", "student"):
        with (logs / f"{role}_evaluation.log").open("a") as stream:
            subprocess.run([sys.executable, "-u", str(Path(__file__)), "--stage", "evaluate", "--role", role, "--device", "cuda:0"],
                           cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(cfg[f"{role}_gpu"])},
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    rows = []
    for role in ("teacher", "student"):
        values = json.loads((directory(cfg, role) / "test_metrics.json").read_text())
        rows.append({"role": role, **values})
    write_csv(HERE / "test_comparison.csv", rows)
    save_json(HERE / "pipeline_status.json", {"status": "completed", "updated": now(), "results": str(HERE / "test_comparison.csv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["prepare", "smoke", "train", "evaluate", "launch"])
    parser.add_argument("--role", choices=["teacher", "student"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        return
    cfg = config()
    assert json.loads((HERE / "code_version.json").read_text())["sha256"] == code_hash(), "Frozen code mismatch"
    if args.stage == "launch":
        launch(cfg)
    else:
        assert args.role is not None
        device = torch.device(args.device)
        if args.stage == "smoke":
            smoke(cfg, args.role, device)
        else:
            lock_path = f"/tmp/solar_kd_h60_{sha(HERE/'protocol.json')[:16]}_{args.role}.lock"
            with open(lock_path, "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.stage == "train":
                    train(cfg, args.role, device)
                else:
                    evaluate(cfg, args.role, device)


if __name__ == "__main__":
    main()
