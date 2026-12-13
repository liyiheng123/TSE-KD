from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import solar_kd.engine as engine
from solar_kd.data import LoaderBundle
from solar_kd.engine import (
    _optimizer,
    _save_checkpoint,
    _scheduler,
    checkpoint_model_config,
    load_checkpoint,
)
from solar_kd.outputs import RunLayout


class _TinyTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image_encoder = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 1)


class _TinyForecastTeacher(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.image_encoder = torch.nn.Linear(1, 1)
        self.head = torch.nn.Linear(3, 3)

    def forward(self, images, irradiance):
        prediction = self.head(irradiance)
        return prediction, {
            "expert_predictions": prediction.unsqueeze(-1).expand(-1, -1, 3)
        }


def test_teacher_optimizer_uses_differential_learning_rates() -> None:
    model = _TinyTeacher()
    config = {
        "training": {
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 2e-4,
                "backbone_learning_rate": 1e-5,
                "weight_decay": 1e-4,
            },
            "scheduler": {
                "name": "WarmupCosineAnnealingLR",
                "warmup_epochs": 2,
                "warmup_start_factor": 0.1,
                "eta_min": 1e-6,
            },
        }
    }
    optimizer = _optimizer(model, config, role="teacher")
    scheduler = _scheduler(optimizer, config, total_epochs=10)
    assert [group["name"] for group in optimizer.param_groups] == [
        "backbone",
        "heads",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [1e-6, 2e-5]
    )
    assert isinstance(scheduler, torch.optim.lr_scheduler.SequentialLR)


def test_student_optimizer_uses_smaller_backbone_learning_rate() -> None:
    model = _TinyTeacher()
    config = {
        "training": {
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 2e-4,
                "student_backbone_learning_rate": 1e-5,
                "weight_decay": 1e-4,
            }
        }
    }
    optimizer = _optimizer(model, config, role="student-supervised")
    assert [group["name"] for group in optimizer.param_groups] == [
        "backbone",
        "heads",
    ]
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [1e-5, 2e-4]
    )


def test_checkpoint_restores_optimizer_scheduler_and_model_config(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    config = {
        "models": {
            "teacher": {"num_outputs": 3, "residual_prediction": True},
            "student": {"num_outputs": 3},
        }
    }
    inputs = torch.ones(2, 2)
    model(inputs).sum().backward()
    optimizer.step()
    scheduler.step()
    expected_weight = model.weight.detach().clone()

    path = tmp_path / "last.pt"
    _save_checkpoint(
        path,
        model,
        role="teacher",
        epoch=7,
        validation_loss=2.0,
        best_validation_loss=1.5,
        epochs_without_improvement=2,
        config=config,
        optimizer=optimizer,
        scheduler=scheduler,
    )

    with torch.no_grad():
        model.weight.zero_()
    restored_optimizer = torch.optim.AdamW(model.parameters(), lr=0.2)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(
        restored_optimizer, step_size=1
    )
    metadata = load_checkpoint(
        model,
        path,
        torch.device("cpu"),
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
    )

    assert torch.equal(model.weight, expected_weight)
    assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert restored_scheduler.last_epoch == scheduler.last_epoch
    assert metadata["epoch"] == 7
    assert metadata["best_validation_loss"] == 1.5
    assert checkpoint_model_config(path) == config["models"]["teacher"]


@pytest.mark.parametrize("defer_test", [False, True])
def test_supervised_training_writes_best_and_resumable_last_checkpoint(
    tmp_path, monkeypatch, defer_test
) -> None:
    images = torch.rand(6, 3, 3, 4, 4)
    irradiance = torch.rand(6, 3)
    target = torch.rand(6, 6)
    loader = DataLoader(TensorDataset(images, irradiance, target), batch_size=2)
    loaders = LoaderBundle(
        train=loader,
        val=loader,
        test=loader,
        datasets={},
    )
    monkeypatch.setattr(
        engine, "build_model", lambda config, role: _TinyForecastTeacher()
    )
    monkeypatch.setattr(engine, "build_loaders", lambda config: loaders)
    config = {
        "seed": 1,
        "data": {"target_indices": [0, 2, 5]},
        "models": {
            "teacher": {"num_outputs": 3},
            "student": {"num_outputs": 3},
        },
        "training": {
            "device": "cpu",
            "gpus": 1,
            "use_bf16": False,
            "gradient_clip_norm": 1.0,
            "optimizer": {
                "name": "AdamW",
                "learning_rate": 2e-3,
                "backbone_learning_rate": 1e-3,
                "weight_decay": 1e-4,
            },
            "scheduler": {
                "name": "WarmupCosineAnnealingLR",
                "warmup_epochs": 1,
                "warmup_start_factor": 0.1,
            },
            "supervised_loss": {"name": "HuberLoss", "delta": 1.0},
            "horizon_weighting": {
                "name": "homoscedastic_uncertainty",
                "initial_log_variance": [0.0, 0.0, 0.0],
            },
            "teacher": {
                "epochs": 2,
                "freeze_backbone_epochs": 1,
                "early_stopping_patience": 0,
            },
        },
        "evaluation": {"horizon_minutes": [10, 30, 60]},
    }
    if defer_test:
        config["evaluation"]["evaluate_test_after_training"] = False
        config["training"]["teacher"]["selection_metric"] = "ground_truth_rmse"
        def reject_test_evaluation(*args, **kwargs):
            raise AssertionError("Deferred run must not evaluate test")
        monkeypatch.setattr(engine, "evaluate_model", reject_test_evaluation)
    layout = RunLayout(tmp_path, "smoke", "run")
    layout.create("teacher")

    result = engine.train_supervised(config, layout, "teacher")

    assert layout.checkpoint_path("teacher").is_file()
    assert layout.last_checkpoint_path("teacher").is_file()
    assert result["last_checkpoint"] == str(layout.last_checkpoint_path("teacher"))
    _, payload = engine._load_checkpoint_payload(
        layout.last_checkpoint_path("teacher"), "cpu"
    )
    assert payload["epoch"] == 2
    assert "optimizer_state_dict" in payload
    assert "scheduler_state_dict" in payload
    assert result["test_evaluation_deferred"] is defer_test
    if defer_test:
        assert result["metrics"] == {}
        assert result["selection_metric"] == "ground_truth_rmse"
        rows = engine._read_history(layout.stage_dir("teacher") / "history.csv")
        expected = min(float(row["val_ground_truth_rmse"]) for row in rows)
        assert result["best_validation_loss"] == pytest.approx(expected)
