"""Forecast metrics and evaluation artifact writers."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .tools.ramp_score import calc_ramp_skill, get_ramp_score


def _metric_block(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = prediction - target
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    target_mean = float(np.mean(np.abs(target)))
    nrmse = float(100.0 * rmse / target_mean) if target_mean > 0.0 else float("nan")
    return {"mae": mae, "rmse": rmse, "nrmse_percent": nrmse}


def compute_forecast_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    *,
    horizon_minutes: int | Sequence[int] = 10,
) -> dict[str, Any]:
    """Compute overall, per-horizon, persistence, skill and ramp metrics."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    persistence = np.asarray(persistence, dtype=np.float64)
    if prediction.ndim != 2 or target.shape != prediction.shape:
        raise ValueError(
            f"prediction and target must share [samples,horizons], got "
            f"{prediction.shape} and {target.shape}"
        )
    if persistence.ndim == 1:
        persistence = np.repeat(persistence[:, None], prediction.shape[1], axis=1)
    if persistence.shape != prediction.shape:
        raise ValueError(
            f"persistence must broadcast to prediction shape, got {persistence.shape}"
        )
    if isinstance(horizon_minutes, int):
        horizon_labels = [
            (index + 1) * horizon_minutes for index in range(prediction.shape[1])
        ]
    else:
        horizon_labels = list(horizon_minutes)
        if len(horizon_labels) != prediction.shape[1]:
            raise ValueError(
                "horizon_minutes must have one entry per prediction horizon"
            )

    overall = _metric_block(prediction, target)
    persistence_metrics = _metric_block(persistence, target)
    persistence_rmse = persistence_metrics["rmse"]
    overall["forecast_skill_percent"] = (
        float(100.0 * (1.0 - overall["rmse"] / persistence_rmse))
        if persistence_rmse > 0.0
        else float("nan")
    )
    if prediction.shape[1] > 1:
        overall["ramp_rmse"] = float(
            np.sqrt(
                np.mean(
                    np.square(
                        np.diff(prediction, axis=1) - np.diff(target, axis=1)
                    )
                )
            )
        )
    else:
        overall["ramp_rmse"] = 0.0

    # ── Trajectory-similarity Ramp Score (RS) ─────────────────────────────────
    # Each row of the [samples, horizons] matrix is treated as a short GHI
    # trajectory whose steps are spaced `horizon_minutes` minutes apart.  We
    # average the row-wise ramp scores to obtain a single RS per dataset, plus
    # the relative improvement over the persistence baseline.
    try:
        if prediction.shape[1] >= 2:
            if isinstance(horizon_minutes, int):
                time_grid = np.array(
                    [(index + 1) * int(horizon_minutes) for index in range(prediction.shape[1])],
                    dtype=np.float64,
                )
            else:
                time_grid = np.asarray(list(horizon_minutes), dtype=np.float64)
            step_minutes = (
                int(horizon_minutes)
                if isinstance(horizon_minutes, int)
                else int(horizon_minutes[1] - horizon_minutes[0])
                if len(horizon_minutes) > 1
                else 10
            )
            rs_values: list[float] = []
            skill_values: list[float] = []
            for row_pred, row_target, row_persist in zip(
                prediction, target, persistence
            ):
                rs_m, skill_m = calc_ramp_skill(
                    reference_y=np.asarray(row_target, dtype=np.float64),
                    model_y=np.asarray(row_pred, dtype=np.float64),
                    avg_mins=max(1, step_minutes),
                    sens=0.05,
                    time_grid=time_grid,
                )
                rs_values.append(rs_m)
                skill_values.append(skill_m)
            overall["ramp_score"] = float(np.mean(rs_values))
            overall["ramp_score_skill_percent"] = float(np.mean(skill_values))
        else:
            overall["ramp_score"] = 0.0
            overall["ramp_score_skill_percent"] = 0.0
    except Exception:
        # Never let ramp-score computation break the evaluation pipeline.
        overall["ramp_score"] = float("nan")
        overall["ramp_score_skill_percent"] = float("nan")

    per_horizon = []
    for index in range(prediction.shape[1]):
        values = _metric_block(prediction[:, index], target[:, index])
        baseline = _metric_block(persistence[:, index], target[:, index])
        values.update(
            {
                "horizon_index": index + 1,
                "horizon_minutes": horizon_labels[index],
                "persistence_rmse": baseline["rmse"],
                "forecast_skill_percent": (
                    float(100.0 * (1.0 - values["rmse"] / baseline["rmse"]))
                    if baseline["rmse"] > 0.0
                    else float("nan")
                ),
            }
        )
        per_horizon.append(values)
    return {
        "samples": int(prediction.shape[0]),
        "horizons": int(prediction.shape[1]),
        "overall": overall,
        "persistence": persistence_metrics,
        "per_horizon": per_horizon,
    }


def write_test_predictions_csv(
    path: Path,
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    target_indices: Sequence[int] | None = None,
    max_samples: int | None = None,
) -> None:
    """Write the 10-minute h1 column pair in base_kd sample order."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.ndim != 2 or prediction.shape != target.shape:
        raise ValueError("prediction and target must share [samples,horizons]")
    indices = list(target_indices) if target_indices is not None else list(range(prediction.shape[1]))
    if len(indices) != prediction.shape[1] or 0 not in indices:
        raise ValueError("target_indices must include the 10-minute target at index 0")
    column = indices.index(0)
    if max_samples is not None and not 0 <= max_samples <= len(prediction):
        raise ValueError("max_samples must be between 0 and the sample count")
    count = len(prediction) if max_samples is None else max_samples
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Targets", "Predictions"])
        writer.writerows(
            (float(actual), float(forecast))
            for actual, forecast in zip(target[:count, column], prediction[:count, column])
        )
        temporary = Path(handle.name)
    temporary.replace(path)


def write_evaluation_artifacts(
    stage_dir: Path,
    prediction: np.ndarray,
    target: np.ndarray,
    persistence: np.ndarray,
    metrics: dict[str, Any],
    *,
    target_indices: Sequence[int] | None = None,
) -> None:
    """Write full-array metrics/NPZ plus a base_kd-style 10-minute CSV."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = stage_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    with (stage_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=True)
        handle.write("\n")
    np.savez_compressed(
        prediction_dir / "test_predictions.npz",
        prediction=prediction,
        target=target,
        persistence=persistence,
    )
    write_test_predictions_csv(
        prediction_dir / "test_predictions.csv",
        prediction,
        target,
        target_indices=target_indices,
    )
