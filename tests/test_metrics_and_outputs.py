from __future__ import annotations

import csv
import json

import numpy as np

from solar_kd.metrics import compute_forecast_metrics, write_evaluation_artifacts
from solar_kd.outputs import build_layout


def test_metrics_and_output_layout(tmp_path) -> None:
    prediction = np.array([[2.0, 3.0], [3.0, 5.0]], dtype=np.float32)
    target = np.array([[1.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    persistence = np.array([2.0, 2.0], dtype=np.float32)
    metrics = compute_forecast_metrics(
        prediction, target, persistence, horizon_minutes=[10, 30]
    )
    assert metrics["samples"] == 2
    assert [item["horizon_minutes"] for item in metrics["per_horizon"]] == [10, 30]

    config = {"output": {"root": str(tmp_path)}, "experiment": "experiment"}
    layout = build_layout(config, "run")
    layout.initialize_metadata(config, "teacher", ["test"])
    write_evaluation_artifacts(
        layout.stage_dir("teacher"), prediction, target, np.repeat(persistence[:, None], 2, axis=1), metrics,
        target_indices=[0, 2],
    )
    assert layout.resolved_config_path.is_file()
    assert layout.manifest_path.is_file()
    assert (layout.stage_dir("teacher") / "metrics.json").is_file()
    assert (layout.stage_dir("teacher") / "predictions" / "test_predictions.npz").is_file()
    with (layout.stage_dir("teacher") / "predictions" / "test_predictions.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [
        ["Targets", "Predictions"],
        ["1.0", "2.0"],
        ["4.0", "3.0"],
    ]
    with (layout.stage_dir("teacher") / "metrics.json").open() as handle:
        assert json.load(handle)["samples"] == 2
