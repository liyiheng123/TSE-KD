"""Standalone tests for the migrated RS metric (no pytest dependency)."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

# Make the package importable without going through the package __init__
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solar_kd.metrics import compute_forecast_metrics  # noqa: E402
from solar_kd.tools.ramp_score import (  # noqa: E402
    SwingingDoor,
    calc_ramp_skill,
    get_ramp_score,
)


def test_swinging_door_self_compression_is_stable() -> None:
    sd = SwingingDoor()
    series = [float(i) for i in range(20)]
    vals_a, times_a = sd.compress_raw(series, kwh_sens=0.05)
    vals_b, times_b = sd.compress_raw(series, kwh_sens=0.05)
    assert vals_a == vals_b
    assert times_a == times_b
    assert len(vals_a) <= len(series)


def test_swinging_door_handles_constant_series() -> None:
    sd = SwingingDoor()
    series = [5.0] * 10
    vals, times = sd.compress_raw(series, kwh_sens=0.05)
    assert len(vals) <= 3
    assert all(v == 5.0 for v in vals)


def test_get_ramp_score_zero_for_identical_series() -> None:
    series = [float(i) for i in range(20)]
    rs = get_ramp_score(series, series, avg_mins=2, sens=5.0)
    assert abs(rs) < 1e-6


def test_get_ramp_score_grows_with_error() -> None:
    base = [float(i) for i in range(20)]
    small = [v + 1.0 for v in base]
    large = [v + 10.0 for v in base]
    rs_small = get_ramp_score(base, small, avg_mins=2, sens=5.0)
    rs_large = get_ramp_score(base, large, avg_mins=2, sens=5.0)
    assert rs_small < rs_large


def test_calc_ramp_skill_perfect_prediction() -> None:
    ref = np.linspace(0, 100, 10)
    rs, skill = calc_ramp_skill(ref, ref.copy(), avg_mins=60, sens=0.05)
    assert abs(rs) < 1e-6
    assert skill >= 0.0


def test_calc_ramp_skill_short_horizons_uses_dense_grid() -> None:
    time_grid = np.array([10.0, 30.0, 60.0])
    ref = np.array([0.0, 50.0, 100.0])
    pred = np.array([0.0, 40.0, 95.0])
    rs_model, skill_model = calc_ramp_skill(ref, pred, avg_mins=10, time_grid=time_grid)
    assert rs_model > 0.0
    assert -200.0 <= skill_model <= 200.0


def test_compute_forecast_metrics_includes_rs() -> None:
    rng = np.random.RandomState(42)
    target = rng.uniform(0, 500, size=(16, 6))
    prediction = target + rng.normal(0, 10, target.shape)
    persistence = np.tile(target[:, :1], (1, target.shape[1]))
    metrics = compute_forecast_metrics(
        prediction, target, persistence, horizon_minutes=10
    )
    overall = metrics["overall"]
    assert "ramp_score" in overall
    assert "ramp_score_skill_percent" in overall
    assert overall["ramp_score"] >= 0.0
    assert -200.0 <= overall["ramp_score_skill_percent"] <= 200.0


def test_compute_forecast_metrics_single_horizon_handles_rs_safely() -> None:
    target = np.array([[1.0], [2.0], [3.0]])
    prediction = target + 0.1
    persistence = target.copy()
    metrics = compute_forecast_metrics(
        prediction, target, persistence, horizon_minutes=10
    )
    assert metrics["overall"]["ramp_score"] == 0.0
    assert metrics["overall"]["ramp_score_skill_percent"] == 0.0


TESTS = [
    test_swinging_door_self_compression_is_stable,
    test_swinging_door_handles_constant_series,
    test_get_ramp_score_zero_for_identical_series,
    test_get_ramp_score_grows_with_error,
    test_calc_ramp_skill_perfect_prediction,
    test_calc_ramp_skill_short_horizons_uses_dense_grid,
    test_compute_forecast_metrics_includes_rs,
    test_compute_forecast_metrics_single_horizon_handles_rs_safely,
]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except Exception:
            failed += 1
            print(f"  FAIL  {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} tests passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
