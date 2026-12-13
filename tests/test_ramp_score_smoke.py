"""Standalone smoke test for the migrated RS metric.

Bypasses ``solar_kd.__init__`` to avoid a pre-existing Python 3.9
incompatibility in losses.py and verifies the ramp-score migration works
end-to-end on a synthetic GHI trajectory.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

PKG_ROOT = Path("/gpfs/work/int/yihengli22/solar_kd_clean/src/solar_kd")


def _install_package() -> None:
    """Create lightweight ``solar_kd`` / ``solar_kd.tools`` parent packages
    so that relative imports inside the migrated files resolve correctly.
    """
    solar_kd = types.ModuleType("solar_kd")
    solar_kd.__path__ = [str(PKG_ROOT)]
    sys.modules["solar_kd"] = solar_kd

    solar_kd_tools = types.ModuleType("solar_kd.tools")
    solar_kd_tools.__path__ = [str(PKG_ROOT / "tools")]
    sys.modules["solar_kd.tools"] = solar_kd_tools
    solar_kd.tools = solar_kd_tools


def _load(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    _install_package()
    swinging_door = _load(
        "solar_kd.tools.swinging_door", PKG_ROOT / "tools" / "swinging_door.py"
    )
    ramp_score = _load(
        "solar_kd.tools.ramp_score", PKG_ROOT / "tools" / "ramp_score.py"
    )
    metrics = _load("solar_kd.metrics", PKG_ROOT / "metrics.py")

    print("=" * 60)
    print("Ramp-Score migration smoke test")
    print("=" * 60)

    # 1) SwingingDoor basic functionality
    sd = swinging_door.SwingingDoor()
    series = [0.0, 50.0, 100.0, 130.0, 200.0, 250.0, 300.0, 280.0, 220.0, 150.0]
    sparse_vals, sparse_times = sd.compress_raw(series, kwh_sens=0.05)
    print(f"Sparse swing-door points: {len(sparse_vals)}")
    print(f"  values={sparse_vals}")
    print(f"  times ={sparse_times}")

    # 2) get_ramp_score
    raw = ramp_score.get_ramp_score(series, series, avg_mins=2, sens=5.0)
    print(f"RS(series, series) = {raw:.4f}   (must be 0)")

    # 3) calc_ramp_skill on synthetic GHI trajectory
    horizon_minutes = np.array([10, 20, 30, 40, 50, 60])
    target = np.array(
        [
            [0, 80, 200, 350, 500, 600],
            [0, 60, 150, 250, 380, 480],
            [10, 70, 180, 310, 440, 550],
        ],
        dtype=np.float64,
    )
    prediction = target + np.random.RandomState(0).normal(0, 15, target.shape)
    persistence = np.tile(target[:, :1], (1, target.shape[1]))
    metrics_dict = metrics.compute_forecast_metrics(
        prediction, target, persistence, horizon_minutes=horizon_minutes
    )
    print("\nOverall metrics:")
    for k, v in metrics_dict["overall"].items():
        print(f"  {k:>32s} = {v:.4f}")

    expected_rs_keys = {"ramp_score", "ramp_score_skill_percent"}
    assert expected_rs_keys.issubset(metrics_dict["overall"].keys()), (
        f"Missing RS keys; got {sorted(metrics_dict['overall'].keys())}"
    )
    print("\n[OK] RS metrics are present in compute_forecast_metrics output.")


if __name__ == "__main__":
    main()
