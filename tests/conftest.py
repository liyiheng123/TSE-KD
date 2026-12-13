from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))


@pytest.fixture
def tiny_h5(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.hdf5"
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as handle:
        for split, size in (("train", 9), ("val", 5), ("test", 6)):
            group = handle.create_group(split)
            group.create_dataset(
                "image_log",
                data=rng.integers(0, 256, (size, 3, 8, 8, 3), dtype=np.uint8),
            )
            group.create_dataset(
                "irradiance_log",
                data=rng.normal(size=(size, 7)).astype(np.float32),
            )
            group.create_dataset(
                "irradiance_pred",
                data=rng.normal(size=(size, 6)).astype(np.float32),
            )
    return path
