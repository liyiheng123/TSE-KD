from __future__ import annotations

import h5py
import numpy as np
import torch

from solar_kd.data import (
    BlockShuffleSampler,
    SolarH5Dataset,
    build_loaders,
    build_validation_density_ratio,
)


def _config(path: str) -> dict:
    return {
        "seed": 42,
        "data": {
            "dataset_path": path,
            "batch_size": 4,
            "num_workers": 0,
            "block_shuffle_size": 3,
            "raw_images": True,
            "pin_memory": False,
            "train_drop_last": True,
        },
    }


def test_h5_uint8_loading_and_split_batch_policy(tiny_h5) -> None:
    bundle = build_loaders(_config(str(tiny_h5)))
    try:
        images, history, target = next(iter(bundle.train))
        assert images.dtype == torch.uint8
        assert images.shape == (4, 3, 3, 8, 8)
        assert history.shape == (4, 7)
        assert target.shape == (4, 6)
        assert len(bundle.train) == 2
        assert len(bundle.val) == 2
        assert len(bundle.test) == 2
        assert sum(batch[0].shape[0] for batch in bundle.val) == 5
        assert sum(batch[0].shape[0] for batch in bundle.test) == 6
    finally:
        bundle.close()


def test_newest_first_history_reverses_both_modalities(tiny_h5) -> None:
    with h5py.File(tiny_h5, "r") as handle:
        expected_images = np.asarray(handle["test"]["image_log"][0])[::-1]
        expected_history = np.asarray(handle["test"]["irradiance_log"][0])[::-1]
    dataset = SolarH5Dataset(tiny_h5, "test", history_order="newest_first")
    try:
        images, history, _ = dataset[0]
        np.testing.assert_array_equal(images.permute(0, 2, 3, 1).numpy(), expected_images)
        np.testing.assert_array_equal(history.numpy(), expected_history.astype(np.float32))
    finally:
        dataset.close()


def test_block_shuffle_covers_samples_and_changes_by_epoch(tiny_h5) -> None:
    dataset = SolarH5Dataset(tiny_h5, "train")
    try:
        sampler = BlockShuffleSampler(dataset, block_size=3, seed=42)
        first = list(iter(sampler))
        second = list(iter(sampler))
        assert sorted(first) == list(range(len(dataset)))
        assert sorted(second) == list(range(len(dataset)))
        assert first != second
        for order in (first, second):
            for offset in range(0, len(order), 3):
                block = order[offset : offset + 3]
                assert block == list(range(block[0], block[0] + len(block)))
    finally:
        dataset.close()


def test_validation_density_ratio_matches_runtime_binning(tiny_h5) -> None:
    train_latest = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0]
    validation_latest = [0.0, 1.0, 2.0, 3.0, 9.0]
    with h5py.File(tiny_h5, "r+") as handle:
        handle["train"]["irradiance_log"][:, -1] = train_latest
        handle["val"]["irradiance_log"][:, -1] = validation_latest

    config = _config(str(tiny_h5))
    config["training"] = {
        "distill": {
            "selection_density_bins": 2,
            "selection_max_weight": 10.0,
            "selection_density_smoothing": 0.1,
        }
    }
    weighter = build_validation_density_ratio(config)
    values = torch.tensor(validation_latest).unsqueeze(1)
    weights = weighter.batch_weights(values)

    assert weighter.boundaries.numel() == 1
    assert weights[-1] > weights[0]
    assert torch.isclose(weights.mean(), torch.tensor(1.0), atol=1e-6)
