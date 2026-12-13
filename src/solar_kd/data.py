"""Explicit HDF5 datasets and loaders for solar forecasting."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


SPLITS = ("train", "val", "test")
REQUIRED_DATASETS = ("image_log", "irradiance_log", "irradiance_pred")


class SolarH5Dataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """A split in the shared HDF5 file, opened lazily once per worker."""

    def __init__(
        self, path: str | Path, split: str, *, raw_images: bool = True,
        history_order: str = "oldest_first",
    ):
        self.path = Path(path).expanduser().resolve()
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if not self.path.is_file():
            raise FileNotFoundError(f"solar HDF5 dataset not found: {self.path}")
        self.split = split
        self.raw_images = raw_images
        if history_order not in ("oldest_first", "newest_first"):
            raise ValueError("history_order must be oldest_first or newest_first")
        self.history_order = history_order
        self._handle: h5py.File | None = None

        # Validate the schema and derive the length without keeping a process-
        # unsafe HDF5 handle alive across DataLoader worker creation.
        try:
            with h5py.File(self.path, "r", swmr=True) as handle:
                if split not in handle:
                    raise KeyError(f"HDF5 split {split!r} not found in {self.path}")
                group = handle[split]
                missing = [name for name in REQUIRED_DATASETS if name not in group]
                if missing:
                    raise KeyError(
                        f"HDF5 split {split!r} is missing datasets: {', '.join(missing)}"
                    )
                lengths = {name: len(group[name]) for name in REQUIRED_DATASETS}
        except OSError as error:
            raise OSError(f"cannot open solar HDF5 dataset {self.path}: {error}") from error
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"inconsistent sample counts in HDF5 split {split!r}: {lengths}"
            )
        self._length = next(iter(lengths.values()))

    def __len__(self) -> int:
        return self._length

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.path, "r", swmr=True)
        return self._handle

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)

        group = self._file()[self.split]
        images = np.asarray(group["image_log"][index])
        irradiance = np.asarray(group["irradiance_log"][index], dtype=np.float32)
        target = np.asarray(group["irradiance_pred"][index], dtype=np.float32)
        if self.history_order == "newest_first":
            # Models use the final history value as the current observation.
            images = images[::-1]
            irradiance = irradiance[::-1]

        if images.ndim != 4:
            raise ValueError(
                "each image_log sample must have shape [history,H,W,C] or "
                f"[history,C,H,W], got {images.shape}"
            )
        if images.shape[-1] in (1, 3):
            images = np.transpose(images, (0, 3, 1, 2))
        elif images.shape[1] not in (1, 3):
            raise ValueError(f"cannot determine image channel axis from shape {images.shape}")

        if self.raw_images:
            images = np.ascontiguousarray(images, dtype=np.uint8)
            image_tensor = torch.from_numpy(images)
        else:
            images = np.ascontiguousarray(images, dtype=np.float32)
            image_tensor = torch.from_numpy(images).mul_(1.0 / 255.0)
        return (
            image_tensor,
            torch.from_numpy(np.ascontiguousarray(irradiance)),
            torch.from_numpy(np.ascontiguousarray(target)),
        )

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BlockShuffleSampler(Sampler[int]):
    """Shuffle contiguous blocks while retaining sequential reads within blocks."""

    def __init__(self, data_source: Dataset[Any], block_size: int = 512, seed: int = 42):
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.data_source = data_source
        self.block_size = block_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        starts = list(range(0, len(self.data_source), self.block_size))
        order = torch.randperm(len(starts), generator=generator).tolist()
        self.epoch += 1
        for block_index in order:
            start = starts[block_index]
            yield from range(start, min(start + self.block_size, len(self.data_source)))

    def __len__(self) -> int:
        return len(self.data_source)


@dataclass
class LoaderBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    datasets: dict[str, SolarH5Dataset]

    def close(self) -> None:
        for dataset in self.datasets.values():
            dataset.close()


@dataclass(frozen=True)
class IrradianceDensityRatio:
    """Train-to-validation density ratios based on the latest input irradiance."""

    boundaries: torch.Tensor
    ratios: torch.Tensor

    def batch_weights(self, irradiance: torch.Tensor) -> torch.Tensor:
        if irradiance.ndim < 2 or irradiance.size(-1) == 0:
            raise ValueError(
                "irradiance must contain a non-empty history dimension"
            )
        latest = irradiance.reshape(irradiance.size(0), -1)[:, -1]
        boundaries = self.boundaries.to(device=latest.device, dtype=latest.dtype)
        ratios = self.ratios.to(device=latest.device, dtype=latest.dtype)
        bins = torch.bucketize(latest.contiguous(), boundaries)
        return ratios[bins]


def build_validation_density_ratio(config: dict[str, Any]) -> IrradianceDensityRatio:
    """Estimate clipped covariate-shift weights without using test information."""

    settings = config["training"]["distill"]
    num_bins = int(settings.get("selection_density_bins", 10))
    max_weight = float(settings.get("selection_max_weight", 3.0))
    smoothing = float(settings.get("selection_density_smoothing", 1.0))
    path = Path(os.environ.get("SOLAR_KD_DATASET_MIRROR", config["data"]["dataset_path"]))
    latest_index = 0 if config["data"].get("history_order") == "newest_first" else -1
    with h5py.File(path, "r", swmr=True) as handle:
        train_latest = np.asarray(
            handle["train"]["irradiance_log"][:, latest_index], dtype=np.float64
        )
        validation_latest = np.asarray(
            handle["val"]["irradiance_log"][:, latest_index], dtype=np.float64
        )
    if train_latest.size == 0 or validation_latest.size == 0:
        raise ValueError("train and validation irradiance histories must be non-empty")
    if not np.isfinite(train_latest).all() or not np.isfinite(validation_latest).all():
        raise ValueError("irradiance histories contain non-finite values")

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
    boundaries = np.unique(np.quantile(train_latest, quantiles))
    train_bins = np.searchsorted(boundaries, train_latest, side="left")
    validation_bins = np.searchsorted(boundaries, validation_latest, side="left")
    bin_count = boundaries.size + 1
    train_counts = np.bincount(train_bins, minlength=bin_count).astype(np.float64)
    validation_counts = np.bincount(
        validation_bins, minlength=bin_count
    ).astype(np.float64)
    train_density = (train_counts + smoothing) / (
        train_counts.sum() + smoothing * train_counts.size
    )
    validation_density = (validation_counts + smoothing) / (
        validation_counts.sum() + smoothing * validation_counts.size
    )
    ratios = np.minimum(train_density / validation_density, max_weight)
    empirical_validation_density = validation_counts / validation_counts.sum()
    normalization = float(np.dot(empirical_validation_density, ratios))
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("cannot normalize validation density-ratio weights")
    ratios /= normalization
    return IrradianceDensityRatio(
        boundaries=torch.tensor(boundaries, dtype=torch.float32),
        ratios=torch.tensor(ratios, dtype=torch.float32),
    )


def build_loader(config: dict[str, Any], split: str) -> DataLoader:
    """Build one loader only when explicitly requested by a command."""
    data = config["data"]
    dataset = SolarH5Dataset(
        os.environ.get("SOLAR_KD_DATASET_MIRROR", data["dataset_path"]), split,
        raw_images=bool(data.get("raw_images", True)),
        history_order=data.get("history_order", "oldest_first"),
    )
    sampler = None
    if split == "train":
        sampler = BlockShuffleSampler(
            dataset,
            block_size=int(data["block_shuffle_size"]),
            seed=int(config.get("seed", 42)),
        )
    workers = int(data["num_workers"])
    kwargs: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(data["batch_size"]),
        "shuffle": False,
        "sampler": sampler,
        "num_workers": workers,
        "drop_last": bool(data.get("train_drop_last", True)) if split == "train" else False,
        "pin_memory": bool(data.get("pin_memory", True)),
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = 1
    return DataLoader(**kwargs)


def build_loaders(config: dict[str, Any]) -> LoaderBundle:
    loaders = {split: build_loader(config, split) for split in SPLITS}
    return LoaderBundle(
        train=loaders["train"],
        val=loaders["val"],
        test=loaders["test"],
        datasets={split: loaders[split].dataset for split in SPLITS},
    )
