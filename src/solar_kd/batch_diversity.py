"""Change batch diversity without changing each epoch's training sample set."""

from __future__ import annotations

from typing import Any, Iterator

import torch
from torch.utils.data import Dataset

from .data import BlockShuffleSampler


class MatchedSampleShuffleSampler(BlockShuffleSampler):
    """Permute the samples consumed by the corresponding historical block epoch.

    With ``DataLoader(drop_last=True)``, the historical block order discards its
    last ``len(dataset) % batch_size`` indices. We preserve that exact tail, in
    the same order, and shuffle only the full-batch prefix. Consequently block
    and sample experiments consume the same examples and perform the same
    number of updates in every epoch, while their batch composition differs.

    Like ``BlockShuffleSampler``, one iteration advances ``epoch`` by one.
    Both shuffles use local generators; the extra sample permutation is seeded
    with ``seed + epoch * 1009`` and does not consume global RNG state.
    """

    def __init__(
        self,
        data_source: Dataset[Any],
        batch_size: int,
        block_size: int = 512,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        super().__init__(data_source, block_size=block_size, seed=seed)
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[int]:
        epoch = self.epoch
        historical_order = list(super().__iter__())
        consumed = len(historical_order) // self.batch_size * self.batch_size
        generator = torch.Generator().manual_seed(self.seed + epoch * 1009)
        permutation = torch.randperm(consumed, generator=generator).tolist()
        yield from (historical_order[index] for index in permutation)
        yield from historical_order[consumed:]


def make_batch_diversity_sampler(
    data_source: Dataset[Any],
    *,
    mode: str,
    batch_size: int,
    block_size: int = 512,
    seed: int = 42,
) -> BlockShuffleSampler:
    """Build the unchanged block control or its matched sample-shuffle variant."""
    if mode not in {"block", "sample"}:
        raise ValueError(f"Unknown batch order mode {mode!r}; expected 'block' or 'sample'")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if mode == "block":
        return BlockShuffleSampler(data_source, block_size=block_size, seed=seed)
    return MatchedSampleShuffleSampler(
        data_source, batch_size=batch_size, block_size=block_size, seed=seed
    )
