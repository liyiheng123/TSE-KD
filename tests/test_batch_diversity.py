from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from solar_kd.batch_diversity import (
    MatchedSampleShuffleSampler,
    make_batch_diversity_sampler,
)
from solar_kd.data import BlockShuffleSampler


def test_block_mode_is_the_historical_sampler_exactly() -> None:
    dataset = list(range(103))
    control = make_batch_diversity_sampler(
        dataset, mode="block", batch_size=16, block_size=17, seed=2026
    )
    historical = BlockShuffleSampler(dataset, block_size=17, seed=2026)
    assert type(control) is BlockShuffleSampler
    for epoch in range(4):
        assert control.epoch == historical.epoch == epoch
        assert list(control) == list(historical)


@pytest.mark.parametrize("size,batch_size", [(103, 16), (96, 16), (7, 16), (0, 16)])
def test_sample_order_preserves_coverage_and_exact_drop_last_membership(
    size: int, batch_size: int
) -> None:
    dataset = list(range(size))
    historical = BlockShuffleSampler(dataset, block_size=17, seed=2026)
    shuffled = make_batch_diversity_sampler(
        dataset, mode="sample", batch_size=batch_size, block_size=17, seed=2026
    )
    consumed = size // batch_size * batch_size
    for epoch in range(4):
        block_order, sample_order = list(historical), list(shuffled)
        assert len(shuffled) == size
        assert shuffled.epoch == historical.epoch == epoch + 1
        assert sorted(sample_order) == list(range(size))
        assert len(set(sample_order)) == size
        assert set(sample_order[:consumed]) == set(block_order[:consumed])
        assert sample_order[consumed:] == block_order[consumed:]
        if consumed:
            assert sample_order[:consumed] != block_order[:consumed]


def test_sample_order_repeatability_epoch_changes_and_documented_seed() -> None:
    dataset = list(range(103))
    first = MatchedSampleShuffleSampler(dataset, batch_size=16, block_size=17, seed=2026)
    second = MatchedSampleShuffleSampler(dataset, batch_size=16, block_size=17, seed=2026)
    historical = BlockShuffleSampler(dataset, block_size=17, seed=2026)
    previous = None
    for epoch in range(4):
        actual = list(first)
        assert actual == list(second)
        assert actual != previous
        block_order = list(historical)
        generator = torch.Generator().manual_seed(2026 + epoch * 1009)
        permutation = torch.randperm(96, generator=generator).tolist()
        assert actual == [block_order[index] for index in permutation] + block_order[96:]
        previous = actual


@pytest.mark.parametrize("mode", ["block", "sample"])
def test_sampler_construction_and_iteration_do_not_consume_global_rng(mode: str) -> None:
    torch_before = torch.get_rng_state().clone()
    numpy_before = np.random.get_state()
    python_before = random.getstate()
    sampler = make_batch_diversity_sampler(
        list(range(103)), mode=mode, batch_size=16, block_size=17, seed=2026
    )
    list(sampler)
    list(sampler)
    assert torch.equal(torch.get_rng_state(), torch_before)
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert random.getstate() == python_before


def test_dataloader_consumes_same_samples_and_update_count_in_both_modes() -> None:
    dataset = list(range(103))
    loaders = {
        mode: DataLoader(
            dataset,
            batch_size=16,
            drop_last=True,
            num_workers=0,
            sampler=make_batch_diversity_sampler(
                dataset, mode=mode, batch_size=16, block_size=17, seed=2026
            ),
        )
        for mode in ("block", "sample")
    }
    for _ in range(3):
        batches = {mode: list(loader) for mode, loader in loaders.items()}
        assert len(batches["block"]) == len(batches["sample"]) == 6
        assert torch.equal(
            torch.cat(batches["block"]).sort().values,
            torch.cat(batches["sample"]).sort().values,
        )
        assert not torch.equal(batches["block"][0], batches["sample"][0])


@pytest.mark.parametrize("mode", ["unknown", "", "SAMPLE"])
def test_unknown_mode_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="Unknown batch order mode"):
        make_batch_diversity_sampler([], mode=mode, batch_size=16)


@pytest.mark.parametrize("mode", ["block", "sample"])
def test_nonpositive_batch_size_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="batch_size must be positive"):
        make_batch_diversity_sampler([], mode=mode, batch_size=0)
