# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real PyTorch workers and Accelerate lookahead without camera I/O."""

from threading import Event
from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import BatchSamplerShard, DataLoaderShard, SeedableRandomSampler
from alpamayo2edge_sft.dataset import PhysicalAIDataset
from alpamayo2edge_sft.epoch_prefetch import enable_epoch_prefetch
from torch.utils.data import BatchSampler


class _Clips(PhysicalAIDataset):
    def __init__(self):
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.data_seed = 42
        self.num_history_steps = 20
        self.num_future_steps = 64
        self.time_step_us = 100_000
        self.frame_offsets_us = [-1_000_000, 0]
        self.front_frame_offsets_us = [-2_000_000, 0]

    def __len__(self):
        return 39  # the last rank needs padding

    def __getitem__(self, index):
        return torch.tensor([index, int(self._epoch), self._random_t0_us(index)])


def _make_loader(rank, persistent=False):
    data = _Clips()
    sampler = SeedableRandomSampler(data, data_seed=42)
    shard = BatchSamplerShard(
        BatchSampler(sampler, batch_size=2, drop_last=False), num_processes=2, process_index=rank
    )
    return DataLoaderShard(data, batch_sampler=shard, num_workers=2, persistent_workers=persistent)


def _train(rank, prefetch, async_handoff=False):
    loader = _make_loader(rank)
    args = SimpleNamespace(
        cross_epoch_prefetch_batches=3,
        num_train_epochs=3,
        max_steps=-1,
        async_epoch_handoff=async_handoff,
    )
    if prefetch:
        enable_epoch_prefetch(loader, args, loader.dataset)
    draws, samples = [], []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42 + rank)
        for epoch in range(3):
            loader.dataset.set_epoch(epoch)
            loader.set_epoch(epoch)
            batches = []
            for batch in loader:
                assert int(loader.dataset._epoch) == epoch
                batches.append(batch)
                draws.append(torch.rand(3))
            assert len(batches) == len(loader) == 10
            if prefetch:
                assert (loader.base_dataloader._pending is not None) == (epoch < 2)
            rows = torch.cat(batches)
            assert (rows[:, 1] == epoch).all()
            samples.append(rows)
    return torch.stack(samples), torch.stack(draws)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("async_handoff", [False, True])
def test_prefetch_preserves_shard_keyframes_and_training_rng(rank, async_handoff):
    original, draws = _train(rank, False)
    prefetched, new_draws = _train(rank, True, async_handoff)
    assert torch.equal(original, prefetched)
    assert torch.equal(draws, new_draws)
    assert not torch.equal(original[0], original[1])


def test_async_tail_is_available_during_retirement_and_errors_propagate(monkeypatch):
    loader = _make_loader(0)
    args = SimpleNamespace(
        cross_epoch_prefetch_batches=3, num_train_epochs=3, max_steps=-1, async_epoch_handoff=True
    )
    enable_epoch_prefetch(loader, args, loader.dataset)
    base = loader.base_dataloader
    started, release = Event(), Event()
    finish = base._finish_epoch

    def retire(source):
        started.set()
        assert release.wait(20)
        finish(source)
        raise RuntimeError("worker handoff failed")

    monkeypatch.setattr(base, "_finish_epoch", retire)
    try:
        assert len(list(base)) == len(base)
        assert started.wait(5)
    finally:
        release.set()
    loader.dataset.set_epoch(1)
    with pytest.raises(RuntimeError, match="worker handoff failed"):
        next(iter(base))
    assert base._pending is None


def test_async_early_stop_releases_pending_iterator_and_allows_restart():
    loader = _make_loader(1)
    args = SimpleNamespace(
        cross_epoch_prefetch_batches=3, num_train_epochs=3, max_steps=-1, async_epoch_handoff=True
    )
    enable_epoch_prefetch(loader, args, loader.dataset)
    base = loader.base_dataloader
    iterator = iter(base)
    for _ in range(len(base) - base.tail_batches + 1):
        next(iterator)
    assert base._pending is not None
    iterator.close()
    assert base._pending is None
    base.close()  # idempotent, even after explicit iterator shutdown
    loader.dataset.set_epoch(2)
    loader.set_epoch(2)
    assert (torch.cat(list(loader))[:, 1] == 2).all()
    assert base._pending is None


def test_async_requires_prefetch():
    from alpamayo2edge_sft.trainer import TrainingArguments

    with pytest.raises(ValueError, match="requires cross_epoch_prefetch_batches"):
        TrainingArguments(async_epoch_handoff=True, cross_epoch_prefetch_batches=0)


def test_future_epoch_is_independent_of_parent():
    data = _Clips()
    future = data.for_epoch(1)
    t0 = future._random_t0_us(0)
    assert int(data._epoch) == 0
    data.set_epoch(2)
    assert int(future._epoch) == 1
    assert future._random_t0_us(0) == t0


@pytest.mark.parametrize("persistent,tail", [(True, 2), (False, 10)])
def test_invalid_prefetch_configuration(persistent, tail):
    loader = _make_loader(0, persistent)
    args = SimpleNamespace(cross_epoch_prefetch_batches=tail, num_train_epochs=3, max_steps=-1)
    with pytest.raises(ValueError):
        enable_epoch_prefetch(loader, args, loader.dataset)
