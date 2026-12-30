# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start the next PAI worker pool while the GPU consumes the current CPU tail."""

import logging
import math
import multiprocessing
import pickle
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, replace
from itertools import islice
from time import perf_counter

import torch
from accelerate.data_loader import BatchSamplerShard, DataLoaderShard, SeedableRandomSampler
from torch.utils.data import BatchSampler, DataLoader

logger = logging.getLogger(__name__)


def _restore_worker_input(buffer, epoch):
    # The bytes are built locally by this rank. Each worker owns its objects.
    value = pickle.loads(memoryview(buffer.numpy()))
    return value if epoch is None else value.for_epoch(epoch)


@dataclass(frozen=True)
class _WorkerInput:
    """Avoid re-serializing the PAI processor and tokenizer for every new worker."""

    buffer: torch.Tensor
    epoch: int | None = None

    @classmethod
    def pack(cls, value):
        data = bytearray(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        return cls(torch.frombuffer(data, dtype=torch.uint8).share_memory_())

    def __reduce__(self):
        return _restore_worker_input, (self.buffer, self.epoch)


def _prepare_worker_inputs(dataset, collate_fn):
    # A fresh CPU server starts workers, never fork the multithreaded CUDA rank
    # from the handoff thread. Start its imports during the initial data load.
    if "forkserver" not in multiprocessing.get_all_start_methods():
        raise ValueError("async_epoch_handoff requires multiprocessing forkserver")
    from multiprocessing import forkserver

    multiprocessing.set_forkserver_preload(
        [
            "alpamayo2edge_sft.train_hf",
            "alpamayo2edge_sft.processor",
            "alpamayo.data.pai_utils",
            "alpamayo2_edge.helper",
        ]
    )
    forkserver.ensure_running()
    return _WorkerInput.pack(dataset), _WorkerInput.pack(collate_fn)


def _options(loader):
    return {
        key: getattr(loader, key)
        for key in (
            "num_workers",
            "collate_fn",
            "pin_memory",
            "pin_memory_device",
            "timeout",
            "worker_init_fn",
            "multiprocessing_context",
            "prefetch_factor",
            "in_order",
        )
    }


def _sampler_for_epoch(batches, epoch):
    # Preserve Accelerate's rank partition and padding, without advancing the
    # sampler or its generator while the trainer is still in the previous epoch.
    result = copy(batches)
    if isinstance(result, BatchSamplerShard):
        result.batch_sampler = copy(batches.batch_sampler)
        inner = result.batch_sampler
    else:
        inner = result
    sampler = copy(inner.sampler)
    sampler.generator = None  # SeedableRandomSampler creates a private generator.
    sampler.set_epoch(epoch)
    inner.sampler = sampler
    if isinstance(result, BatchSamplerShard):
        result.sampler = sampler
    return result


class EpochPrefetchLoader(DataLoader):
    """Keep one non-persistent worker pool per rank, below Accelerate's H2D step."""

    def __init__(self, loader, tail_batches: int, epochs: int, async_handoff: bool = False):
        if not loader.num_workers or loader.persistent_workers or not loader.in_order:
            raise ValueError(
                "Epoch prefetch requires ordered, non-persistent multiprocessing workers"
            )
        if not 0 < tail_batches < len(loader):
            raise ValueError("cross_epoch_prefetch_batches must be smaller than the per-rank epoch")
        if not hasattr(loader.dataset, "for_epoch"):
            raise ValueError(
                "Epoch prefetch requires a PAI dataset with independent epoch snapshots"
            )
        batches = loader.batch_sampler
        inner = batches.batch_sampler if isinstance(batches, BatchSamplerShard) else batches
        if type(inner) is not BatchSampler or not isinstance(inner.sampler, SeedableRandomSampler):
            raise ValueError("Epoch prefetch requires Accelerate's seedable random sampler")
        super().__init__(
            loader.dataset, batch_sampler=batches, generator=loader.generator, **_options(loader)
        )
        self.tail_batches = tail_batches
        self.epochs = epochs
        self._pending = None
        self.async_handoff = async_handoff
        self._worker_inputs = None

    def _start_epoch(self, epoch):
        # Keep worker seeding off the CPU stream used for expert Beta timesteps.
        # PAI keyframes use (data_seed, epoch, index), independent of worker RNG.
        options = _options(self)
        if self.async_handoff:
            template, collate = self._worker_inputs
            dataset = replace(template, epoch=epoch)
            options.update(multiprocessing_context="forkserver", collate_fn=collate)
        else:
            dataset = self.dataset.for_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_sampler=_sampler_for_epoch(self.batch_sampler, epoch),
            generator=torch.Generator().manual_seed(self.dataset.data_seed + epoch),
            **options,
        )
        return iter(loader)

    @staticmethod
    def _finish_epoch(source):
        # Only the final next() reaches StopIteration and joins the old pool.
        sentinel = object()
        if next(source, sentinel) is not sentinel:
            raise RuntimeError("Unexpected extra PAI batch at the epoch boundary")

    def _drain_tail(self, source):
        return deque(islice(source, self.tail_batches) if self.async_handoff else source)

    def _handoff(self, source, epoch, device):
        start = perf_counter()
        self._finish_epoch(source)
        retired = perf_counter()
        # PyTorch uses the calling thread's current GPU for the pinning thread.
        with torch.cuda.device(device) if device is not None else nullcontext():
            pending = self._start_epoch(epoch + 1)
        logger.info(
            "PAI async handoff from_epoch=%d retire_s=%.6f start_s=%.6f",
            epoch,
            retired - start,
            perf_counter() - retired,
        )
        return pending

    def _take_pending(self):
        _, pending = self._pending
        self._pending = None
        return pending.result() if isinstance(pending, Future) else pending

    def close(self):
        """Join a running handoff and release the unused iterator on early stop."""
        if self._pending is not None:
            self._take_pending()

    def __iter__(self):
        epoch = int(self.dataset._epoch)
        if self._pending is None or self._pending[0] != epoch:
            self.close()
            source = super().__iter__()
            if self.async_handoff and epoch + 1 < self.epochs and self._worker_inputs is None:
                self._worker_inputs = _prepare_worker_inputs(self.dataset, self.collate_fn)
        else:
            source = self._take_pending()
            # Match the base_seed draw that PyTorch would make here when
            # creating an ordinary iterator, at the original training boundary.
            torch.empty((), dtype=torch.int64, device="cpu").random_(generator=self.generator)

        if epoch + 1 >= self.epochs:
            yield from source
            return

        for _ in range(len(self) - self.tail_batches):
            yield next(source)

        # Only one thread owns the iterator at any time. Keep batch reads on
        # the training thread, split off exhaustion before it joins workers.
        start = perf_counter()
        tail = self._drain_tail(source)
        drained = perf_counter()
        if len(tail) != self.tail_batches:
            raise RuntimeError("PAI batch count changed during epoch prefetch")
        if self.async_handoff:
            device = (
                torch.cuda.current_device()
                if self.pin_memory and torch.cuda.is_available()
                else None
            )
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pai-epoch")
            try:
                pending = pool.submit(self._handoff, source, epoch, device)
            finally:
                pool.shutdown(wait=False)
        else:
            pending = self._start_epoch(epoch + 1)
        self._pending = (epoch + 1, pending)
        logger.info(
            "PAI epoch prefetch from_epoch=%d tail_batches=%d drain_s=%.6f start_s=%.6f",
            epoch,
            len(tail),
            drained - start,
            perf_counter() - drained,
        )
        try:
            while tail:
                yield tail.popleft()
        except GeneratorExit:
            self.close()
            raise


def enable_epoch_prefetch(loader, args, dataset):
    """Replace only the prepared CPU loader. Accelerate still controls step boundaries."""
    if not isinstance(loader, DataLoaderShard) or type(loader.base_dataloader) is not DataLoader:
        raise ValueError(
            "Epoch prefetch requires Accelerate DataLoaderShard with a standard PyTorch loader"
        )
    if loader.dataset is not dataset:
        raise ValueError("Epoch prefetch requires the unwrapped PAI training dataset")
    epochs = math.ceil(args.num_train_epochs)
    if args.max_steps > 0:
        updates = math.ceil(len(loader) / args.gradient_accumulation_steps)
        epochs = math.ceil(args.max_steps / updates)
    loader.base_dataloader = EpochPrefetchLoader(
        loader.base_dataloader,
        args.cross_epoch_prefetch_batches,
        epochs,
        async_handoff=getattr(args, "async_epoch_handoff", False),
    )
