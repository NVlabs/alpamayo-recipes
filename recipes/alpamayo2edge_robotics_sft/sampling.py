# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The order in which the samples of an epoch are drawn.

An epoch draws every sample once, in a shuffled order that is cut to whole global batches.
The order follows from the seed and the number of the epoch alone, so every training
process computes the same order and takes its share of it.
"""

from collections.abc import Callable, Iterator

import numpy as np
import torch


def epoch_size(samples: int, global_batch_size: int) -> int:
    """Return the number of samples of an epoch: whole global batches."""
    return samples // global_batch_size * global_batch_size


def epoch_order(samples: int, global_batch_size: int, seed: int, epoch: int) -> np.ndarray:
    """Return the samples of one epoch in the order they are drawn.

    All samples are shuffled, and the end of the shuffled order is cut so that the epoch is
    a whole number of global batches: every sample is drawn once, apart from that cut.

    Args:
        samples: The number of samples of the data.
        global_batch_size: Samples of one optimizer update over all processes.
        seed: Seed of the sampling. The order depends on ``seed`` and ``epoch`` only.
        epoch: Number of the epoch, from 0.

    Returns:
        int64 sample indices, :func:`epoch_size` of them.
    """
    generator = np.random.default_rng([seed, epoch])
    order = generator.permutation(np.arange(samples, dtype=np.int64))
    return order[: epoch_size(samples, global_batch_size)]


class EpochSampler(torch.utils.data.Sampler):
    """Yields the samples of the epoch that begins, in the order of :func:`epoch_order`.

    Args:
        samples: The number of samples of the data.
        global_batch_size: Samples of one optimizer update over all processes.
        seed: Seed of the sampling.
        updates_done: Returns the number of optimizer updates made so far. Every epoch has
            the same number of updates, which tells the epoch that begins, also in a run
            that resumes from a checkpoint.

    Raises:
        ValueError: The data have fewer samples than one global batch.
    """

    def __init__(
        self,
        samples: int,
        global_batch_size: int,
        seed: int,
        updates_done: Callable[[], int] = lambda: 0,
    ) -> None:
        self.samples = samples
        self.global_batch_size = global_batch_size
        self.seed = seed
        self.updates_done = updates_done
        self._size = epoch_size(samples, global_batch_size)
        if not self._size:
            raise ValueError(
                f"An epoch has {samples} samples, fewer than one global batch of "
                f"{global_batch_size}"
            )

    @property
    def epoch(self) -> int:
        """The number of the epoch that begins after the updates made so far."""
        return self.updates_done() // (self._size // self.global_batch_size)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[int]:
        order = epoch_order(self.samples, self.global_batch_size, self.seed, self.epoch)
        return iter(order.tolist())
