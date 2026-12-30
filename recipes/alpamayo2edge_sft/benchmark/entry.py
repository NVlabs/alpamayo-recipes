# SPDX-License-Identifier: Apache-2.0
"""Training entry point for one real PAI benchmark process per GPU."""

import hashlib
import json
import os

from alpamayo2edge_sft import train_hf
from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator


def _audit_frames():
    original = Alpamayo2EdgeCollator.__call__

    def collate(self, samples):
        fingerprints = []
        for sample in samples:
            frames = sample["absolute_timestamps"]
            fields = [
                str(sample["clip_id"]),
                int(sample["requested_t0_us"]),
                int(sample["t0_us"]),
                frames.tolist(),
            ]
            fingerprints.append(hashlib.sha256(json.dumps(fields).encode()).hexdigest())
        batch = original(self, samples)
        batch["_edge_audit"] = fingerprints
        return batch

    Alpamayo2EdgeCollator.__call__ = collate


# Spawned and forkserver workers must install the same collator instrumentation.
if os.environ.get("EDGE_AUDIT_FRAMES") == "1":
    _audit_frames()

if __name__ == "__main__":
    from capture import install_instrumentation

    install_instrumentation()
    train_hf.train()
