# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the stock single-device trajectory evaluator on disjoint shards of chunk 99."""

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def checkpoint_view(directory: Path, checkpoint: Path, release: Path) -> None:
    """Use the trained weights and config with the release tokenizer and processors."""
    weights = list(checkpoint.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No model weights in {checkpoint}")
    for path in [checkpoint / "config.json", *weights, *checkpoint.glob("model*.index.json")]:
        (directory / path.name).symlink_to(path.resolve(strict=True))
    for path in release.iterdir():
        if (
            path.is_file()
            and path.suffix in {".json", ".txt", ".jinja"}
            and path.name != "config.json"
            and not path.name.startswith("model")
        ):
            (directory / path.name).symlink_to(path.resolve())


def run_shard(rank: int, devices: list[str], model: Path, data: Path, output: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    from alpamayo2_sft.evaluate_hf import build_trainer, evaluate_trajectory
    from hydra import compose, initialize_config_module
    from transformers import set_seed

    seed = 42 + rank
    with initialize_config_module(version_base=None, config_module="alpamayo2_sft.configs"):
        cfg = compose(
            config_name="sft_eval_trajectory",
            overrides=[
                f"evaluate.eval_ckpt={model}",
                f"data.val_dataset.local_dir={data}",
                f"paths.output_dir={output / str(rank)}",
                f"+trainer.seed={seed}",
                "trainer.dataloader_num_workers=2",
                "evaluate.max_eval_steps=null",
            ],
        )
    set_seed(seed)
    trainer = build_trainer(cfg)
    dataset = trainer.eval_dataset
    all_ids = [str(clip) for clip in dataset.clip_ids]
    if len(set(all_ids)) != len(all_ids) or len(devices) > len(all_ids):
        raise ValueError("Expected unique clips and at least one clip per device")
    dataset.clip_ids = dataset.clip_ids[rank :: len(devices)]
    set_seed(seed)
    metrics = evaluate_trajectory(trainer, cfg)
    result = {
        "shard": rank,
        "seed": seed,
        "clips": len(dataset),
        "total": len(all_ids),
        "dataset_sha256": hashlib.sha256(json.dumps(all_ids).encode()).hexdigest(),
        "min_ade_m": metrics["eval_min_ade"],
    }
    (output / f"shard-{rank}.json").write_text(json.dumps(result, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "release", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--devices", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    )
    args = parser.parse_args()
    devices = args.devices.split(",")
    if len(set(devices)) != len(devices) or any(not device for device in devices):
        parser.error("Specify distinct, visible GPU IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = multiprocessing.get_context("spawn")
    with TemporaryDirectory() as temp:
        model = Path(temp)
        checkpoint_view(model, args.checkpoint, args.release)
        workers = [
            ctx.Process(target=run_shard, args=(i, devices, model, args.data, args.output))
            for i in range(len(devices))
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        if any(worker.exitcode != 0 for worker in workers):
            raise RuntimeError("Trajectory evaluation failed on one or more devices")
    rows = [json.loads(path.read_text()) for path in sorted(args.output.glob("shard-*.json"))]
    count = sum(row["clips"] for row in rows)
    if len({row["dataset_sha256"] for row in rows}) != 1 or count != rows[0]["total"]:
        raise RuntimeError("Inconsistent evaluation shards")
    mean = sum(row["clips"] * row["min_ade_m"] for row in rows) / count
    print(json.dumps({"clips": count, "min_ade_m": mean}))


if __name__ == "__main__":
    main()
