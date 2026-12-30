# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate seeded trajectories with the selected public model and score the frozen windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .dataset import NuScenesDataset
from .geometry import N_FUTURE, to_t0_frame
from .inputs import VARIANTS
from .train import PACKAGES


def candidate_seed(seed: int, uuid: str, draw: int) -> int:
    key = f"{seed}:{uuid}:candidate:{draw}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def displacement(predictions, target):
    """[draw, time, xyz] vs [time, xyz] in the anchor frame. Omit the anchor itself."""
    predictions = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predictions.ndim != 3 or len(predictions) < 1 or predictions.shape[1:] != (N_FUTURE, 3):
        raise ValueError("Expected one or more trajectories of 64 xyz positions")
    if (
        target.shape != (N_FUTURE, 3)
        or not np.isfinite(target).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("Invalid target or non-finite trajectory")
    distance = np.linalg.norm(predictions[:, :, :2] - target[None, :, :2], axis=-1)
    metrics = {}
    for label, steps in (("3s", 30), ("5s", 50), ("6.4s", 64)):
        ade = distance[:, :steps].mean(axis=1)
        metrics[f"minADE_{label}_m"] = float(ade.min())
        metrics[f"minFDE_{label}_m"] = float(distance[:, steps - 1].min())
        metrics[f"meanADE_{label}_m"] = float(ade.mean())
    metrics["miss_2m_6.4s"] = float(distance[:, -1].min() > 2.0)
    return metrics


def score(index, out, ids, draws, seed):
    """Refuse partial or mismatched generations. Give each window equal weight."""
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique, nonempty validation IDs")
    records = []
    table = pq.read_table(index / "windows_val.parquet", filters=[("uuid", "in", ids)])
    if sorted(table["uuid"].to_pylist()) != sorted(ids):
        raise ValueError("Validation IDs differ from the evaluation request")
    for row in table.to_pylist():
        uuid = row["uuid"]
        expected = [candidate_seed(seed, uuid, i) for i in range(draws)]
        with np.load(out / f"{uuid}.npz") as data:
            predictions = data["xyz"]
            if len(predictions) != draws or not np.array_equal(data["seeds"], expected):
                raise ValueError(f"Wrong draw count or seeds for {uuid}")
        target, _ = to_t0_frame(row["future_pose_ego"], row["present_pose_ego"])
        records.append(displacement(predictions, target))
    with (out / "per_window.jsonl").open("w") as stream:
        for uuid, scene, metrics in zip(
            table["uuid"].to_pylist(), table["scene"].to_pylist(), records, strict=True
        ):
            print(json.dumps({"uuid": uuid, "scene": scene, **metrics}), file=stream)
    return {
        "windows": len(records),
        "scenes": len(set(table["scene"].to_pylist())),
        "draws": draws,
        "metrics": {k: float(np.mean([r[k] for r in records])) for k in records[0]},
    }


def build_sampler(rig, checkpoint):
    import torch
    from hydra import compose, initialize_config_module
    from hydra.utils import instantiate
    from transformers import set_seed

    with initialize_config_module(config_module=f"{PACKAGES[rig]}.configs", version_base=None):
        cfg = compose(config_name="sft_eval_trajectory")
    cfg.model.pretrained_model_name_or_path = str(checkpoint)
    model = instantiate(cfg.model, _convert_="partial").cuda().eval()
    preprocess = instantiate(cfg.data.val_dataset.preprocess, _partial_=True)(
        model_config=model.config
    )
    collate = instantiate(cfg.data.collator, _partial_=True)(
        model_config=model.config, pad_to_fixed_length=False
    )
    # The Super prompt ends with the trajectory start token, and the action expert ignores
    # text generated after it. Changing the cap shifts the random stream and every draw.
    extra = {"temperature": 0.6, "top_p": 0.98, "max_generation_length": 2} if rig == "a2s" else {}

    @torch.inference_mode()
    def sample(item, seeds):
        if any(key.startswith("ego_future") for key in item):
            raise ValueError("Future poses reached generation")
        item["tokenized_data"] = preprocess(data=item)
        batch = collate([item])
        tokens = {k: v.cuda() for k, v in batch["tokenized_data"].items()}
        history = {
            k: batch["traj_data"][k].float().cuda() for k in ("ego_history_xyz", "ego_history_rot")
        }
        trajectories = []
        for seed in seeds:
            set_seed(seed)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xyz, *_ = model.sample_trajectories_from_data(
                    data={"tokenized_data": dict(tokens), **history},
                    num_traj_samples=1,
                    num_traj_sets=1,
                    **extra,
                )
            trajectories.append(xyz[0, 0, 0].float().cpu().numpy())
        return np.stack(trajectories)

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", required=True, choices=PACKAGES)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    for name in ("root", "index", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", type=Path, help="local release snapshot")
    source.add_argument("--trained", type=Path, help="directory containing trained.json")
    parser.add_argument("--limit", type=int, help="fixed subset, shared across all runs")
    parser.add_argument("--draws", type=int, choices=(1, 6), default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    checkpoint = args.base
    if args.trained:
        training = json.loads((args.trained / "trained.json").read_text())
        if (training["rig"], training["variant"]) != (args.rig, args.variant):
            parser.error("Training and evaluation model and camera variant must match")
        checkpoint = Path(training["checkpoint"])
    dataset = NuScenesDataset(
        args.index, args.root, args.rig, args.variant, "val", limit=args.limit
    )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.index / "windows_val.parquet").open("rb") as stream:
        index_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        **vars(args),
        "checkpoint": checkpoint,
        "windows": dataset.clip_ids,
        "validation_sha256": index_hash,
    }
    (args.out / "request.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    sample = build_sampler(args.rig, checkpoint)
    for i, uuid in enumerate(dataset.clip_ids):
        seeds = [candidate_seed(args.seed, uuid, j) for j in range(args.draws)]
        item, info = dataset.raw(i)
        xyz = sample(item, seeds)
        if xyz.shape != (args.draws, N_FUTURE, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid predictions for {uuid}")
        np.savez_compressed(args.out / f"{uuid}.npz", xyz=xyz, seeds=seeds)
        print(
            f"{i + 1}/{len(dataset)} {uuid} max frame offset {info['max_pick_err_us']} us",
            flush=True,
        )
    summary = score(args.index, args.out, dataset.clip_ids, args.draws, args.seed)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
