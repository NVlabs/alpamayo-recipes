# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score every immutable native export on all frozen held-out anchors with fixed seeds."""

import argparse
import gc
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch

from .training_control import atomic, decision, sha, sync_stop_request


def main(root):
    from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator

    from alpamayo2edge_moe.evaluation import to_device
    from alpamayo2edge_moe.training import load_edge_model

    from .data import build_dataset, metadata_rows
    from .report_metrics import trajectory_metrics
    from .trajectory_generation import predict_trajectory_only

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.distributed.init_process_group("nccl", timeout=timedelta(minutes=30))
    import yaml

    config = yaml.safe_load((root / "sft.yaml").read_text())
    manifest = Path(config["data"]["val_dataset"]["manifest"])
    plan = {"val_sha256": sha(manifest)}
    history = (
        json.loads((root / "validation-progress.json").read_text())["history"]
        if (root / "validation-progress.json").exists()
        else []
    )
    done = {f"{row['step']:08d}" for row in history}
    expected = None
    while True:
        message = [None]
        if rank == 0:
            pending = [p for p in sorted((root / "ready").glob("*.json")) if p.stem not in done]
            if pending:
                message[0] = str(pending[0])
            elif (root / "TRAIN_FAILED.json").exists():
                message[0] = "failed"
            elif (root / "TRAIN_DONE.json").exists():
                message[0] = "finished"
        torch.distributed.broadcast_object_list(message, src=0)
        if message[0] in ("finished", "failed"):
            if rank == 0:
                status = decision(history)
                status.update(
                    training_status=message[0],
                    evaluated_checkpoints=len(history),
                    history=history,
                    convergence_established=bool(status["converged"] and message[0] == "finished"),
                    selection_metric="minADE@6 XY 0.1-5.0s, all frozen validation anchors",
                    validation_is_development_set=True,
                )
                atomic(root / "selection.json", status)
            break
        if message[0] is None:
            time.sleep(15)
            continue
        ready_path = Path(message[0])
        ready = json.loads(ready_path.read_text())
        if ready["config_sha256"] != sha(root / "sft.yaml"):
            raise ValueError("Training configuration changed")
        if rank == 0:
            for item in ready["weights"]:
                if sha(item["path"]) != item["sha256"]:
                    raise ValueError("Saved checkpoint weights changed")
        torch.distributed.barrier()
        model = load_edge_model(ready["checkpoint"]).to(device).eval()
        collator = Alpamayo2EdgeCollator(model.config, max_length=32768, pad_to_fixed_length=False)
        index = root / "validation-index.sqlite"
        if rank == 0:
            dataset = build_dataset(
                str(manifest),
                str(index),
                "val",
                model.config,
                reasoning=False,
                generation_mode=True,
            )
        torch.distributed.barrier()
        if rank != 0:
            dataset = build_dataset(
                str(manifest),
                str(index),
                "val",
                model.config,
                reasoning=False,
                generation_mode=True,
            )
        records = list(metadata_rows(dataset))
        identities = [row["sample_id"] for row in records]
        if expected is None:
            expected = identities
            training = build_dataset(
                config["data"]["train_dataset"]["manifest"],
                str(root / "training-index.sqlite"),
                "train",
                model.config,
                reasoning=False,
            )
            training_groups = {row["group_id"] for row in metadata_rows(training)}
            if (
                not expected
                or len(set(expected)) != len(expected)
                or any(
                    row["split"] != "val" or row["group_id"] in training_groups for row in records
                )
            ):
                raise ValueError("Validation identity or source-group holdout is invalid")
        if identities != expected:
            raise ValueError("Dataset changed validation population")
        rows = []
        batch = result = pred = target = None
        for i in range(rank, len(expected), world):
            sample = dataset[i]
            if sample["sample_id"] != expected[i]:
                raise ValueError("Dataset order/identity differs")
            try:
                batch = to_device(collator([sample]), device)
                result = predict_trajectory_only(model, batch, sample["sample_id"])
                pred = result["pred_xyz"].float().cpu().reshape(6, 64, 3).numpy()
                target = batch["traj_data"]["ego_future_xyz"].float().cpu().reshape(64, 3).numpy()
                metrics = trajectory_metrics(pred, target)
                rows.append(dict(sample_id=sample["sample_id"], status="ok", metrics=metrics))
            except (RuntimeError, ValueError) as error:
                rows.append(dict(sample_id=sample["sample_id"], status="failed", reason=str(error)))
        parts = root / "validation" / ready_path.stem
        parts.mkdir(parents=True, exist_ok=True)
        atomic(parts / f"rank-{rank:03d}.json", rows)
        torch.distributed.barrier()
        if rank == 0:
            merged = [
                row for p in sorted(parts.glob("rank-*.json")) for row in json.loads(p.read_text())
            ]
            if len(merged) != len(expected) or {row["sample_id"] for row in merged} != set(
                expected
            ):
                raise ValueError("Distributed evaluation omitted or duplicated anchors")
            failures = [row for row in merged if row["status"] != "ok"]
            metric = (
                sum(row["metrics"]["minade_5s_best6_xy_m"] for row in merged) / len(expected)
                if not failures
                else None
            )
            result = dict(
                step=ready["step"],
                epoch=ready["epoch"],
                checkpoint=ready["checkpoint"],
                minade_m=metric,
                complete=not failures,
                failures=failures,
                count=len(expected),
                val_sha256=plan["val_sha256"],
                checkpoint_receipt_sha256=sha(ready_path),
                release_admitted=False,
            )
            atomic(parts / "metrics.json", result)
            history.append(result)
            status = decision(history)
            atomic(root / "validation-progress.json", dict(history=history, **status))
            print(json.dumps(result), flush=True)
            sync_stop_request(root, status, ready["step"])
        done.add(ready_path.stem)
        del model, dataset, collator, rows, batch, result, pred, target
        gc.collect()
        torch.cuda.empty_cache()
        torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root)
