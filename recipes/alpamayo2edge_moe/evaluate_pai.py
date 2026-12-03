# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched public-PAI evaluation of the frozen base/off-road/MoE run."""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch

from alpamayo2edge_moe.io import sha256, write_json
from alpamayo2edge_moe.report_metrics import trajectory_metrics
from alpamayo2edge_moe.trajectory import TrajectoryPipeline
from alpamayo2edge_moe.trajectory_generation import predict_trajectory_only


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunk-ids", type=int, nargs="+", required=True)
    p.add_argument("--variant", choices=["base", "expert", "moe"], required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    r = a.output
    plan_path = a.plan
    plan = json.loads(plan_path.read_text())
    pipe = TrajectoryPipeline(plan)
    routed = a.variant == "moe"
    pipe.load_model(
        banks=routed,
        state=plan["routed_state"] if routed else None,
        checkpoint=plan["experts"]["tartan"] if a.variant == "expert" else None,
    )
    from alpamayo2edge_sft.dataset import PhysicalAIDataset
    from alpamayo2edge_sft.processor import Alpamayo2EdgeProcessor

    # Official validation, fixed event times, same native six-camera observations.
    ds = PhysicalAIDataset(
        local_dir=str(a.data_root),
        chunk_ids=a.chunk_ids,
        split="val",
        use_default_keyframe=True,
        model_config=pipe.model.config,
    )
    cohort = [
        dict(
            clip_id=str(cid),
            chunk=int(ds.dataset.get_clip_chunk(cid)),
            sample_id="pai:" + str(cid) + ":5100000",
            t0_us=5100000,
            split="val",
        )
        for cid in sorted(ds.clip_ids)
    ]
    if a.limit:
        cohort = cohort[: a.limit]
    proc = Alpamayo2EdgeProcessor(pipe.model.config)
    out = r / a.variant
    out.mkdir(parents=True, exist_ok=True)
    if pipe.rank == 0:
        write_json(
            out / "cohort.json",
            dict(
                rows=cohort,
                metadata_sha256=sha256(a.data_root / "clip_index.parquet"),
                official_split="val",
                chunks=a.chunk_ids,
                event="fixed5.1s; latest actual camera timestamp is ego anchor",
            ),
        )
    records = []
    for index in range(pipe.rank, len(cohort), pipe.world):
        row = cohort[index]
        rec = dict(**row, status="running", variant=a.variant)
        t = time.monotonic()
        try:
            sample = ds._load_sample(row["clip_id"], row["t0_us"])
            # Exclude labels/future values before constructing the native model prompt.
            observed = {
                k: v
                for k, v in sample.items()
                if k not in ("ego_future_xyz", "ego_future_rot", "cot", "coc", "nav_text")
            }
            tokens = proc.preprocess(
                observed,
                components_order=["image", "traj_history", "prompt", "traj_future"],
                components_prompt=["traj_future"],
                label_components=["traj_future"],
                generation_mode=True,
            )
            ids = tokens["input_ids"]
            boundary = pipe.model.config.traj_ids["future_start"]
            if ids[0, -1].item() != boundary or int((ids == boundary).sum()) != 1:
                raise ValueError("Native trajectory prompt must end at one structural boundary")
            for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                if key in tokens:
                    tokens[key] = tokens[key][..., :-1]
            sample["tokenized_data"] = tokens
            batch = pipe.batch(sample)
            generated = predict_trajectory_only(
                pipe.model, batch, row["sample_id"], pipe.controller if routed else None, top_k=1
            )
            pred = generated["pred_xyz"].float().cpu().reshape(6, 64, 3).numpy()
            target = sample["ego_future_xyz"].float().cpu().reshape(64, 3).numpy()
            rec.update(
                status="ok",
                metrics=trajectory_metrics(pred, target),
                trajectories=pred.tolist(),
                target_xyz=target.tolist(),
                trace=generated["trace"],
                actual_anchor_us=int(sample["t0_us"]),
                prompt_sha256=hashlib.sha256(tokens["input_ids"].numpy().tobytes()).hexdigest(),
                observed_pixels_sha256=hashlib.sha256(
                    sample["image_frames"].numpy().tobytes()
                ).hexdigest(),
            )
        except Exception as exc:
            traceback.print_exc()
            rec.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        rec["elapsed_s"] = time.monotonic() - t
        records.append(rec)
        if len(records) % 10 == 0:
            print(
                json.dumps(
                    dict(
                        rank=pipe.rank,
                        variant=a.variant,
                        finished=len(records),
                        last_status=rec["status"],
                    )
                ),
                flush=True,
            )
    write_json(
        out / f"rank-{pipe.rank:03d}.json",
        dict(
            rows=records,
            model_identity=pipe.fingerprint,
            plan_sha256=sha256(plan_path),
            world=pipe.world,
        ),
    )
    if pipe.world > 1:
        torch.distributed.barrier()
    completed = [False]
    if pipe.rank == 0:
        merged = []
        for rank in range(pipe.world):
            item = json.loads((out / f"rank-{rank:03d}.json").read_text())
            assert item["model_identity"] == pipe.fingerprint
            merged.extend(item["rows"])
        byid = {v["sample_id"]: v for v in merged}
        assert set(byid) == {v["sample_id"] for v in cohort} and len(merged) == len(cohort)
        merged = [byid[v["sample_id"]] for v in cohort]
        good = [v for v in merged if v["status"] == "ok"]
        failed = [v for v in merged if v["status"] != "ok"]
        metrics = (
            {k: sum(v["metrics"][k] for v in good) / len(good) for k in good[0]["metrics"]}
            if good and not failed
            else None
        )
        write_json(
            out / "results.json",
            dict(
                rows=merged,
                count=len(merged),
                successful=len(good),
                complete=not failed,
                metrics=metrics,
                failures=failed,
                variant=a.variant,
                model_identity=pipe.fingerprint,
                plan_sha256=sha256(plan_path),
                navigation=False,
                coc=False,
                candidate_count=6,
                top_k=1 if routed else None,
            ),
        )
        completed[0] = not failed
        print(
            json.dumps(
                dict(variant=a.variant, count=len(merged), successful=len(good), metrics=metrics)
            ),
            flush=True,
        )

    finish_evaluation(completed, pipe.world)


def finish_evaluation(completed, world):
    """Publish completion to every rank, clean up, then fail incomplete runs."""
    try:
        if world > 1:
            torch.distributed.broadcast_object_list(completed, src=0)
            torch.distributed.barrier()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if not completed[0]:
        raise RuntimeError("PAI evaluation incomplete; see results.json for failed observations")


if __name__ == "__main__":
    main()
