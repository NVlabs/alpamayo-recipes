# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preserve native core updates while distributing independent validation cases."""


def calibrate(pipeline):
    import torch
    import torch.distributed as dist

    from alpamayo2edge_moe.composition import calibrate_cores

    from .trajectory_generation import predict_trajectory_only

    pipeline.load_model(banks=True, state="router_stage2")
    rows = [row for row in pipeline.proxies() if row["dom"] in pipeline.domains]
    fitting = [row for row in rows if row["role"] == "fit"]
    validation = [row for row in rows if row["role"] == "probe"]

    def one_loss(controller, row):
        pipeline.model.eval()
        predict_trajectory_only(
            pipeline.model,
            pipeline.batch(pipeline.sample(row, True)),
            row["sample_id"],
            controller,
            top_k=pipeline.plan["top_k"],
        )
        for tier, (indices, weights) in list(controller.routes.items()):
            controller.select(tier, indices, weights.detach().clone())
        with controller.native_joint_precision(), torch.autocast("cuda", dtype=torch.bfloat16):
            return pipeline.model(**pipeline.batch(pipeline.sample(row, False))).loss

    def cpu(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cpu(item) for item in value)
        return value

    def validation_part():
        values = []
        for index in range(pipeline.rank, len(validation), pipeline.world):
            try:
                with torch.no_grad():
                    value = float(one_loss(pipeline.controller, validation[index]).float())
                values.append(dict(index=index, loss=value))
            except Exception as error:
                values.append(dict(index=index, error=f"{type(error).__name__}: {error}"))
        gathered = [None] * pipeline.world
        dist.all_gather_object(gathered, values)
        return [item for part in gathered for item in part]

    if pipeline.world > 1 and pipeline.rank:
        while True:
            command = [None]
            dist.broadcast_object_list(command, src=0)
            if command[0]["op"] == "stop":
                break
            if command[0]["op"] != "validate":
                raise ValueError("Unknown distributed validation operation")
            pipeline.controller.restore_calibration(command[0]["state"])
            validation_part()
        return None

    cache = {}

    def loss(controller, row):
        if pipeline.world == 1:
            return one_loss(controller, row)
        if torch.is_grad_enabled():
            cache.clear()
            return one_loss(controller, row)
        if not cache:
            command = [dict(op="validate", state=cpu(controller.calibration_state()))]
            dist.broadcast_object_list(command, src=0)
            values = validation_part()
            if any("error" in value for value in values):
                raise RuntimeError("Distributed held-out scoring failed: " + str(values))
            if sorted(value["index"] for value in values) != list(range(len(validation))):
                raise ValueError("Validation partition omitted or duplicated cases")
            cache.update(
                {
                    validation[value["index"]]["sample_id"]: torch.tensor(
                        value["loss"], device=pipeline.device, dtype=torch.float32
                    )
                    for value in values
                }
            )
        return cache[row["sample_id"]]

    try:
        metrics = calibrate_cores(
            pipeline.controller,
            fitting,
            validation,
            loss,
            steps=pipeline.plan["calibration_steps"],
            learning_rate=pipeline.plan["calibration_learning_rate"],
            schedule_seed=pipeline.plan["seed"],
        )
    finally:
        if pipeline.world > 1:
            dist.broadcast_object_list([dict(op="stop")], src=0)
    metrics["held_out_scoring_world_size"] = pipeline.world
    metrics["optimizer_update_world_size"] = 1
    return dict(
        state=pipeline.controller.calibration_state(),
        metrics=metrics,
        objective="Native trajectory-token CE plus flow matching; no CoC or Nav.",
        data_roles="Tartan training proxies fit both router heads and calibrate cores; PAI is evaluation-only.",
    )
