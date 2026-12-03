# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose a routed state on frozen training-source holdout proxies only."""

import math


def select_routed_state(pipeline):
    from .metrics import minade_5s
    from .trajectory_generation import predict_trajectory_only

    pipeline.load_model(banks=True, state="router_stage2")
    held = [row for row in pipeline.proxies() if row["role"] == "probe"]
    fit = [row for row in pipeline.proxies() if row["role"] == "fit"]
    if (
        not held
        or any(row["split"] != "train" for row in [*held, *fit])
        or {row["group_id"] for row in held} & {row["group_id"] for row in fit}
    ):
        raise ValueError("Routed-state selection needs source-disjoint training proxies")
    scores = {}
    for state in ("router_stage2", "calibrated"):
        pipeline.controller.restore_calibration(pipeline.load(state)["state"])
        rows = []
        for index in range(pipeline.rank, len(held), pipeline.world):
            item = held[index]
            batch = pipeline.batch(pipeline.sample(item, True))
            output = predict_trajectory_only(
                pipeline.model, batch, item["sample_id"], pipeline.controller, top_k=1
            )
            value = float(
                minade_5s(output["pred_xyz"], batch["traj_data"]["ego_future_xyz"][:, -1]).item()
            )
            if not math.isfinite(value):
                raise ValueError("Nonfinite routed-state selection score")
            rows.append(dict(sample_id=item["sample_id"], domain=item["dom"], minade_m=value))
        merged = pipeline.collect(
            "routed_selection_" + state, rows, [row["sample_id"] for row in held]
        )
        if pipeline.rank == 0:
            domains = sorted({row["domain"] for row in merged})
            means = {
                domain: sum(row["minade_m"] for row in merged if row["domain"] == domain)
                / sum(row["domain"] == domain for row in merged)
                for domain in domains
            }
            scores[state] = dict(
                mean_domain_minade_m=sum(means.values()) / len(means),
                domain_minade_m=means,
                rows=merged,
            )
    if pipeline.rank == 0:
        selected = min(scores, key=lambda state: scores[state]["mean_domain_minade_m"])
        pipeline.save(
            "selected",
            dict(
                state=pipeline.load(selected)["state"],
                selected_from=selected,
                selection_scores=scores,
                objective="Mean domain minADE@6 on frozen training-source holdout proxies",
                evaluation_sources_used=False,
                top_k=1,
            ),
        )
