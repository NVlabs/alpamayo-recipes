# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native Cosmos3-Edge base/Tartan MoE with Tartan training proxies and no Nav/CoC input."""

import math

from alpamayo2edge_moe.pipeline import Pipeline

from .io import sha256


class TrajectoryPipeline(Pipeline):
    def __init__(self, plan):
        if plan.get("reasoning") is not False:
            raise ValueError("Explicit trajectory-only experimental plan required")
        if plan.get("domains") != ["tartan"] or plan.get("proxy_datasets"):
            raise ValueError("Use only the Tartan training domain; PAI is evaluation-only")
        for item in plan.get("experiment_bindings", []):
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("Frozen experimental input/code changed")
        super().__init__(plan)

    def save(self, name, payload):
        payload = dict(
            payload,
            experiment_profile=self.plan.get("experiment_profile", "trajectory_only_v1"),
            release_admitted=False,
        )
        return super().save(name, payload)

    def dataset(self, domain, *, generation, evaluation=False, cohort="eligible"):
        from .data import build_dataset

        key = (domain, generation, evaluation, cohort)
        if key not in self.datasets:
            spec = self.plan["datasets"].get(domain)
            if spec is None:
                raise ValueError("Unknown trajectory source")
            manifest = spec["train_manifest"]
            if evaluation:
                manifest = (
                    spec["eval_manifest"]
                    if cohort == "eligible"
                    else spec["full_rule_eval_manifest"]
                )
            self.datasets[key] = build_dataset(
                manifest,
                str(self.root / "indices" / f"{domain}-{generation}-{evaluation}-{cohort}.sqlite"),
                spec.get("eval_split", "val") if evaluation else "train",
                self.model.config,
                reasoning=False,
                generation_mode=generation,
            )
        return self.datasets[key]

    def build(self):
        from alpamayo2edge_moe.composition import build_banks
        from alpamayo2edge_moe.data import metadata_rows
        from alpamayo2edge_moe.pipeline import choose_proxies

        if self.world != 1:
            raise ValueError("Build banks on one GPU")
        self.load_model()
        proxies = []
        for domain in self.domains:
            proxies.extend(
                choose_proxies(
                    metadata_rows(self.dataset(domain, generation=False)),
                    domain,
                    fit_count=self.plan["proxy_fit_per_domain"],
                    validation_count=self.plan["proxy_validation_per_domain"],
                    seed=self.plan["seed"],
                )
            )
        identities = set()
        groups = {}
        for row in proxies:
            if row["sample_id"] in identities:
                raise ValueError("Duplicate proxy")
            identities.add(row["sample_id"])
            group = row["group_id"]
            if group in groups and groups[group] != row["role"]:
                raise ValueError("Proxy source group crosses fit/probe roles")
            groups[group] = row["role"]
        artifact = build_banks(
            self.model,
            self.readers["base"],
            {d: self.readers[d] for d in self.domains},
            rank=self.plan["rank"],
            provenance=dict(
                freeze_fingerprint=self.fingerprint,
                diagnostic_only=self.plan["diagnostic_only"],
                reasoning=False,
                experiment_profile=self.plan.get("experiment_profile", "trajectory_only_v1"),
            ),
            device=self.device,
        )
        self.save("banks", artifact)
        self.save("proxies", dict(domains=list(self.domains), rows=proxies))

    def oracle(self, tier):
        import torch

        from alpamayo2edge_moe.evaluation import sample_seed, stage1_features
        from alpamayo2edge_moe.metrics import minade_5s

        from .trajectory_generation import predict_trajectory_only

        self.load_model(banks=True, state="router_stage1" if tier == "stage2" else None)
        proxies = self.proxies()
        output = []
        for i in range(self.rank, len(proxies), self.world):
            row = proxies[i]
            batch = self.batch(self.sample(row, True))
            scores = []
            feature = None
            if tier == "stage1":
                feature = stage1_features(self.model, batch, self.controller)
                supervised = self.batch(self.sample(row, False))
                for slot in range(len(self.controller.slots)):
                    torch.manual_seed(sample_seed(row["sample_id"]))
                    self.controller.select("stage1", [slot], [1.0])
                    self.controller.select("stage2", [self.controller.base_slot], [1.0])
                    with (
                        torch.no_grad(),
                        self.controller.native_joint_precision(),
                        torch.autocast("cuda", dtype=torch.bfloat16),
                    ):
                        result = self.model(**supervised)
                    scores.append(float(result.vlm_ce))
            elif tier == "stage2":
                for slot in range(len(self.controller.slots)):
                    result = predict_trajectory_only(
                        self.model,
                        batch,
                        row["sample_id"],
                        self.controller,
                        forced_routes={"stage2": ([slot], [1.0])},
                        top_k=self.plan["top_k"],
                    )
                    current = result["features"]["stage2"].float().cpu()
                    if feature is not None and not torch.equal(feature, current):
                        raise ValueError("Trajectory oracle choice changed its causal context")
                    feature = current
                    scores.append(
                        float(
                            minade_5s(
                                result["pred_xyz"], batch["traj_data"]["ego_future_xyz"][:, -1]
                            ).item()
                        )
                    )
            else:
                raise ValueError("Unknown oracle tier")
            if not torch.isfinite(feature).all() or not all(
                math.isfinite(value) for value in scores
            ):
                raise ValueError("Nonfinite router oracle")
            output.append(
                dict(sample_id=row["sample_id"], feature=feature.cpu().reshape(-1), losses=scores)
            )
        complete = self.collect("oracle_" + tier, output, [row["sample_id"] for row in proxies])
        if self.rank == 0:
            self.save(
                "oracle_" + tier,
                dict(
                    rows=complete,
                    proxies=proxies,
                    objective="future-trajectory token CE"
                    if tier == "stage1"
                    else "native best6 XY minADE 5s",
                    inference="trajectory_only_structural_boundary_v1",
                ),
            )

    def calibrate(self):
        from .trajectory_calibration import calibrate

        payload = calibrate(self)
        if self.rank == 0:
            self.save("calibrated", payload)

    def select(self):
        from .routing_selection import select_routed_state

        return select_routed_state(self)

    def evaluate_cohort(self, variant, cohort):
        from alpamayo2edge_moe.data import metadata_rows

        from .report_metrics import trajectory_metrics
        from .trajectory_generation import predict_trajectory_only as predict_native

        if variant not in ("base", "expert", "moe_top1") or cohort not in (
            "eligible",
            "full_rule",
        ):
            raise ValueError("Unknown evaluation variant/cohort")
        routed = variant.startswith("moe_")
        routed_state = self.plan.get("routed_state", "calibrated")
        if routed_state not in ("router_stage2", "calibrated", "selected"):
            raise ValueError("Unknown evaluated router/bank state")
        self.load_model(
            banks=routed,
            state=routed_state if routed else None,
            checkpoint=self.plan["experts"][self.domains[0]] if variant == "expert" else None,
        )
        dataset = self.dataset(self.domains[0], generation=True, evaluation=True, cohort=cohort)
        records = list(metadata_rows(dataset))
        training_groups = {
            r["group_id"] for r in metadata_rows(self.dataset(self.domains[0], generation=True))
        }
        if not records or any(
            r["split"] != self.plan["datasets"][self.domains[0]].get("eval_split", "val")
            or r["group_id"] in training_groups
            for r in records
        ):
            raise ValueError("Final evaluation overlaps training")
        output = []
        for i in range(self.rank, len(records), self.world):
            sample = dataset[records[i]["index"]]
            sid = sample["sample_id"]
            if sid != records[i]["sample_id"]:
                raise ValueError("Evaluation source identity changed")
            try:
                batch = self.batch(sample)
                result = predict_native(
                    self.model,
                    batch,
                    sid,
                    self.controller if routed else None,
                    top_k=1,
                )
                predictions = result["pred_xyz"].float().cpu().reshape(6, 64, 3).numpy()
                target = batch["traj_data"]["ego_future_xyz"].float().cpu().reshape(64, 3).numpy()
                metrics = trajectory_metrics(predictions, target)
                if not all(math.isfinite(value) for value in metrics.values()):
                    raise ValueError("Nonfinite prediction metrics")
                trace = dict(
                    result["trace"], task="trajectory_only", navigation=False, coc_input=False
                )
                output.append(
                    dict(
                        sample_id=sid,
                        status="ok",
                        metrics=metrics,
                        trajectories=predictions.tolist(),
                        trace=trace,
                    )
                )
            except (RuntimeError, ValueError) as error:
                output.append(
                    dict(sample_id=sid, status="failed", reason=f"{type(error).__name__}: {error}")
                )
        name = f"eval_{self.domains[0]}_{cohort}_{variant}"
        complete = self.collect(name, output, [r["sample_id"] for r in records])
        if self.rank == 0:
            good = [r for r in complete if r["status"] == "ok"]
            failures = [r for r in complete if r["status"] != "ok"]
            metrics = (
                {
                    key: sum(row["metrics"][key] for row in good) / len(good)
                    for key in good[0]["metrics"]
                }
                if good and not failures
                else None
            )
            self.save(
                name,
                dict(
                    rows=complete,
                    count=len(complete),
                    successful=len(good),
                    complete=not failures,
                    failures=failures,
                    metrics=metrics,
                    cohort=cohort,
                    variant=variant,
                    source_frame_verified=False,
                    interpretation="Experimental source-frame open-loop XY metrics; no closed-loop or 3D qualification.",
                ),
            )
            if cohort == "full_rule":
                eligible = set(
                    self.dataset(
                        self.domains[0], generation=False, evaluation=True, cohort="eligible"
                    ).sample_ids
                )
                subset = [row for row in complete if row["sample_id"] in eligible]
                if {row["sample_id"] for row in subset} != eligible:
                    raise ValueError("Eligible cohort not covered by full evaluation")
                good = [row for row in subset if row["status"] == "ok"]
                failures = [row for row in subset if row["status"] != "ok"]
                metrics = (
                    {
                        key: sum(row["metrics"][key] for row in good) / len(good)
                        for key in good[0]["metrics"]
                    }
                    if good and not failures
                    else None
                )
                self.save(
                    f"eval_{self.domains[0]}_eligible_{variant}",
                    dict(
                        rows=subset,
                        count=len(subset),
                        successful=len(good),
                        complete=not failures,
                        failures=failures,
                        metrics=metrics,
                        cohort="eligible",
                        variant=variant,
                        derived_from_same_full_rule_predictions=True,
                        source_frame_verified=False,
                    ),
                )
