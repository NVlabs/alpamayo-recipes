# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned Cosmos3-Edge MoE build, oracle, router, calibration and evaluation.

Uses qualified native20 manifests and the requested joint SFT recipe. All model
work runs inside an allocation. Production expert receipts and diagnostic smoke
artifacts are distinct; existing Qwen-era banks are never imported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA = "edge_moe_plan_v1"


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def dependency_identity():
    """Bind actual loaded native recipe, inference, preparation and Cosmos3-Edge sources."""
    import importlib.metadata
    import importlib.util
    import sys

    files = {}
    for package in ("alpamayo2_edge", "alpamayo2edge_sft"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            raise ValueError(f"Missing pinned dependency: {package}")
        for location in spec.submodule_search_locations:
            for path in sorted(Path(location).rglob("*.py")):
                if "tests" not in path.parts:
                    files[str(path.resolve())] = file_hash(path)
    for module in (
        "transformers.models.cosmos3_edge.modeling_cosmos3_edge",
        "transformers.models.cosmos3_edge.configuration_cosmos3_edge",
        "alpamayo2edge_moe.metrics",
    ):
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            raise ValueError(f"Missing Cosmos3-Edge runtime module: {module}")
        files[str(Path(spec.origin).resolve())] = file_hash(spec.origin)
    return dict(
        python=sys.version,
        files=files,
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "safetensors")
        },
    )


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_plan(raw):
    from .architecture import validate_domains

    p = copy.deepcopy(raw)
    if p.get("schema") != SCHEMA:
        raise ValueError("An explicit Cosmos3-Edge plan version is required")
    p["domains"] = list(validate_domains(p["domains"]))
    if set(p.get("experts", {})) != set(p["domains"]) or set(p.get("datasets", {})) != set(
        p["domains"]
    ):
        raise ValueError("Ordered domains must match expert and dataset registries")
    for flag, default in (("reasoning", True), ("diagnostic_only", False)):
        p.setdefault(flag, default)
        if type(p[flag]) is not bool:
            raise ValueError(f"{flag} must be explicit boolean")
    for key in ("base_checkpoint", "output_root"):
        if not isinstance(p.get(key), str) or not p[key]:
            raise ValueError(f"Missing {key}")
        p[key] = str(Path(p[key]).expanduser().resolve())
    sources = [Path(p["base_checkpoint"])]
    for domain in p["domains"]:
        p["experts"][domain] = str(Path(p["experts"][domain]).expanduser().resolve())
        sources.append(Path(p["experts"][domain]))
        data = p["datasets"][domain]
        for key in ("train_manifest", "eval_manifest"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ValueError(f"Missing {domain}.{key}")
            data[key] = str(Path(data[key]).expanduser().resolve())
            sources.append(Path(data[key]))
        data.setdefault("eval_split", "val")
        if data["eval_split"] not in ("val", "test"):
            raise ValueError("Evaluation must use an explicit held-out split")
        if p["reasoning"] and not data.get("train_labels"):
            raise ValueError(
                "Reasoning requires reviewed labels for every supervised training anchor"
            )
        if data.get("train_labels"):
            data["train_labels"] = str(Path(data["train_labels"]).expanduser().resolve())
            sources.append(Path(data["train_labels"]))
    output = Path(p["output_root"])
    if any(output == s or output.is_relative_to(s) or s.is_relative_to(output) for s in sources):
        raise ValueError("Output must be separate from every source checkpoint/manifest")
    defaults = dict(
        rank=64,
        seed=42,
        proxy_fit_per_domain=200,
        proxy_validation_per_domain=12,
        router_steps=200,
        router_learning_rate=1e-3,
        oracle_temperature=0.3,
        calibration_steps=100,
        calibration_learning_rate=1e-5,
        max_length=32768,
        top_k=2,
    )
    for key, value in defaults.items():
        p.setdefault(key, value)
    for key in (
        "rank",
        "proxy_fit_per_domain",
        "proxy_validation_per_domain",
        "router_steps",
        "calibration_steps",
        "max_length",
    ):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(p["seed"]) is not int or not 0 <= p["seed"] < 2**32:
        raise ValueError("Invalid RNG seed")
    if p["top_k"] not in (1, 2):
        raise ValueError("Routing supports top one or two slots")
    if p["max_length"] != 32768:
        raise ValueError(
            "This Cosmos3-Edge data/inference protocol fixes the token budget at 32768"
        )
    if p["calibration_steps"] < len(p["domains"]):
        raise ValueError("Calibration requires at least one complete source round")
    for key in ("router_learning_rate", "calibration_learning_rate", "oracle_temperature"):
        if (
            isinstance(p[key], bool)
            or not isinstance(p[key], (int, float))
            or not math.isfinite(p[key])
            or p[key] <= 0
        ):
            raise ValueError(f"Invalid {key}")
    return p


def choose_proxies(rows, domain, *, fit_count, validation_count, seed):
    """Select training-only, source-group-disjoint proxies without decoding media."""
    groups, seen = {}, set()
    for row in rows:
        if row["split"] != "train" or row["dataset"] != domain:
            raise ValueError("Proxy population must match its declared training domain")
        sid = row["sample_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError("Duplicate/empty proxy sample identity")
        seen.add(sid)
        group = f"{domain}:{row.get('group_id') or row['source_recording_id']}"
        groups.setdefault(group, []).append(
            dict(row, dom=domain, group_id=group, frozen_sample_id=sid)
        )
    if len(groups) < 2:
        raise ValueError("Router fitting requires at least two distinct source groups per domain")
    order = sorted(groups, key=lambda g: digest([seed, domain, g]))
    # Reserve entire groups until the held-out quota is met, leaving a fitting group.
    held, count = set(), 0
    for group in order[:-1]:
        held.add(group)
        count += len(groups[group])
        if count >= validation_count:
            break
    fit = [x for g in order if g not in held for x in groups[g]]
    val = [x for g in order if g in held for x in groups[g]]
    if len(fit) < fit_count or len(val) < validation_count:
        capacity = sum(len(items) for items in groups.values()) - fit_count
        reachable = {0: ()}
        reserved = None
        for group in order:
            for amount, subset in list(reachable.items()):
                total = amount + len(groups[group])
                if total > capacity or total in reachable:
                    continue
                reachable[total] = (*subset, group)
                if total >= validation_count:
                    reserved = reachable[total]
                    break
            if reserved is not None:
                break
        if reserved is not None:
            held = set(reserved)
            fit = [x for g in order if g not in held for x in groups[g]]
            val = [x for g in order if g in held for x in groups[g]]
    if len(fit) < fit_count or len(val) < validation_count:
        raise ValueError(
            "Insufficient group-disjoint proxies; lower the explicit quotas or add data"
        )

    def select(items, n, role):
        return [
            dict(x, role=role)
            for x in sorted(items, key=lambda x: digest([seed, x["sample_id"]]))[:n]
        ]

    return select(fit, fit_count, "fit") + select(val, validation_count, "probe")


def input_bindings(plan):
    from .prepared_dataset import manifest_bindings

    return {
        domain: {
            key: dict(sha256=file_hash(value), shards=manifest_bindings(value))
            if key.endswith("manifest")
            else file_hash(value)
            for key, value in spec.items()
            if value and (key.endswith("manifest") or key.endswith("labels"))
        }
        for domain, spec in plan["datasets"].items()
    }


class Pipeline:
    def __init__(self, plan):
        import torch

        from .composition import CheckpointReader
        from .training import checkpoint_identity, verify_expert_checkpoint

        self.plan = validate_plan(plan)
        if not torch.cuda.is_available():
            raise RuntimeError("Model work requires a CUDA GPU")
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(self.device)
        # Bind factorization and router initialization to the recorded protocol.
        # Per-clip generation resets its own matched seed later.
        torch.manual_seed(self.plan["seed"])
        if self.world > 1 and not torch.distributed.is_initialized():
            torch.distributed.init_process_group("nccl")
        self.domains = tuple(self.plan["domains"])
        self.root = Path(self.plan["output_root"])
        self.root.mkdir(parents=True, exist_ok=True)
        self.model = self.controller = None
        self.datasets = {}
        sources = {"base": checkpoint_identity(self.plan["base_checkpoint"])}
        for domain in self.domains:
            sources[domain] = verify_expert_checkpoint(
                self.plan["experts"][domain],
                domain,
                self.plan["base_checkpoint"],
                diagnostic_only=self.plan["diagnostic_only"],
            )
        inputs = input_bindings(self.plan)
        code = {f.name: file_hash(f) for f in Path(__file__).parent.glob("*.py")}
        self.identity = dict(
            schema=SCHEMA,
            plan=self.plan,
            sources=sources,
            inputs=inputs,
            code=code,
            dependencies=dependency_identity(),
        )
        self.fingerprint = digest(self.identity)
        identity_path = self.root / "identity.json"
        if identity_path.exists() and json.loads(identity_path.read_text()) != self.identity:
            raise ValueError(
                "Output directory belongs to a different Cosmos3-Edge source/code/input protocol"
            )
        if self.rank == 0:
            atomic_json(identity_path, self.identity)
        self.readers = {
            "base": CheckpointReader(self.plan["base_checkpoint"]),
            **{d: CheckpointReader(self.plan["experts"][d]) for d in self.domains},
        }

    def verify_inputs(self):
        if input_bindings(self.plan) != self.identity["inputs"]:
            raise ValueError("Frozen manifest/shard inputs changed before artifact reuse")

    def save(self, name, payload):
        import torch

        if self.rank:
            raise ValueError("Only rank zero writes complete artifacts")
        for reader in self.readers.values():
            reader.verify()
        self.verify_inputs()
        path = self.root / f"{name}.pt"
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        torch.save(dict(identity=self.fingerprint, payload=payload), tmp)
        tmp.replace(path)
        atomic_json(
            path.with_suffix(".json"),
            dict(
                identity=self.fingerprint,
                sha256=file_hash(path),
                diagnostic_only=self.plan["diagnostic_only"],
                artifact=name,
            ),
        )

    def load(self, name):
        import torch

        self.verify_inputs()
        path = self.root / f"{name}.pt"
        receipt = json.loads(path.with_suffix(".json").read_text())
        if receipt["identity"] != self.fingerprint or file_hash(path) != receipt["sha256"]:
            raise ValueError("Cosmos3-Edge artifact identity or checksum mismatch")
        item = torch.load(path, map_location="cpu", weights_only=False)
        if item["identity"] != self.fingerprint:
            raise ValueError("Cosmos3-Edge artifact belongs to another run")
        return item["payload"]

    def load_model(self, *, banks=False, state=None, checkpoint=None):
        from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator

        from .composition import install_banks
        from .training import load_edge_model

        self.verify_inputs()
        if self.model is not None:
            raise RuntimeError("Use a fresh process for each pipeline phase")
        self.model = (
            load_edge_model(
                checkpoint or self.plan["base_checkpoint"],
                recipe_root=self.plan.get("recipe_root"),
                inference_root=self.plan.get("inference_root"),
            )
            .to(self.device)
            .eval()
        )
        self.collate = Alpamayo2EdgeCollator(
            self.model.config, max_length=self.plan["max_length"], pad_to_fixed_length=False
        )
        if banks:
            self.controller = install_banks(self.model, self.load("banks")).to(self.device)
            if state:
                self.controller.restore_calibration(self.load(state)["state"])

    def dataset(self, domain, *, generation, evaluation=False):
        from .data import build_dataset

        key = (domain, generation, evaluation)
        if key not in self.datasets:
            spec = self.plan["datasets"][domain]
            self.datasets[key] = build_dataset(
                spec["eval_manifest"] if evaluation else spec["train_manifest"],
                str(self.root / "indices" / f"{domain}-{generation}-{evaluation}.sqlite"),
                spec["eval_split"] if evaluation else "train",
                self.model.config,
                labels=None if generation or evaluation else spec.get("train_labels"),
                reasoning=self.plan["reasoning"],
                generation_mode=generation,
            )
        return self.datasets[key]

    def batch(self, sample):
        from .evaluation import to_device

        return to_device(self.collate([sample]), self.device)

    def proxies(self):
        result = self.load("proxies")
        if result["domains"] != list(self.domains):
            raise ValueError("Proxy source order changed")
        return result["rows"]

    def sample(self, row, generation):
        sample = self.dataset(row["dom"], generation=generation)[row["index"]]
        if sample["sample_id"] != row["sample_id"]:
            raise ValueError("Indexed sample identity changed")
        return sample

    def collect(self, name, rows, expected_ids):
        import torch

        parts = self.root / "parts" / name
        parts.mkdir(parents=True, exist_ok=True)
        path = parts / f"{self.rank:05d}.pt"
        torch.save(dict(identity=self.fingerprint, world=self.world, rows=rows), path)
        if self.world > 1:
            torch.distributed.barrier()
        if self.rank:
            return None
        merged = []
        for rank in range(self.world):
            item = torch.load(parts / f"{rank:05d}.pt", map_location="cpu", weights_only=False)
            if item["identity"] != self.fingerprint or item["world"] != self.world:
                raise ValueError("Distributed part identity differs")
            merged.extend(item["rows"])
        by_id = {row["sample_id"]: row for row in merged}
        if len(by_id) != len(merged) or set(by_id) != set(expected_ids):
            raise ValueError("Distributed results omit, duplicate, or substitute samples")
        return [by_id[sid] for sid in expected_ids]

    def build(self):
        from .composition import build_banks
        from .data import metadata_rows

        if self.world != 1:
            raise ValueError("Bank building is a single-process stage")
        self.load_model()
        rows = []
        for domain in self.domains:
            # Supervised indexing checks that every intended CoC has been reviewed.
            training = self.dataset(domain, generation=False)
            rows.extend(
                choose_proxies(
                    metadata_rows(training),
                    domain,
                    fit_count=self.plan["proxy_fit_per_domain"],
                    validation_count=self.plan["proxy_validation_per_domain"],
                    seed=self.plan["seed"],
                )
            )
        artifact = build_banks(
            self.model,
            self.readers["base"],
            {d: self.readers[d] for d in self.domains},
            rank=self.plan["rank"],
            provenance=dict(
                freeze_fingerprint=self.fingerprint,
                diagnostic_only=self.plan["diagnostic_only"],
                reasoning=self.plan["reasoning"],
            ),
            device=self.device,
        )
        self.save("banks", artifact)
        self.save("proxies", dict(domains=list(self.domains), rows=rows))

    def oracle(self, tier):
        import torch

        from .evaluation import predict_native, sample_seed, stage1_features
        from .metrics import minade_5s

        self.load_model(banks=True, state="router_stage1" if tier == "stage2" else None)
        proxies, output = self.proxies(), []
        for i in range(self.rank, len(proxies), self.world):
            row = proxies[i]
            batch = self.batch(self.sample(row, True))
            scores, feature = [], None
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
            else:
                for slot in range(len(self.controller.slots)):
                    result = predict_native(
                        self.model,
                        batch,
                        row["sample_id"],
                        self.controller,
                        forced_routes={"stage2": ([slot], [1.0])},
                        top_k=self.plan["top_k"],
                    )
                    current = result["features"]["stage2"].float().cpu()
                    if feature is not None and not torch.equal(feature, current):
                        raise ValueError("Stage2 candidate scoring changed its generated context")
                    feature = current
                    scores.append(
                        float(
                            minade_5s(
                                result["pred_xyz"], batch["traj_data"]["ego_future_xyz"][:, -1]
                            ).item()
                        )
                    )
            if not torch.isfinite(feature).all() or not all(math.isfinite(x) for x in scores):
                raise ValueError("Nonfinite Cosmos3-Edge oracle output")
            output.append(
                dict(sample_id=row["sample_id"], feature=feature.cpu().reshape(-1), losses=scores)
            )
        rows = self.collect("oracle_" + tier, output, [r["sample_id"] for r in proxies])
        if self.rank == 0:
            self.save(
                "oracle_" + tier,
                dict(
                    rows=rows,
                    proxies=proxies,
                    objective="native_supervised_reasoning_and_trajectory_token_CE"
                    if tier == "stage1"
                    else "generated_context_best6_XY_minADE_5s",
                ),
            )

    def router(self, tier):
        import torch

        from .composition import fit_router

        if self.world != 1:
            raise ValueError("Router fitting is single-process")
        self.load_model(banks=True, state="router_stage1" if tier == "stage2" else None)
        oracle, proxies = self.load("oracle_" + tier), self.proxies()
        if oracle["proxies"] != proxies or [r["sample_id"] for r in oracle["rows"]] != [
            r["sample_id"] for r in proxies
        ]:
            raise ValueError("Oracle/proxy identities differ")
        features = torch.stack([r["feature"] for r in oracle["rows"]]).to(self.device)
        losses = torch.tensor([r["losses"] for r in oracle["rows"]], device=self.device)
        metrics = fit_router(
            self.controller,
            tier,
            features,
            losses,
            [i for i, r in enumerate(proxies) if r["role"] == "fit"],
            [i for i, r in enumerate(proxies) if r["role"] == "probe"],
            [r["group_id"] for r in proxies],
            steps=self.plan["router_steps"],
            learning_rate=self.plan["router_learning_rate"],
            temperature=self.plan["oracle_temperature"],
        )
        self.save(
            "router_" + tier, dict(state=self.controller.calibration_state(), metrics=metrics)
        )

    def calibrate(self):
        import torch

        from .composition import calibrate_cores
        from .evaluation import predict_native

        if self.world != 1:
            raise ValueError("Core calibration is single-process")
        self.load_model(banks=True, state="router_stage2")
        rows = self.proxies()

        def loss_fn(controller, row):
            observation = self.batch(self.sample(row, True))
            # Refresh routing using current generated context; supplied CoC is never a router feature.
            self.model.eval()
            predict_native(
                self.model, observation, row["sample_id"], controller, top_k=self.plan["top_k"]
            )
            for tier, (indices, weights) in list(controller.routes.items()):
                controller.select(tier, indices, weights.detach().clone())
            supervised = self.batch(self.sample(row, False))
            with controller.native_joint_precision(), torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(**supervised).loss

        metrics = calibrate_cores(
            self.controller,
            [r for r in rows if r["role"] == "fit"],
            [r for r in rows if r["role"] == "probe"],
            loss_fn,
            steps=self.plan["calibration_steps"],
            learning_rate=self.plan["calibration_learning_rate"],
            schedule_seed=self.plan["seed"],
        )
        self.save(
            "calibrated",
            dict(
                state=self.controller.calibration_state(),
                metrics=metrics,
                objective="native joint CE + flow matching; reviewed CoC retained"
                if self.plan["reasoning"]
                else "explicit trajectory-only joint objective",
                routing="observation-only stage1; current generated reasoning stage2; no reference answer routing",
                conditioning="teacher-forced reviewed text for supervised loss; generated text for inference/routing",
            ),
        )

    def evaluate(self, domain, variant):
        from .data import metadata_rows
        from .evaluation import predict_native
        from .metrics import minade_5s

        if domain not in self.domains or variant not in ("base", "expert", "moe_top1"):
            raise ValueError("Unknown Cosmos3-Edge evaluation domain/variant")
        routed = variant.startswith("moe_")
        self.load_model(
            banks=routed,
            state="calibrated" if routed else None,
            checkpoint=self.plan["experts"][domain] if variant == "expert" else None,
        )
        evaluation = self.dataset(domain, generation=True, evaluation=True)
        training_groups = {
            r.get("group_id") or r["source_recording_id"]
            for r in metadata_rows(self.dataset(domain, generation=True))
        }
        records = list(metadata_rows(evaluation))
        if (
            not records
            or any(
                r["dataset"] != domain or r["split"] != self.plan["datasets"][domain]["eval_split"]
                for r in records
            )
            or len({r["sample_id"] for r in records}) != len(records)
        ):
            raise ValueError("Evaluation population has wrong domain/split or duplicate identities")
        if any((r.get("group_id") or r["source_recording_id"]) in training_groups for r in records):
            raise ValueError("Evaluation source groups overlap training")
        rows = []
        for i in range(self.rank, len(records), self.world):
            sample = evaluation[records[i]["index"]]
            if sample["sample_id"] != records[i]["sample_id"]:
                raise ValueError("Evaluation sample substitution")
            batch = self.batch(sample)
            result = predict_native(
                self.model,
                batch,
                sample["sample_id"],
                self.controller if routed else None,
                top_k=1,
            )
            value = float(
                minade_5s(result["pred_xyz"], batch["traj_data"]["ego_future_xyz"][:, -1]).item()
            )
            if not math.isfinite(value):
                raise ValueError("Nonfinite evaluation metric; no silent filtering")
            rows.append(dict(sample_id=sample["sample_id"], minade_5s=value, trace=result["trace"]))
        complete = self.collect(f"eval_{domain}_{variant}", rows, [r["sample_id"] for r in records])
        if self.rank == 0:
            self.save(
                f"eval_{domain}_{variant}",
                dict(
                    rows=complete,
                    count=len(complete),
                    minade_5s=sum(r["minade_5s"] for r in complete) / len(complete),
                    metric="minade_5s_best6_xy_v1",
                    diagnostic_only=self.plan["diagnostic_only"],
                ),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument(
        "--mode", required=True, choices=("build", "oracle", "router", "calibrate", "eval")
    )
    parser.add_argument("--tier", choices=("stage1", "stage2"))
    parser.add_argument("--domain")
    parser.add_argument("--variant", choices=("base", "expert", "moe_top1"))
    args = parser.parse_args()
    if args.mode in ("oracle", "router") and not args.tier:
        parser.error("--tier is required")
    if args.mode == "eval" and (not args.domain or not args.variant):
        parser.error("--domain and --variant are required")
    run = Pipeline(json.loads(Path(args.plan).read_text()))
    if args.mode in ("oracle", "router"):
        getattr(run, args.mode)(args.tier)
    elif args.mode == "eval":
        run.evaluate(args.domain, args.variant)
    else:
        getattr(run, args.mode)()


if __name__ == "__main__":
    main()
