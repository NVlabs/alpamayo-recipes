# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run one reproducible MoE phase inside an existing GPU allocation."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument(
        "--mode",
        choices=["build", "oracle", "router", "calibrate", "select", "eval"],
        required=True,
    )
    p.add_argument("--tier", choices=["stage1", "stage2"])
    p.add_argument("--variant", choices=["base", "expert", "moe_top1"], default="moe_top1")
    p.add_argument("--cohort", choices=["eligible", "full_rule"], default="full_rule")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan.get("reasoning") is not False:
        raise ValueError(
            "This recipe CLI currently supports the trajectory-only protocol; set reasoning=false"
        )
    from .trajectory import TrajectoryPipeline

    pipeline = TrajectoryPipeline(plan)
    try:
        if args.mode in ("oracle", "router"):
            if not args.tier:
                p.error("--tier is required for oracle/router")
            getattr(pipeline, args.mode)(args.tier)
        elif args.mode == "eval":
            pipeline.evaluate_cohort(args.variant, args.cohort)
        else:
            getattr(pipeline, args.mode)()
    finally:
        import torch

        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
