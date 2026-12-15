# SPDX-License-Identifier: Apache-2.0
"""Run one eight-GPU PAI benchmark in a fresh, private output directory."""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

RECIPE = Path(__file__).resolve().parents[1]
Z2 = "configs/deepspeed/zero2.json"
Z3 = "configs/deepspeed/zero3.json"
PERSIST = "configs/deepspeed/zero3_persistent.json"
LEAF = "configs/deepspeed/zero3_persistent_leaf28.json"


@dataclass(frozen=True)
class Profile:
    ds: str = Z3
    mb: int = 1
    vision: bool = False
    rope: bool = False
    trajectory: bool = False
    workers: int = 4
    persistent: bool = False
    tail: int = 0
    handoff: bool = False


combined = Profile(ds=PERSIST, vision=True)
zero2 = Profile(ds=Z2, mb=4, vision=True)
p0 = replace(zero2, rope=True, trajectory=True)
workers8 = replace(p0, workers=8)


def cumulative_profiles():
    """Real PAI sweep. The persistent-worker control branches off at 02."""
    eight = Profile(workers=8)
    prefetch = replace(eight, tail=9)
    async_loader = replace(prefetch, handoff=True)
    resident = replace(async_loader, ds=PERSIST)
    vision = replace(resident, vision=True)
    two = replace(vision, mb=2)
    leaf = replace(two, ds=LEAF)
    four = replace(leaf, mb=4)
    stage2 = replace(four, ds=Z2)
    rope = replace(stage2, rope=True)
    return {
        "00_stock": Profile(),
        "01_w6": Profile(workers=6),
        "02_w8": eight,
        "03_persistent": replace(eight, persistent=True),
        "04_prefetch": prefetch,
        "05_handoff": async_loader,
        "06_resident": resident,
        "07_vision": vision,
        "08_mb2": two,
        "09_leaf": leaf,
        "10_mb4": four,
        "11_zero2": stage2,
        "12_rope": rope,
        "13_final": replace(rope, trajectory=True),
    }


CASES = {
    "baseline": Profile(),
    "persist": Profile(ds=PERSIST),
    "vision": Profile(vision=True),
    "combined": combined,
    "mb2": replace(combined, mb=2),
    "leaf28": replace(combined, mb=2, ds=LEAF),
    "mb4": replace(combined, mb=4, ds=LEAF),
    "zero2": zero2,
    "mrope": replace(zero2, rope=True),
    "trajectory": replace(zero2, trajectory=True),
    "workers4": p0,
    "workers6": replace(p0, workers=6),
    "workers8": workers8,
    "persistent_workers": replace(workers8, persistent=True),
    "prefetch": replace(workers8, tail=9),
    "async": replace(workers8, tail=9, handoff=True),
    **cumulative_profiles(),
}


def overrides(case):
    profile = CASES[case]
    return [
        f"trainer.deepspeed={profile.ds}",
        f"trainer.per_device_train_batch_size={profile.mb}",
        f"trainer.gradient_accumulation_steps={8 // profile.mb}",
        f"joint_preprocessing.grouped_vision_sdpa={str(profile.vision).lower()}",
        f"joint_preprocessing.cache_mrope={str(profile.rope).lower()}",
        f"joint_preprocessing.fast_trajectory={str(profile.trajectory).lower()}",
        f"trainer.dataloader_num_workers={profile.workers}",
        f"trainer.dataloader_persistent_workers={str(profile.persistent).lower()}",
        f"trainer.cross_epoch_prefetch_batches={profile.tail}",
        f"trainer.async_epoch_handoff={str(profile.handoff).lower()}",
    ]


def smi(query):
    return subprocess.check_output(
        ["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"], text=True
    ).strip()


def check_idle():
    devices = smi("gpu=index,utilization.gpu,memory.used").splitlines()
    if len(devices) != 8 or smi("compute-apps=pid"):
        raise RuntimeError("Expected eight idle GPUs without active compute processes")
    for row in devices:
        _, busy, used = map(int, row.split(","))
        if busy or used > 32:
            raise RuntimeError(f"GPU in use (index, busy %, MiB): {row}")


def cpu_ticks():
    fields = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(fields), fields[3] + fields[4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pai", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--steady", action="store_true", help="time updates 7 through 18")
    modes.add_argument("--trace", type=int, metavar="START", help="profile three consecutive steps")
    modes.add_argument("--gradients", action="store_true", help="inspect one ZeRO-2 update")
    parser.add_argument("--audit", action="store_true", help="fingerprint consumed frames")
    parser.add_argument(
        "--export-final",
        action="store_true",
        help="export model weights after a full run for separate evaluation",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.export_final and (args.steady or args.trace is not None or args.gradients):
        parser.error("--export-final requires a full 69-update run")
    if args.trace is not None and not 2 <= args.trace <= 67:
        parser.error("capture must fit within the 69-step PAI schedule after warmup")
    if args.gradients and CASES[args.case].ds != Z2:
        parser.error("gradient diagnostics support ZeRO-2 only")
    out = args.output.resolve()
    start, count = (7, 12) if args.steady else (1, 1 if args.gradients else 69)
    if args.trace:
        start, count = args.trace, 3
    env = os.environ.copy()
    env.update(
        EDGE_BENCH_DIR=str(out),
        EDGE_BENCH_START=str(start),
        EDGE_BENCH_STEPS=str(count),
        EDGE_BENCH_STOP_STEP=str(start + count - 1),
        EDGE_BENCH_CAPTURE_START=str(args.trace or 0),
        EDGE_BENCH_CAPTURE_ARM_DELAY_MS="1000",
        EDGE_CHECK_GRADIENTS=str(int(args.gradients)),
        EDGE_AUDIT_FRAMES=str(int(args.audit)),
        EDGE_EXPORT_FINAL=str(int(args.export_final)),
        TOKENIZERS_PARALLELISM="false",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    env["EDGE_BENCH_EXPERT_LEAF"] = str(int(CASES[args.case].ds == LEAF))
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=8",
        str(RECIPE / "benchmark/entry.py"),
        "--config-path",
        "pkg://alpamayo2edge_sft/configs",
        "--config-name",
        "sft_joint_h20",
        f"model.pretrained_model_name_or_path={args.model.resolve()}",
        f"data.train_dataset.local_dir={args.pai.resolve()}",
        f"data.val_dataset.local_dir={args.pai.resolve()}",
        f"paths.output_dir={out}/training",
        f"hydra.run.dir={out}/hydra",
        "trainer.eval_strategy=no",
        "trainer.eval_on_start=false",
        "trainer.save_strategy=no",
        *overrides(args.case),
    ]
    if args.trace:
        command = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "--flush-on-cudaprofilerstop=false",
            f"--output={out}/steps",
            *command,
        ]
    if args.dry_run:
        print(json.dumps(command, indent=2))
        return
    if not args.model.is_dir() or not (args.pai / "clip_index.parquet").is_file():
        parser.error("provide a local model directory and a prepared PAI directory")
    check_idle()
    out.mkdir(parents=True, mode=0o700)
    mode = (
        "trace"
        if args.trace
        else "gradients"
        if args.gradients
        else "steady"
        if args.steady
        else "full"
    )
    (out / "case.json").write_text(
        json.dumps({"case": args.case, "mode": mode, "audit": args.audit})
    )
    with (out / "train.log").open("w") as log, (out / "hardware.jsonl").open("w") as hw:
        job = subprocess.Popen(command, env=env, cwd=RECIPE, stdout=log, stderr=subprocess.STDOUT)
        try:
            while job.poll() is None:
                now = time.time_ns()
                gpu = [
                    list(map(int, line.split(",")))
                    for line in smi("gpu=index,utilization.gpu,memory.used").splitlines()
                ]
                hw.write(json.dumps({"ns": now, "gpu": gpu, "cpu": cpu_ticks()}) + "\n")
                hw.flush()
                time.sleep(1)
        finally:
            if job.poll() is None:
                job.terminate()
            job.wait()
    if job.returncode:
        raise SystemExit(f"Training failed ({job.returncode}). See {out / 'train.log'}")
    (out / "complete").touch()


if __name__ == "__main__":
    main()
