# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render one publication-style horizontal-bar figure for each evaluation domain."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--metrics", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
summary = json.loads(args.metrics.read_text())
args.output.mkdir(parents=True, exist_ok=True)
models = ["base", "expert", "moe"]
labels = ["Alpamayo base", "Off-road expert", "MoE top-1"]
# Match the reference's neutral base/expert bars and single green MoE bar.
colors = ["#858585", "#454545", "#73a11f"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)

for domain, stem, title, note in [
    (
        "tartan",
        "01_tartan_comparison",
        "Off-road trajectory prediction on TartanDrive 2.0",
        "Includes SFT checkpoint-selection subset; experimental source frame; offline trajectory metric.",
    ),
    (
        "pai",
        "02_pai_comparison",
        "On-road trajectory prediction on PAI",
        "Official validation clips; offline trajectory metric.",
    ),
]:
    values = [summary["metrics"][domain][model] for model in models]
    successful = summary["matched_successful"][domain]
    requested = summary["populations"][domain]
    count = (
        f"{successful:,} validation observations"
        if successful == requested
        else f"{successful:,}/{requested:,} matched validation observations"
    )
    fig = plt.figure(figsize=(12, 6.1), facecolor="white")
    ax = fig.add_axes([250 / 1200, 132 / 610, 800 / 1200, 326 / 610])
    ax.barh(range(3), values, color=colors, height=0.48, edgecolor="none")
    ax.set_ylim(2.6, -0.4)
    ax.set_xlim(0, max(values) * 1.14)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=9, labelsize=13, colors="#555555")
    for index, (label, value) in enumerate(zip(labels, values)):
        ax.text(
            -198 / 800,
            index,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=16,
            color="black",
            clip_on=False,
        )
        ax.annotate(
            f"{value:.4f}",
            (value, index),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=16,
            fontweight="bold",
            annotation_clip=False,
        )
    ax.set_xlabel("Best-of-six XY minADE at 5 seconds (m)", fontsize=15, labelpad=16)
    fig.text(52 / 1200, 0.94, title, ha="left", va="top", fontsize=21, fontweight="bold")
    fig.text(
        52 / 1200,
        0.855,
        f"Alpamayo 2 Edge · {count} · lower is better",
        ha="left",
        va="top",
        fontsize=14,
        color="#555555",
    )
    fig.text(52 / 1200, 0.035, note, ha="left", va="bottom", fontsize=12, color="#555555")
    for extension in ("png", "svg", "pdf"):
        path = args.output / f"{stem}.{extension}"
        fig.savefig(path, dpi=200, facecolor="white")
        if extension == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )
    plt.close(fig)
    print(json.dumps({"figure": stem, "domain": domain, "models": models, "minade_m": values}))
