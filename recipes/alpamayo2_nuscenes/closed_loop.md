# Closed-loop evaluation with AlpaSim

Use this exercise after the [open-loop nuScenes comparison](README.md). In AlpaSim,
a controller follows the selected trajectory, the simulator advances the ego vehicle
and the renderer supplies new observations. Reusing a sequence of logged images after
a steering change would leave the next image independent of the action.

This example uses a **reconstructed PhysicalAI-AV scene and the released drivers**.
The nuScenes Parquet index contains neither scene geometry nor a renderer. The
commands below do not evaluate the nuScenes fine-tunes.

## Drive the same scene with Edge and Super

Use [AlpaSim at 8f5b894](https://github.com/NVlabs/alpasim/tree/8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d).
Complete its [setup and tutorial](https://github.com/NVlabs/alpasim/blob/8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d/docs/TUTORIAL.md)
first, including Docker, GPU access, the renderer, the public scene and both
checkpoint downloads. The [six-camera preset](https://github.com/NVlabs/alpasim/blob/8f5b8941db56cf3aaaa6bfdb5f5a565ed35fc90d/src/wizard/configs/exp/presets/alpamayo2_comparison_6cam.yaml)
runs the drivers offline. Verify that their containers can read the model cache.

Start in `recipes/alpamayo2_nuscenes`. This Bash example runs the drivers sequentially.
The one-GPU topology shares memory between the renderer, physics and driver. For
a larger machine use `topology=8gpu_alpamayo_eval` to separate the renderer from
the model. Check the generated topology and available GPU memory first.

```bash
export ALPASIM=/path/to/alpasim
export ALPASIM_RUNS="$PWD/outputs/closed-01"
mkdir -p "$ALPASIM_RUNS"
clip=clipgt-01d503d4-449b-46fc-8d78-9085e70d3554
printf '%s@t0=AUTO\n' "$clip" > "$ALPASIM_RUNS/scenes.txt"

(
  set -e
  cd "$ALPASIM"
  for driver in alpamayo2_edge alpamayo2; do
    uv run alpasim_wizard deploy=local topology=1gpu driver="$driver" \
      +exp/presets=alpamayo2_comparison_6cam \
      "scenes.clip_ids=[$clip]" \
      runtime.simulation_config.n_rollouts=1 \
      runtime.simulation_config.force_gt_duration_us=2200000 \
      driver.model.num_trajectory_samples=1 \
      driver.model.plan_microbatch_size=null \
      driver.model.trajectory_selection.strategy=ALWAYS_FIRST \
      wizard.log_dir="$ALPASIM_RUNS/$driver"
  done
)
```

Append `wizard.run_method=NONE` for configuration generation only. Use new output
directories for actual runs. Inspect the resolved configurations before comparing
drivers. Both should have the six cameras from the preset, no route guidance,
2.2 s of ground-truth warm-up, 100 ms camera intervals, one candidate and one
rollout per scene. Each model keeps its own history schedule. The preset normally
selects among multiple plans. The overrides above remove that selection variable
and disable plan microbatching, which the Edge driver does not support.

## Compare coverage before event rates

```bash
.venv/bin/python -m a2_nuscenes.closed_loop \
  --scenes "$ALPASIM_RUNS/scenes.txt" \
  --edge "$ALPASIM_RUNS/alpamayo2_edge/aggregate/results-summary.json" \
  --super "$ALPASIM_RUNS/alpamayo2/aggregate/results-summary.json"
```

The [comparison](a2_nuscenes/closed_loop.py) accepts one rollout per requested scene
key. It reports completion per driver, lists missing or failed simulations, and
averages the simulator's at-fault collision flag, off-road flag and clipped relative
progress on common completed scenes. A completed rollout with a driving failure
stays in the denominator. A simulator error has no measured outcome. An empty
intersection yields no means. Duplicate keys stop the comparison.

For a suite, freeze the exact requested keys including policy start times before
launch. Use matching clip lists or suite configurations in both runs. Inspect
`rollouts/**/metrics.parquet`, videos and driver logs. Check that aggregation ran
after the last rollout. Record route rejections, warm-up events, when the vehicle
leaves the scoring corridor and whether scoring stopped before the simulation did.
Keep whole-rollout events separate from corridor-limited metrics. Compare progress
alongside infractions so a stationary policy cannot appear successful on collision
rate alone. One scene is an integration test.

## Testing a different camera rig

For a new reconstruction, validate poses, time offsets, calibration, object tracks
and rendered frames against the recorded drive first. Compare plans at recorded
poses with matched seeds to separate rendering changes from feedback effects.
After takeover, form every new history from simulated poses and newly rendered
images. If the renderer provides calibrated pinholes, adapt the source names and
intrinsics for the [ray map](a2_nuscenes/virtual120.py) and keep the same crop,
slot order, timing, missing-pixel fill and hood handling as in training. Skip
reprojection when the renderer already provides the target views.

Loading a tuned checkpoint also requires a compatible driver, tokenizer, image
preprocessing and prompt. Verify a recorded-pose replay before comparing rollouts.
Report any differences in navigation, reasoning, plan selection, traffic behavior
or controller settings. These controls can change the outcome independently of
model weights.
