# Alpamayo 2 Edge for Robotics SFT

Supervised fine-tuning of the waypoint prediction of
[Alpamayo 2 Edge for Robotics](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics) for its
embodiment `indoor`: a robot that follows a route described in words. Training uses the
model's inference package, `alpamayo2_edge_robotics`, and its rendering library,
`a2e_robotics_rendering`. Both come from the inference repository of the model, which
`pyproject.toml` pins to one commit. The recipe goes from episodes in the
[LeRobot](https://github.com/huggingface/lerobot) dataset format to a checkpoint that the
inference package loads.

The inference repository is
[NVlabs/alpamayo2-edge-robotics](https://github.com/NVlabs/alpamayo2-edge-robotics). This
recipe is pinned to its commit `adf1ead9a2a80f2826e00979bf51830a35ddf878`, in `pyproject.toml` and
`uv.lock`: a file or folder of the inference repository that this page names is the one of
that commit.

## Who this is for, and the path

The recipe is for fine-tuning the released checkpoint on your own episodes: a robot with a
camera that looks ahead, an instruction for every episode, and the poses of the robot along
the route. An episode ends where the robot should stop. The
[example](#the-example-a-unitree-g1-in-matterport3d-scenes), a Unitree G1 in Matterport3D
scenes, goes the same path from step 2 on. In place of step 1 its frames are rendered, which
needs GPUs.

| Step                                                                                      | What it needs                                                                                                                                       | Time, where it was measured                                                                                                                                                                      |
| ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1. [Your episodes as a LeRobot v3.0 dataset](#1-write-your-episodes-as-a-lerobot-dataset) | The LeRobot library; a camera frame and a waypoint label for every row, an instruction for every episode                                            | Depends on your data. The script of step 1 wrote 20 episodes with 386 frames of 1280 x 720 in 1 minute                                                                                           |
| 2. [Prepare](#2-prepare-the-training-folder)                                              | CPUs, once for a dataset                                                                                                                            | Under a minute for the example (1,992 episodes, 83,974 frames of 1280 x 720 stored as images); about 7 minutes in 8 processes for a copy stored as video; both on Intel Xeon Platinum 8375C CPUs |
| 3. [Train](#train)                                                                        | One GPU for the smoke test, one node with eight for the run; for the run at least 1,024 samples, which are the rows and five more for every episode | 22 s for an update on eight H100 GPUs: about 12 hours for the 2,000 updates of the defaults                                                                                                      |
| 4. [Export](#export)                                                                      | The output of the training and the released checkpoint                                                                                              | Half a minute on CPUs, with 5.5 GiB of memory                                                                                                                                                    |
| 5. [Evaluate](#evaluation)                                                                | The simulator setup of the inference repository; two GPUs for 20 episodes, eight for a split                                                        | Minutes for 20 episodes; the README of the evaluation gives the times                                                                                                                            |

Steps 1 and 2 run on CPUs and need no checkpoint: step 1 in an environment with the LeRobot
library, step 2 in the environment of [Installation](#installation).
[Prepare the checkpoint](#prepare-the-checkpoint) comes before step 3.

## What is trained

A row of an episode is one navigation pose of the robot with the frame its camera sees there,
and every row is a training sample. Its input is the prompt the inference package builds for a
prediction: the instruction, the frame of the row and up to seven earlier frames of the
episode. Its label is the eight waypoints `[forward_m, left_m, yaw_rad]` that lead from the row
over the next eight rows. The path ends at the last row of the episode: later waypoints repeat
that pose, and the label of the last row is all zeros, which the policy reads as stop. That
row teaches the stop, one row of about 33 in the median episode of the example, so the last
row of every episode is a sample five more times.

The objective is the flow-matching loss of the action expert on the normalized waypoints. It
reaches the vision tower, the projector, the language model and the action expert, and all of
them are trained. Sixteen tensors lie outside its reach and are frozen. There is no text
objective and no validation set: the measure of a run is the
[closed-loop evaluation](#evaluation). Configuration uses [Hydra configs](./configs/).

## Installation

Use x86_64 Linux, Python 3.12, [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
and NVIDIA GPUs with BF16 support. The smoke test of [Train](#train) needs one GPU, the run
of this recipe one node with eight. [On several nodes](#on-several-nodes) says what a run on
more nodes needs.

- On one GPU the whole optimizer state lies on that GPU. On eight GPUs with the defaults,
  four samples per forward pass, the first process reserved 59 GiB of the 80 GB of its H100.
- `nvcc` must be on `PATH`, or `CUDA_HOME` must name the folder of the CUDA toolkit. On a
  machine with GPUs and without it, `import deepspeed` stops with `MissingCUDAException`.

```bash
export WORK_DIR=/path/to/your/workspace
export REPO_DIR="$WORK_DIR/alpamayo-recipes"
git clone https://github.com/NVlabs/alpamayo-recipes.git "$REPO_DIR"
cd "$REPO_DIR/recipes/alpamayo2edge_robotics_sft"
uv venv "$WORK_DIR/envs/alpamayo2edge_robotics_sft" --python 3.12
source "$WORK_DIR/envs/alpamayo2edge_robotics_sft/bin/activate"
uv sync --active --locked --extra flash
python -c "import torch, deepspeed, flash_attn; print('CUDA:', torch.cuda.is_available())"
```

- The `flash` extra installs FlashAttention 2.8.3 from its prebuilt wheel for PyTorch 2.8 and
  CUDA 12.
- Keep the complete checkout: uv installs the repository's shared package from `src/`.
- After an interrupted installation, remove the folder of the environment and, in the folder
  of the recipe, run the commands again from `uv venv`. An interrupted `uv sync` can leave a
  package with only a part of its files, and a repeated `uv sync` does not complete it: it
  installs the packages that are missing and leaves the others as they are.

The commands of the next sections use these folders. Keep them outside the checkout:

```bash
export MODEL_DIR="$WORK_DIR/checkpoints/Alpamayo2-Edge-Robotics"  # the released checkpoint
export DATASET_DIR="$WORK_DIR/data/dataset"          # the episodes, a LeRobot v3.0 dataset
export PREPARED_DIR="$WORK_DIR/data/prepared"        # written by the prepare step
export OUTPUT_DIR="$WORK_DIR/outputs"                # the training runs
export EXPORT_DIR="$WORK_DIR/export/Alpamayo2-Edge-Robotics-SFT"  # written by the export
```

## Prepare the checkpoint

The model repository on Hugging Face is not gated: there is no access to request, and a login,
with `hf auth login` or an `HF_TOKEN`, is optional. Download it at a fixed revision, about
5.3 GB:

```bash
hf download nvidia/Alpamayo2-Edge-Robotics \
  --revision 633166207f038c0f2f986b98bb2237e081f07c0d --local-dir "$MODEL_DIR"
```

The recipe trains the embodiment named by `embodiment`. The name must be one of the
`embodiment_names` in the `config.json` of the checkpoint, and its waypoints must be spaced
along the path, not in time.

## Data format

The recipe trains from a local folder in the LeRobot dataset format v3.0: `meta/info.json`,
the rows in the parquet files below `data`, the episodes in `meta/episodes`, the instructions
in `meta/tasks.parquet`, and the video files of a camera that is stored as video. A dataset
on the Hugging Face Hub is downloaded first; the recipe does not download. What a dataset
must hold:

| Part                                     | What the recipe reads                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Camera                                   | One feature of dtype `video` or `image`, of any size, one frame for every row. A dataset with several is given `--camera KEY`. Video is 8-bit `yuv420p` or `yuv444p`, in limited or full range, in a codec PyAV decodes, such as AV1 in MP4. An `image` feature holds the bytes of an image file in every row, in a format Pillow opens, and they are copied as they are; the frames of the example are JPEG images. The inference package resizes every frame of a prompt to between 64 and 256 visual tokens of 32 x 32 pixels, near its aspect ratio: a 1280 x 720 frame is shown at 672 x 384, the oldest frames of a long prompt at down to 384 x 192. |
| `action`                                 | float32 of shape `[24]`: the label of the row, eight waypoints `[forward_m, left_m, yaw_rad]` in the frame of the row: x forward, y left, yaw positive to the left. Waypoint `k`, for `k` from 1 to 8, is the pose of the robot `k` rows later; past the end of the episode it repeats the pose of the last row. In the last row, where the robot stops, all 24 values are zero. The prepare step stores the labels as they are: it refuses values that are not finite, and does not check what the labels say. `names` is null or 24 names that end in `forward_m`, `left_m`, `yaw_rad`, waypoint after waypoint.                                          |
| Rows                                     | The rows of an episode follow the route in the order of `frame_index`, which counts from 0, and the last row is where the robot stops. They are spaced along the path, not in time: in the example a row lies a median of 0.12 m after the row before it, 95% of them within 0.38 m, and the eighth waypoint a median of 1.0 m ahead; 8% of the rows turn in place, by 15 degrees in the median. [Step 1](#1-write-your-episodes-as-a-lerobot-dataset) chooses such rows from a log. `fps` only places the frames in the video files; `timestamp` is `frame_index / fps`.                                                                                   |
| Task                                     | One instruction for every episode: all rows of an episode have one `task_index`, and its text in `meta/tasks.parquet` is not empty. Episodes may share an instruction.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `stop`, optional                         | bool. The summary of the prepare step counts the episodes in which no row is flagged, so an episode that was written without its stop shows there. The labels do not depend on it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `meta/source_episodes.parquet`, optional | The columns `episode_index` and `episode_id` name the episodes; an id must be one file name. Without the file, or when the file has no column `episode_id`, an episode is named `episode_` with its index in six digits and no column of the file is read. The other columns of the file, such as `scene`, are never read.                                                                                                                                                                                                                                                                                                                                  |
| Everything else                          | Other features, such as `observation.state`, the statistics in `meta/stats.json` and other columns are not read.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |

The prepare step refuses a dataset that contradicts itself or that could be read in more than
one way. It stops with one sentence, which names the episode, the file or the key:

- Another format: `has the LeRobot format 'v2.1'; only v3.x is read`.
- No label: `The action feature has the shape [7]; a label is [24]: 8 waypoints [forward_m,
  left_m, yaw_rad]`, or names of another layout: `The action feature names its value 1 ...`.
  An action that is null, or a value of it that is null, NaN or infinite: `Episode ..., row 3:
  its action holds a value that is not a finite number`. Actions of unequal length: `The rows
  of the column action do not hold the same number of values`.
- No camera, `The dataset has no feature of dtype video or image`, or several and none named:
  `The dataset has 2 features of dtype video or image, [...]: name the camera with --camera`.
- No single instruction: `Episode ... has the tasks [0, 1]: an episode has one task, and the
  text of the task in meta/tasks.parquet is not empty`; `its rows have the task ..., and
  meta/episodes lists as its tasks ...`; `task_index must count the rows from 0, as LeRobot
  writes the tasks and reads their text`.
- Rows that do not count: `frame_index must count its 12 rows from 0, and timestamp must be
  frame_index / 2`; `Episode ... has 12 rows, and meta/episodes says 13`; `The data files and
  meta/episodes do not hold the same episodes`; an episode that `meta/episodes` lists twice,
  or that a `meta/source_episodes.parquet` with the column `episode_id` lists twice; a
  column `stop` or `timestamp` that one data file has and another has not.
- Frames that are not those of the rows. Row `k` of an episode is the frame at
  `from_timestamp + k / fps` of its video file, and every frame of a file is the frame of one
  row: `Episode ..., row 0: its frame is at 4.000000 s of ..., and the video has its next
  frame at 3.500000 s`; `... has a frame at 178.000000 s that is of no episode`.
- A video that is not converted: `... has the pixel format yuv420p10le: encode the video as
  yuv420p or yuv444p`. A row of an image camera that `holds no encoded image`.
- An episode id that `cannot name a frames file`.

## Fine-tune on your own data

### 1. Write your episodes as a LeRobot dataset

An episode is one route with one instruction, and it ends at the row where the robot should
stop: the label of its last row is the stop. Cut a log there, not while the robot still walks.

**Choose the rows.** A label counts in rows, not in seconds: waypoint `k` is the pose `k` rows
later, so the spacing of your rows is the spacing of the waypoints the model learns. A log
sampled in time has many frames from one row to the next. `choose_rows` of the script below
keeps the first frame, then every frame at which the robot has moved 0.15 m or turned 15
degrees since the frame kept before it, and the last frame. These are the amounts of the
example: its rows that move lie a median of 0.15 m apart, and its rows that turn in place
turn by 15 degrees in the median. Stay near them. The recipe uses the action normalization of
the checkpoint as it is (`action_mean` and `action_std` in its `config.json`), and the
[evaluation](#evaluation) turns every step from one waypoint to the next into 0.25 m forward
or a turn of 15 degrees, whichever is closer. A row for every frame of a camera at 30 frames
per second, with the robot at 0.5 m/s, puts the eighth waypoint 0.13 m ahead, where the
example has its first.

**Install the LeRobot library** in an environment of its own, and put the rendering library
on `PYTHONPATH`: it is the folder `rendering` of the inference repository and needs only
numpy and PyYAML. The script below was run with lerobot 0.7.0.

```bash
uv venv "$WORK_DIR/envs/lerobot" --python 3.12
source "$WORK_DIR/envs/lerobot/bin/activate"
uv pip install "lerobot[dataset]==0.7.0"
export PYTHONPATH=/path/to/the/inference/repository/rendering
```

**Write the dataset.** `episodes` stands for your data. Each episode has `frames`, the
camera frames as uint8 RGB arrays; `x`, `y` and `yaw`, arrays with the planar pose of the
robot at every frame; and `instruction`.

```python
import os

import numpy as np
from a2e_robotics_rendering.conventions import planar_to_world
from a2e_robotics_rendering.labels import waypoints_from_poses
from lerobot.configs import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def choose_rows(x, y, yaw, step_m=0.15, turn_rad=np.radians(15.0)):
    """Return the frames of a log that become rows: spaced along the path, not in time."""
    rows = [0]
    for frame in range(1, len(x)):
        moved = np.hypot(x[frame] - x[rows[-1]], y[frame] - y[rows[-1]])
        turned = abs((yaw[frame] - yaw[rows[-1]] + np.pi) % (2.0 * np.pi) - np.pi)
        if moved >= step_m or turned >= turn_rad:
            rows.append(frame)
    if rows[-1] != len(x) - 1:
        rows.append(len(x) - 1)  # the frame at which the robot has stopped
    return np.array(rows)


features = {
    "observation.images.front": {
        "dtype": "video",
        "shape": (720, 1280, 3),  # height, width, channels of your frames
        "names": ["height", "width", "channels"],
    },
    "action": {
        "dtype": "float32",
        "shape": (24,),
        "names": [
            f"waypoint_{number}_{value}"
            for number in range(1, 9)
            for value in ("forward_m", "left_m", "yaw_rad")
        ],
    },
    # Optional: the prepare step counts the episodes in which no row is flagged.
    "stop": {"dtype": "bool", "shape": (1,), "names": ["stop"]},
}
dataset = LeRobotDataset.create(
    "local/my_episodes",
    fps=2,
    features=features,
    root=os.environ["DATASET_DIR"],  # the folder must not exist yet
    rgb_encoder=RGBEncoderConfig(crf=12),  # the quality measured below; the default is 30
)
for episode in episodes:
    # Take every frame instead when your frames are spaced along the path already.
    kept = choose_rows(episode.x, episode.y, episode.yaw)
    # x and y in metres; yaw in radians from the +x axis to where the robot faces,
    # counter-clockwise seen from above.
    position, rotation = planar_to_world(episode.x[kept], episode.y[kept], episode.yaw[kept], 0.0)
    stop = np.arange(len(kept)) == len(kept) - 1
    for row, frame in enumerate(kept):
        label = waypoints_from_poses(position, rotation, stop, row)
        dataset.add_frame(
            {
                "observation.images.front": episode.frames[frame],
                "action": label.astype(np.float32).reshape(24),
                "stop": stop[row : row + 1],
                "task": episode.instruction,
            }
        )
    dataset.save_episode()
dataset.finalize()
```

**The labels.** `a2e_robotics_rendering.labels.waypoints_from_poses(positions, rotations,
stop, row)` labels one row of an episode with the poses of the rows after it, and returns
float64 of shape `(8, 3)`:

- `positions`, shape `(N, 3)`: the ground point of the robot at every row in a world frame
  with y up, in metres. The heights are not used.
- `rotations`, shape `(N, 4)`: unit quaternions `[x, y, z, w]` that take a vector from the
  frame of the body to the world frame. A body looks along its own -z, with +y up and +x to
  the right. Only the heading on the ground is used.
- `stop`, shape `(N,)`: the path ends at the first row that is flagged, or at the last row
  when none is. Later waypoints hold the pose of that row, and the label of a row at or after
  it is all zeros.
- Waypoint `k`, for `k` from 1 to 8, is the pose `k` rows after `row` as
  `[forward_m, left_m, yaw_rad]` in the frame of `row`: x forward, y left, yaw positive to the
  left and in `[-pi, pi)`.

A robot that reports planar poses needs no quaternions:
`a2e_robotics_rendering.conventions.planar_to_world(x, y, yaw, ground_height)` returns the
positions and rotations for `x`, `y` in metres on a ground plane with z up and `yaw` in
radians. `yaw` is the angle from the +x axis of the frame of `x` and `y` to the direction the
robot faces, counter-clockwise seen from above: at `yaw` 0 the robot faces +x. With another
zero of `yaw`, such as that of a compass, a robot that walks ahead is labelled as walking
sideways. The label does not change when that whole frame is moved or turned, so its origin
and the direction of its axes are yours.

### 2. Prepare the training folder

Once for a dataset, on CPUs, in the environment of [Installation](#installation):

```bash
python -m alpamayo2edge_robotics_sft.prepare \
  --dataset "$DATASET_DIR" --out "$PREPARED_DIR"
```

The command prints one JSON line with the number of episodes, of rows, and of episodes in
which no row is flagged `stop`. The images of a camera stored as images are copied in one
process, and `--workers` applies to video only: video is decoded `--workers N` files at a
time, each in a process that takes one CPU, by default as many as the CPUs it may use and at
most 8. The prepared folder is the same, byte for byte, for any number of them, and it was
the same with PyAV 15.1 and 19.0.

For a trial of the whole path on a small part of a dataset, prepare its first episodes:

```bash
python -m alpamayo2edge_robotics_sft.prepare \
  --dataset "$DATASET_DIR" --out "$PREPARED_DIR-trial" --episodes 20
```

The prepared files of these episodes are the same, byte for byte, as when the whole dataset
is prepared. The rows and the metadata of every episode are still checked, and of the video
files only the frames up to the last of these episodes are decoded. Train on the trial folder
with the smoke test of [Train](#train) and `data.prepared_dir="$PREPARED_DIR-trial"`: the run
with the defaults needs at least 1,024 samples, and the first 20 episodes of the example give
486.

The command stops with a message for a dataset of the list in [Data format](#data-format),
and when `--out` exists and is not empty, or is a mount point or the working folder. After
such a stop `--out` holds nothing of the command, so the corrected command can name the same
folder. Two commands that name the same `--out` cannot both succeed, and the one that stops
leaves the folder of the other as it is. A command that is killed leaves a folder beside
`--out`, named like it with `.prepare-` and a random number after it: delete it.

The prepared folder holds:

- `episodes.jsonl`: the id, the instruction and the number of rows of every episode.
- `waypoints.npy`: the label of every row, float32 `(rows, 8, 3)`.
- `frames/<episode_id>.jpegs`: the encoded images of the rows of an episode, one after the
  other in one file.
- `frame_spans.npy`: int64 `(rows, 2)`, the bytes of that file at which the image of a row
  begins and ends.
- `manifest.json`, which is written last: a folder without it is refused by the training.

These files are read from the folder itself: a symbolic link in place of one of them or of
the folder `frames/` is refused. The prepared folder may be given through a symbolic link.

### 3 to 5. Train, export, evaluate

Go on with [Train](#train). `embodiment` stays `indoor`: the recipe uses the embodiment
embedding and the action normalization of the checkpoint as they are.

## The example: a Unitree G1 in Matterport3D scenes

The example is the same path with episodes of a Unitree G1 that walks routes in Matterport3D
scenes: 1,992 episodes with 83,974 rows and 1,958 different instructions, frames of
1280 x 720, 2 to 282 rows in an episode and 32.5 in the median. In 61 of the episodes the row
before the last repeats the pose of the last row, so its label is all zeros too.

The episodes are published in the folder `data/g1/dataset` of the inference repository, as a
LeRobot v3.0 dataset of poses, labels and instructions that holds no frames. You render the
frames from your own copy of the Matterport3D scenes: one command of the rendering library,
`render-lerobot`, reads that dataset and the scenes and writes the dataset again with the
frame of every row as a JPEG image. The README of the rendering library has the command, in
its section "Rendering a LeRobot dataset", and the README of the dataset names its scenes;
the README of `data/g1` runs the whole example with one script. The rendering needs a GPU
and habitat-sim, which is not in the environment of this recipe. Give the render command
`--out "$DATASET_DIR"`: the dataset it writes is the one step 2 prepares. Rendering the
83,974 frames took 5.2 minutes on eight H100 GPUs, and the first 20 episodes 13 s on one.

The rendered dataset and the folder prepared from it hold images rendered from the
Matterport3D scenes. The Matterport3D Terms of Use, under which the scenes are obtained,
apply to such images: read them before you use either or pass it on.

The dataset comes with a checkout of the inference repository at the commit this recipe is
pinned to, as its folder `data/g1/dataset`:

```bash
git clone https://github.com/NVlabs/alpamayo2-edge-robotics.git "$WORK_DIR/alpamayo2-edge-robotics"
git -C "$WORK_DIR/alpamayo2-edge-robotics" checkout adf1ead9a2a80f2826e00979bf51830a35ddf878
```

The rendered dataset is then prepared with the command of
[step 2](#2-prepare-the-training-folder). Measured on the example, a rendered dataset of
14.8 GB, on a network file system: under a minute on Intel Xeon Platinum 8375C CPUs, with up
to 2.3 GiB of memory, and a prepared folder of 15.0 GB. The images are copied, so the
training reads the bytes the renderer wrote.

For a dataset with its camera as video, measured on a copy of these episodes and eight more
as AV1 video (crf 12) in 61 MP4 files, a dataset of 11.7 GB: about 7 minutes in 8 processes
on the same CPUs, with 0.33 GiB of memory in the largest process, and a prepared folder of
25.1 GB.

Then go on with [Train](#train), as in steps 3 to 5.

## The choices behind the data path

- **A standard format.** The recipe reads LeRobot v3.0 datasets and nothing else, so your
  episodes and the example enter the same way, and a dataset can be opened and inspected
  with the LeRobot library before any training.
- **Labels are stored in the dataset.** The label of a row is its `action`, as it is; the
  prepare step computes nothing from poses. The convention is then explicit in the data:
  what the model is trained to predict can be read, plotted and checked in the dataset.
- **Prepare stores every frame as an image of its own.** A prompt shows the frame of the row
  and up to seven earlier frames spread evenly over the episode from its first frame on. That
  is not a fixed window of time, which is what the loader of the LeRobot library reads: the
  frames of a sample lie anywhere in its episode. The prepare step therefore stores every frame
  as an encoded image of its own, in one file per episode, and the training reads the frames of
  a sample by random access, without a video decoder.
- **What it costs.** Time once for a dataset and disk beside it. For the example, whose
  frames are images: under a minute and 15.0 GB, about the size of the dataset. For the copy
  as video: about 7 minutes and 25.1 GB, about twice the size of that dataset.
- **Images are copied; frames of a video are stored as JPEG of quality 95, without chroma
  subsampling.** Measured on 2,346 rows of the copy stored as AV1 video (crf 12), at the
  size the model sees a frame, 672 x 384: the prepared frames are about 45 dB (PSNR) from the
  rendered images of the same rows, and the JPEG step costs about 0.4 dB of that; the rest
  is the video coding. `--jpeg-quality` sets another quality.
- **Colours are converted with accurate rounding.** A video frame is converted to RGB with
  the arithmetic FFmpeg uses when it is asked for accurate rounding, by the matrix and range
  the video is tagged with. The frames the LeRobot loader returns are converted the fast way
  and are about one 8-bit level darker.

## Hyperparameters and logging

The defaults of this recipe, in [configs/sft_indoor.yaml](./configs/sft_indoor.yaml):

| Setting                                     | Key                                                  | Default                                                                    |
| ------------------------------------------- | ---------------------------------------------------- | -------------------------------------------------------------------------- |
| Embodiment                                  | `embodiment`                                         | `indoor`                                                                   |
| Updates of a run                            | `max_steps`                                          | 2,000                                                                      |
| Samples per update                          | `global_batch_size`                                  | 1,024                                                                      |
| Samples per forward pass on one GPU         | `trainer.per_device_train_batch_size`                | 4                                                                          |
| Learning rate of the language model         | `trainer.learning_rate`                              | `1e-5`                                                                     |
| Learning rate of vision tower and projector | `trainer.lr_multiplier`                              | 0.1 times that: `1e-6`                                                     |
| Learning rate of the action expert          | `trainer.lr_multiplier`                              | 4 times that: `4e-5`                                                       |
| Warmup                                      | `trainer.warmup_steps`                               | Linear over the first 400 updates, from 0 at the first                     |
| Schedule                                    | `trainer.lr_schedule_steps`, `trainer.min_lr_factor` | After the warmup a cosine that reaches 1% of the peak after 12,000 updates |
| Optimizer                                   | `trainer.adam_beta1`, `adam_beta2`, `adam_epsilon`   | AdamW, betas `(0.9, 0.95)`, epsilon `1e-8`                                 |
| Weight decay                                | `trainer.weight_decay`                               | 0.1 on every trainable tensor                                              |
| Gradient clipping                           | `trainer.max_grad_norm`                              | 1.0                                                                        |
| Seed                                        | `seed`                                               | 43                                                                         |
| Extra samples of the last row               | `data.train_dataset.last_row_extra_copies`           | 5                                                                          |
| Precision                                   | `model.dtype`, `trainer.bf16`, `trainer.deepspeed`   | FP32 master weights, BF16 computation                                      |
| Attention                                   | `model.attn_implementation`                          | `flash_attention_2`                                                        |
| Checkpoints                                 | `trainer.save_steps`, `trainer.save_total_limit`     | Every 500 updates; the last two are kept                                   |
| Logging                                     | `trainer.logging_steps`, `trainer.report_to`         | Every 10 updates; no tracker                                               |
| Data loader workers                         | `trainer.dataloader_num_workers`                     | 8 per GPU                                                                  |

- `max_steps` is where a run stops. The schedule has its own length, so a run of another
  length follows the same learning-rate curve up to its last update.
- The accumulation steps are derived: `global_batch_size` divided by the batch per GPU and the
  number of GPUs. Eight GPUs with 4 samples accumulate 32 forward passes per update. A
  combination that does not divide the global batch is refused, and
  `trainer.gradient_accumulation_steps` is not a key of the configuration.
- An epoch draws every sample once, in an order that follows from `seed` and the number of
  the epoch alone, cut to whole global batches: it leaves out fewer than `global_batch_size`
  samples, other ones every time. The data must give at least one global batch: 1,024 samples
  for the defaults, where every row is a sample and the last row of an episode five more. The
  example has 93,934 samples, so an epoch is 91 updates, and the 2,000 updates of the defaults
  pass over it about 22 times.
- The loss, the gradient norm and the learning rate of the language model are printed and
  kept in `trainer_state.json`. `trainer.report_to` takes the trackers of the Hugging Face
  Trainer, such as `tensorboard`, when their package is installed.
- Precision: every GPU computes with BF16 parameters. DeepSpeed ZeRO-2 holds an FP32 master
  copy of every trainable weight and the AdamW moments, sharded over the GPUs. With
  `configs/deepspeed/zero2.json` it sums the gradients of the forward passes of an update, 32
  on each of eight GPUs with the defaults, in BF16, and converts the sum to FP32 for the AdamW
  step.

## Train

Start the training through `torchrun`, also on one GPU. First the smoke test, 20 updates of 8
samples on one GPU with the precision scheme of the full run:

```bash
torchrun --standalone --nproc_per_node 1 -m alpamayo2edge_robotics_sft.train \
  --config-name sft_single_gpu_debug \
  model.pretrained_model_name_or_path="$MODEL_DIR" \
  data.prepared_dir="$PREPARED_DIR" \
  paths.output_dir="$OUTPUT_DIR/smoke"
```

Then the run on one node with eight GPUs:

```bash
torchrun --standalone --nproc_per_node 8 -m alpamayo2edge_robotics_sft.train \
  --config-name sft_indoor \
  model.pretrained_model_name_or_path="$MODEL_DIR" \
  data.prepared_dir="$PREPARED_DIR" \
  paths.output_dir="$OUTPUT_DIR/run"
```

- Add `max_steps=<N>` for a run of another length. With less GPU memory, lower
  `trainer.per_device_train_batch_size`; the global batch stays the same.
- With fewer GPUs, give their number N as `--nproc_per_node`. It must divide 256: an update
  is 256 forward passes of 4 samples. Every GPU then makes 8 / N times as many of them for an
  update, which takes about that much longer, and holds a larger part of the optimizer
  state. On one node, only eight GPUs were measured.
- The output folder holds `config.yaml` (the resolved configuration), `hydra/` (the
  overrides of the command in `.hydra/`, and `train.log`), `checkpoint-<step>/`,
  `trainer_state.json`, `train_results.json` with the peak GPU memory of the first process,
  `all_results.json` with the same values, and `final/`, which is written whatever
  `max_steps` and `trainer.save_steps` are.
- Use a new output folder for every run, except to resume: then give the same command, with
  the same output folder, and add
  `trainer.resume_from_checkpoint="$OUTPUT_DIR/run/checkpoint-<step>"`. The run goes on in
  the sampling order and on the learning-rate curve it stopped on. A checkpoint that already
  has `max_steps` updates is refused: export it as it is, or give a larger `max_steps` and
  the run goes on. A run that is stopped keeps what its last checkpoint holds: with the
  default `trainer.save_steps` it loses up to 500 updates.
- A resumed run keeps the `trainer.save_steps` and `trainer.logging_steps` of its
  checkpoint, which are in its `trainer_state.json`: for another value in the command the
  Hugging Face Trainer prints a warning with the value of the command and the value of the
  checkpoint, and goes on with the value of the checkpoint. It prints the same warning for
  another `trainer.per_device_train_batch_size`, where the value of the command is used.
- Keep `TMPDIR` short or unset: the data loader workers open sockets below it, and with a
  socket path of more than about 100 characters they fail and the run waits for them.
- Without DeepSpeed the training runs in FP32, also on a CPU and without `torchrun`:
  `trainer.deepspeed=null trainer.bf16=false model.attn_implementation=sdpa`.
- On eight H100 GPUs an update of the run with the defaults took 22 s, so its 2,000 updates
  take about 12 hours. A `checkpoint-<step>/` folder holds the BF16 weights and, for a
  resume, DeepSpeed's copy of them and its FP32 state, and is about 36 GiB.
- The smoke test on one H100 took 1.4 s for an update and reserved 69 GiB. With one sample
  per forward pass one GPU still allocated 44 GiB and reserved 54 GiB. With eight samples per
  forward pass the run on eight H100 GPUs ran out of memory.

The loss of a run with the defaults on the example's episodes, on eight H100 GPUs. The
trainer logs the mean loss of every 10 updates and keeps these values in
`trainer_state.json`; a row of the table is the mean of ten of them:

| Updates     |  Loss |
| ----------- | ----: |
| 1–100       | 0.644 |
| 401–500     | 0.220 |
| 901–1,000   | 0.142 |
| 1,401–1,500 | 0.111 |
| 1,901–2,000 | 0.091 |

The first logged value, of updates 1 to 10, was 0.935. Other episodes, another seed or
another global batch give other values. `train_loss` in `train_results.json` is the sum of
the losses since the last resume divided by the number of all updates: after a resume it is
smaller than the loss.

### On several nodes

The same command trains on several nodes, with the rendezvous options of `torchrun` in place of
`--standalone`. Start it on every node at the same time, here for two nodes with eight GPUs
each:

```bash
torchrun --nnodes 2 --nproc_per_node 8 \
  --rdzv_backend c10d --rdzv_endpoint "$FIRST_NODE:29500" --rdzv_id "$RUN_ID" \
  -m alpamayo2edge_robotics_sft.train \
  --config-name sft_indoor \
  model.pretrained_model_name_or_path="$MODEL_DIR" \
  data.prepared_dir="$PREPARED_DIR" \
  paths.output_dir="$OUTPUT_DIR/run"
```

- `$FIRST_NODE` is the host name of one of the nodes, on which port 29500 is free, and
  `$RUN_ID` a word of your choice, both the same on every node. Every node needs the
  environment of [Installation](#installation) and the variables of the command. The released
  checkpoint, the prepared folder and the output folder must be on storage that all nodes
  share.
- The accumulation steps follow from the number of all processes, so an update still has
  1,024 samples, the same ones as on one node. With the defaults that number must divide 256;
  another one is refused before the model is loaded. Every process draws its own noise, so a
  run with another number of processes is not the same bit for bit.
- The nodes need a fast interconnect that NCCL uses. On 64 GPUs, 16 nodes with 4 each, an
  update with the defaults took 2.1 s in a run of 30 updates and up to 65 GiB of memory on a
  GPU, so the 2,000 updates take about 1.2 hours. These GPUs are a newer model than the H100
  on which the 12 hours of eight GPUs were measured; 64 H100 were not measured. Between two
  nodes with eight H100 each that NCCL connected over TCP alone, an update took about three
  minutes, against 22 s on one node.
- If NCCL takes an address that the other nodes cannot reach, the run stops before its first
  update with an NCCL error that ends in `Connection refused`. Set `NCCL_SOCKET_IFNAME` on
  every node to the network interface on which the nodes reach each other.
- GPUs with more memory take more samples per forward pass and need fewer accumulation steps.
  With `trainer.per_device_train_batch_size=16`, 64 GPUs make an update in one forward pass
  each: 1.1 s for an update, 44 minutes for the 2,000 updates with 20 checkpoints and the
  export, and up to 272 GiB of memory on a GPU. In the full G1 evaluation of the inference
  repository the checkpoint of that run scored within one point of the fine-tuned row of
  `data/g1/README.md` in Collision-Free SR and Physical-Reach SR, and two points below it in
  Blocked rate. A second run on eight GPUs was about as close to that row.

## Export

The output of the training is not yet a checkpoint the inference package loads: it has no
tokenizer and processor files and no weight index. The export writes one:

```bash
python -m alpamayo2edge_robotics_sft.export \
  --checkpoint "$OUTPUT_DIR/run/final" --base "$MODEL_DIR" --out "$EXPORT_DIR"
```

- `--checkpoint` is `final/` or any `checkpoint-<step>/` of a run. `--base` is the checkpoint
  the run started from. `--out` must not exist or be empty, and must not be a mount point or
  the working folder. An empty `--out` passes its permission bits on to the export, also
  when it is not writable.
- The weights are loaded with the released loader, which refuses a missing or an unexpected
  tensor, and written in BF16 under the tensor names of the released checkpoint, in files
  named like its shards: `model-00001-of-00002.safetensors` and so on, with the index that
  names them. The export is used like the released checkpoint, for example as
  `WaypointPolicy("$EXPORT_DIR")`.
- The export is written into a folder beside `--out`, named like it with `.export-` and a
  random number after it, and renamed to `--out` when the inference package has loaded its
  weights. The command stops with one sentence when a folder is not what it needs or when
  the inference package does not load the export. `--out` is then as it was, so the
  corrected command can name the same folder. A command that is killed leaves the folder
  beside `--out`: delete it.

## Evaluation

The inference repository evaluates a checkpoint in closed loop on R2R-CE and RxR-CE; its
`evaluation/VLN-CE/README.md` describes the setup. Evaluate in the mode whose robot and
camera your episodes are of. In `g1` mode a Unitree G1 walks the predicted path and the policy
sees through the camera on its head. In `benchmark` mode, the default of the launcher, the
body is the agent of the VLN-CE protocol, a cylinder with a level camera of 720 x 720. From
`evaluation/VLN-CE` of that repository:

```bash
export VLNCE_POLICY_CHECKPOINT="$EXPORT_DIR"
scripts/launch_eval.sh --task r2r --mode g1
```

This evaluates 20 episodes on two GPUs; `--num-episodes all --shards 4` evaluates the whole
split on eight. The scores are in `summary.md` of the run directory. Evaluate the base
checkpoint with the same command to compare.

The tables of scores in `data/g1/README.md` of the inference repository are made by another
command, and their numbers are not to be set beside those of `summary.md`. The command above
moves the G1 without physics and reports the VLN-CE measures (TL, NE, OSR, SR and SPL for
R2R). The command of those tables, `evaluation/VLN-CE/scripts/eval_g1.sh`, simulates the G1
under physics:

```bash
bash scripts/eval_g1.sh "$EXPORT_DIR" --full --out outputs/g1-eval-full
```

- With `--full` it runs the episodes of R2R-CE and RxR-CE that a G1 can be judged on, 3,945 in
  all, twice each on eight GPUs, and writes three scores to `outputs/g1-eval-full/results.md`:
  Collision-Free SR, Physical-Reach SR and Blocked rate. Without `--full` and `--out` it runs
  100 of them into `outputs/g1-eval`, a check of a little over an hour whose scores
  `data/g1/README.md` also lists. `bash scripts/setup_g1.sh` prepares the G1 assets once.
  `GPUS=2` and `--tasks r2r --limit 20` make a quick check.
- `data/g1/README.md` gives the cost of its whole sample, which renders, fine-tunes with
  this recipe and evaluates: about a day and a half on eight GPUs, and about an hour on two
  GPUs for 20 episodes.

The recipe publishes no scores of its own: the scores of this evaluation are in those tables.
The script of the sample, `data/g1/e2e.sh`, fine-tunes the base checkpoint on the example
with the defaults of this recipe and `trainer.save_steps=100`. Scores of two checkpoints
compare only when both are evaluated with the same command at the same commit of the
inference repository.

For another robot or camera the recipe has no measure of a run. A comparison of the
waypoints that a checkpoint predicts for rows kept out of the training with the labels of
those rows is left to you.

## Not covered

- A validation split and a measure on held-out rows. The measure of a run is the closed-loop
  evaluation.
- The embodiment `offroad`, whose waypoints are spaced in time and which conditions on
  odometry. The collator refuses an embodiment with timed waypoints.
- Training on text beside the waypoints: what the fine-tuned model answers to questions about
  images is not measured.
- New embodiments. The embodiment embedding and the action normalization of the checkpoint
  are used as they are.
- More than one camera in a prompt. Of a dataset with several cameras one is read.
- Training the checkpoint itself. The recipe starts from the released weights.

## Tests

The tests run on the CPU with a small random model and a made-up LeRobot dataset. Run them
from the repository root:

```bash
cd "$REPO_DIR"
CUDA_VISIBLE_DEVICES= DS_ACCELERATOR=cpu \
ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT="$MODEL_DIR" \
python -m pytest recipes/alpamayo2edge_robotics_sft/tests -q
```

The end-to-end test goes the whole way: prepare, train, export and a prediction of the
inference package from the export. It builds prompts with the tokenizer and processor files
of a released checkpoint, whose folder `ALPAMAYO2_EDGE_ROBOTICS_CHECKPOINT` names, and reads
no weight from it; without the variable it is skipped. The other tests need no checkpoint:
they check what the trainable class loads and freezes, what a sample of a prepared folder
holds for a camera stored as images and for one stored as video, that its files are read
from the prepared folder only, how the episodes are named without ids, that a resume with no
update left is refused, and the files of an export, their modes, and that an export which
fails while it is written, or which the inference package does not load, leaves `--out` as
it was.

## License

Source code of this recipe: Apache License 2.0, see [LICENSE](./LICENSE). The model weights,
the episodes of the example and the Matterport3D scenes are not part of this repository and
come with their own terms.
