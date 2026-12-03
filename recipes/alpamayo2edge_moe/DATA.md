# Prepared data contract

The trainer and Tartan evaluator read frozen JSONL manifests. Dataset download
and conversion are separate steps; the original experiment manifests and media
are not bundled. Prepare one row per observation with the following fields:

| Field | Meaning |
|---|---|
| `sample_id` | Globally unique observation identity |
| `dataset` | Domain name, such as `tartan` |
| `source_recording_id`, `split_group_id` | Recording and larger source group |
| `split` | Explicit `train`, `val`, or `test` |
| `anchor_timestamp_us` | Integer microseconds at the ego reference pose |
| `ego_history_xyz`, `ego_history_rot` | 20 × 3 positions and 20 × 3 × 3 rotations |
| `ego_future_xyz`, `ego_future_rot` | 64 × 3 positions and 64 × 3 × 3 rotations |
| `frames` | All selected real source-camera captures, in their actual clocks |

History ends at zero position and identity rotation. Future targets are spaced
0.1 seconds apart. Rotations must be finite proper rotation matrices. Source
coordinates and their reference-point qualification must be documented outside
the tensor arrays; never relabel unverified source poses as model-frame truth.

Each frame needs `physical_camera_id`, `display_name`, `calibration_id`, and
`capture_timestamp_us <= anchor_timestamp_us`, plus exactly one storage form:

- `image_path` and `image_identity`;
- `zip_path`, `zip_member`, and `zip_identity`;
- `archive_path`, `archive_member`, and `archive_identity`, optionally including
  validated integer `archive_offset` and `archive_size` for uncompressed TAR reads.

An identity records `size` and `mtime_ns` and may bind `path`. File identities
are checked before reads. Manifest shards carry SHA256 receipts; immutable
index identities bind the selected split and supplied labels. Calibrated virtual
views must identify their original capture and include a record of the observed
rays; a crop does not add a physical camera. Unsupported storage is rejected.

Native loss and generation share images/history, but generation constructs a
fresh observation whitelist. Future poses are restored only as scoring targets.
This CLI supports trajectory-only operation (`reasoning=false`); navigation and
CoC curation are separate from this recipe's fitted experiment.

Router fitting and router holdouts use only Tartan training recordings. The
seed and proxy quotas in the plan select source-disjoint groups from that
training manifest. PAI validation clips are used only for final evaluation.

Use separate files for training, qualified validation, and the broader rule-passed
validation cohort. Every qualified validation ID must occur in the broader
cohort. Evaluation checks complete ID coverage, source-group separation and
exact matching across compared models.
