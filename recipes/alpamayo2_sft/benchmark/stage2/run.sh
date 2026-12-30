#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from recipes/alpamayo2_sft in the activated recipe environment.
set -euo pipefail
umask 077
if [[ ${1:-} == worker ]]; then
    shift
    if [[ ${SUPER_TRACE:-0} == 1 && $LOCAL_RANK == 0 ]]; then
        exec nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --capture-range=cudaProfilerApi --capture-range-end=stop \
            --output="$OUT/trace" python benchmark/stage2/train.py "$@"
    fi
    exec python benchmark/stage2/train.py "$@"
fi

: "${MODEL_ID:?}" "${PAI_DIR:?}" "${OUT:?Use a new absolute output path}" "${STEPS:?}"
config=$1
shift
mkdir "$OUT"
export OUT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
extra=()
if [[ ${VALIDATE:-0} == 1 ]]; then
    extra+=(preprocess@data.val_dataset.preprocess=trajectory +trainer.prediction_loss_only=true
        +trainer.eval_strategy=steps +trainer.eval_steps="$STEPS")
fi
if [[ ${SAVE:-0} == 1 ]]; then
    extra+=(+trainer.save_only_model=true trainer.save_steps="$STEPS")
else
    extra+=(+trainer.save_strategy=no)
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -lms 500 > "$OUT/gpu.csv" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
torchrun --standalone --nproc_per_node=8 --no-python bash benchmark/stage2/run.sh worker \
    --config-path pkg://alpamayo2_sft/configs --config-name "$config" \
    model.pretrained_model_name_or_path="$MODEL_ID" data.train_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.local_dir="$PAI_DIR" paths.output_dir="$OUT" hydra.run.dir="$OUT/hydra" \
    trainer.max_steps="$STEPS" trainer.logging_steps=1 +trainer.disable_tqdm=true \
    "${extra[@]}" "$@" > "$OUT/train.log" 2>&1
