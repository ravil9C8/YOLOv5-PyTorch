#!/bin/bash

# Run training from this repo without typing the long python command.
# Invokes train.py directly (single process — one GPU via single model on cuda:0).
# Multi-GPU: run torch.distributed yourself, e.g.
#   NGPU=2 python3 -m torch.distributed.run --nproc_per_node=2 train.py --use-cuda ...
# Usage:
#   ./run.sh
# Override paths or hyperparameters:
#   DATA_DIR=/path/to/data ./run.sh
#   EPOCHS=10 BATCH_SIZE=8 ./run.sh
#   Small GPU: BATCH_SIZE=2 USE_MOSAIC=0 ./run.sh  — mosaic requires batch size multiple of 4
#   USE_MOSAIC=0 ./run.sh           # omit --mosaic (any batch_size)
#   ROOT=/gpu/cloud/root ./run.sh   # optional trailing train.py hooks

set -euo pipefail

# Directory containing train.py / run.sh (YOLOv5-PyTorch)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Parent folder (e.g. yolov5_ai) — expects dataset/ there by default
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON="${PYTHON:-python3}"

dataset="${DATASET:-coco}"
# Mosaic requires a multiple of 4; tune down if OOM or set USE_MOSAIC=0.
batch_size="${BATCH_SIZE:-8}"
print_freq="${PRINT_FREQ:-100}"
lr="${LR:-0.01}"
epochs="${EPOCHS:-200}"
period="${PERIOD:-273}"
img_size1="${IMG_SIZE_1:-320}"
img_size2="${IMG_SIZE_2:-416}"
iters="${ITERS:--1}"
ckpt_file="${CKPT_FILE:-yolov5s_${dataset}.pth}"
use_mosaic="${USE_MOSAIC:-1}"
mosaic_args=()
if [ "${use_mosaic}" = "1" ]; then
  mosaic_args+=(--mosaic)
fi

# Roboflow layout (train/, valid/, _annotations.coco.json) or MS COCO 2017 layout — see train.resolve_coco_data_paths
DATA_DIR="${DATA_DIR:-${WORKSPACE_ROOT}/dataset}"

# Okery release pretrained weights (trained on COCO). Loaded only when starting a fresh run folder.
PRETRAINED_PATH="${PRETRAINED_PATH:-${SCRIPT_DIR}/${ckpt_file}}"
# Override output directory (otherwise train.py creates WORKSPACE_ROOT/<unix_timestamp>/)
RUN_OUTPUT_DIR="${RUN_OUTPUT_DIR:-}"

# Optional GPU cloud hooks (unset by default — original script used NEXTCLOUD_ROOT)
ROOT="${ROOT:-}"
root_args=()
if [ -n "${ROOT}" ]; then
  root_args=(--root "${ROOT}")
fi

voc_data_dir="${VOC_DATA_DIR:-${WORKSPACE_ROOT}/voc2012/VOCdevkit/VOC2012/}"

if [ "${dataset}" = "voc" ]; then
  data_dir="${voc_data_dir}"
else
  data_dir="${DATA_DIR}"
fi

run_output_args=()
if [ -n "${RUN_OUTPUT_DIR}" ]; then
  run_output_args+=(--run-output-dir "${RUN_OUTPUT_DIR}")
fi

cd "${SCRIPT_DIR}"

launch() {
  "${PYTHON}" train.py \
    --use-cuda \
    --epochs "${epochs}" \
    --period "${period}" \
    --batch-size "${batch_size}" \
    --lr "${lr}" \
    --img-sizes "${img_size1}" "${img_size2}" \
    --dataset "${dataset}" \
    --data-dir "${data_dir}" \
    --iters "${iters}" \
    --pretrained-path "${PRETRAINED_PATH}" \
    "${run_output_args[@]}" \
    --print-freq "${print_freq}" \
    "${root_args[@]}" \
    "${mosaic_args[@]}"
}

echo "train.py dir: ${SCRIPT_DIR}"
echo "dataset:           ${dataset}"
echo "--data-dir:        ${data_dir}"
echo "--pretrained-path: ${PRETRAINED_PATH}"
echo "Checkpoints/dir:   \${WORKSPACE_ROOT}/<timestamp>/ (printed by Python; override with RUN_OUTPUT_DIR=...)"
echo ""

# Foreground by default. BACKGROUND=1 writes to LOG_FILE (default SCRIPT_DIR/train.log).
if [ "${BACKGROUND:-0}" = "1" ]; then
  log_file="${LOG_FILE:-${SCRIPT_DIR}/train.log}"
  mkdir -p "$(dirname "${log_file}")"
  launch > "${log_file}" 2>&1 &
  echo "Started in background (PID $!), log: ${log_file}"
else
  launch
fi
