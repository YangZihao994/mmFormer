#!/bin/bash
set -e

PYTHON=/gaoxieping/miniconda3/envs/yzh/bin/python
CODE_DIR=/gaoxieping/yzh/Code/mmformer
CONFIG=${CONFIG:-"${CODE_DIR}/configs/test_brats_ped_tta.yaml"}
PED_ROOT=${1:-"/gaoxieping/yzh/Dataset/BraTs_2023_PED"}
PED_NPY="${PED_ROOT}/mmformer_npy"
CHECKPOINT=${2:-"${CODE_DIR}/ckpts/brats2023_gli_mmformer/model_last.pth"}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable not found or not executable: ${PYTHON}"
  exit 1
fi

if [ ! -d "${CODE_DIR}" ]; then
  echo "Code directory not found: ${CODE_DIR}"
  exit 1
fi

if [ ! -d "${PED_ROOT}" ]; then
  echo "PED dataset directory not found: ${PED_ROOT}"
  exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
  echo "Checkpoint not found: ${CHECKPOINT}"
  exit 1
fi

cd "${CODE_DIR}"
mkdir -p logs results

echo "Using Python: ${PYTHON}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "PED data: ${PED_ROOT}"
echo "PED preprocessed input: ${PED_NPY}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Config: ${CONFIG}"
echo "Mode: continual TTA (EMA online teacher, unlabeled quality gate, source anchor)"
echo "Metrics: Dice and HD95 for WT, TC, ET"

if [ ! -d "${PED_NPY}/vol" ] || [ ! -d "${PED_NPY}/metadata" ] || [ -z "$(find "${PED_NPY}/metadata" -name '*.json' -print -quit 2>/dev/null)" ]; then
  echo "Preparing PED with the original mmFormer crop and normalization..."
  "${PYTHON}" -u preprocess_brats2023_mmformer.py \
    --src "${PED_ROOT}" \
    --dst "${PED_NPY}"
else
  echo "Training-aligned PED npy data already exists. Skip preprocessing."
fi

"${PYTHON}" -u test.py \
  --config "${CONFIG}" \
  --datapath "${PED_NPY}" \
  --resume "${CHECKPOINT}" \
  2>&1 | tee "logs/test_brats_ped_tta_$(date +%Y%m%d_%H%M%S).log"
