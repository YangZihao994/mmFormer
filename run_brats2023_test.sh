#!/bin/bash
set -e

PYTHON=/gaoxieping/miniconda3/envs/yzh/bin/python
CODE_DIR=/gaoxieping/yzh/Code/mmformer
CONFIG=${1:-"${CODE_DIR}/configs/test_brats2023_full.yaml"}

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

if [ ! -f "${CONFIG}" ]; then
  echo "Test config not found: ${CONFIG}"
  exit 1
fi

cd "${CODE_DIR}"
mkdir -p logs preds

echo "Using Python: ${PYTHON}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Config: ${CONFIG}"

"${PYTHON}" test.py --config "${CONFIG}" 2>&1 | tee "logs/test_$(date +%Y%m%d_%H%M%S).log"
