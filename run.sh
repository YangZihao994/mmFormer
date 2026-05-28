#!/bin/bash
set -e

PYTHON=/gaoxieping/miniconda3/envs/yzh/bin/python

CODE_DIR=/gaoxieping/yzh/Code/mmformer
SRC=/gaoxieping/yzh/Dataset/BraTs_2023_GLI/BraTS2023-GLI-TrainingData
DATA=/gaoxieping/yzh/Dataset/BraTs_2023_GLI/mmformer_npy
SAVE=./ckpts/brats2023_gli_mmformer

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES

echo "Using Python: ${PYTHON}"
echo "Code dir: ${CODE_DIR}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "Source BraTS2023 data: ${SRC}"
echo "mmFormer npy data: ${DATA}"
echo "Checkpoint dir: ${SAVE}"

if [ ! -x "${PYTHON}" ]; then
  echo "Python executable not found or not executable: ${PYTHON}"
  exit 1
fi

if [ ! -d "${CODE_DIR}" ]; then
  echo "Code directory not found: ${CODE_DIR}"
  exit 1
fi

cd "${CODE_DIR}"

if [ ! -d "${DATA}/vol" ] || [ ! -d "${DATA}/seg" ]; then
  echo "Preprocessed data not found. Running preprocessing first..."
  "${PYTHON}" preprocess_brats2023_mmformer.py \
    --src "${SRC}" \
    --dst "${DATA}"
else
  echo "Preprocessed data exists. Skip preprocessing."
fi

mkdir -p "${SAVE}"

"${PYTHON}" train.py \
  --datapath "${DATA}" \
  --savepath "${SAVE}" \
  --dataname BRATS2021 \
  --batch_size 1 \
  --num_epochs 200 \
  --lr 2e-4 \
  --weight_decay 1e-4 \
  --use_all_train_data true
