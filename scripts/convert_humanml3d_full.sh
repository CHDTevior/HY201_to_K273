#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/UMO_debug/hy201_to_kimodo273

INPUT_ROOT="${INPUT_ROOT:-/mnt/afs/mogo_base/datasets/HumanML3D/hymotion201_o6dp_hml272}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/afs/mogo_base/datasets/HumanML3D/kimodo273_from_hy201_smplx22}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
PYTHON="${PYTHON:-/root/miniconda3/envs/mogo/bin/python}"

PYTHONPATH=. "${PYTHON}" -m hy201_to_kimodo273.convert \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --pattern "motion_data/*.npy" \
  --kimodo-root "${KIMODO_ROOT}" \
  --fps "${FPS:-30}" \
  --force

if [[ -d "${INPUT_ROOT}/split_existing" ]]; then
  mkdir -p "${OUTPUT_ROOT}/split_existing"
  cp -a "${INPUT_ROOT}/split_existing/." "${OUTPUT_ROOT}/split_existing/"
fi
