#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/UMO_debug/hy201_to_kimodo273

INPUT_ROOT="${INPUT_ROOT:-/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
PYTHON="${PYTHON:-/root/miniconda3/envs/mogo/bin/python}"

PYTHONPATH=. "${PYTHON}" -m hy201_to_kimodo273.convert \
  --input-root "${INPUT_ROOT}" \
  --output-root "${OUTPUT_ROOT}" \
  --pattern "val/*.npy" \
  --max-files "${MAX_FILES:-6}" \
  --kimodo-root "${KIMODO_ROOT}" \
  --fps "${FPS:-30}" \
  --force
