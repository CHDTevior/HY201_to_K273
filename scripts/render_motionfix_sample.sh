#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/UMO_debug/hy201_to_kimodo273

INPUT_HY="${INPUT_HY:-/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272/val/002329_source.npy}"
INPUT_KIMODO="${INPUT_KIMODO:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/002329_source.npy}"
OUTPUT="${OUTPUT:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/002329_source_hy_vs_kimodo.gif}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
PYTHON="${PYTHON:-/root/miniconda3/envs/mogo/bin/python}"

ARGS=(
  --input-hy "${INPUT_HY}"
  --output "${OUTPUT}"
  --kimodo-root "${KIMODO_ROOT}"
  --title "MotionFix HY201 -> Kimodo273"
  --max-frames "${MAX_FRAMES:-120}"
  --stride "${STRIDE:-2}"
  --gif-fps "${GIF_FPS:-15}"
)
if [[ -f "${INPUT_KIMODO}" ]]; then
  ARGS+=(--input-kimodo "${INPUT_KIMODO}")
fi

PYTHONPATH=. "${PYTHON}" -m hy201_to_kimodo273.visualize_compare "${ARGS[@]}"
