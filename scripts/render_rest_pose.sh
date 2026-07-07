#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/UMO_debug/hy201_to_kimodo273

OUTPUT="${OUTPUT:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/rest_pose_hy201_vs_kimodo273.png}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
PYTHON="${PYTHON:-/root/miniconda3/envs/mogo/bin/python}"

PYTHONPATH=. "${PYTHON}" -m hy201_to_kimodo273.visualize_rest_pose \
  --output "${OUTPUT}" \
  --kimodo-root "${KIMODO_ROOT}"
