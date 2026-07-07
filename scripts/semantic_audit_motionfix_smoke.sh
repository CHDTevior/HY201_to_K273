#!/usr/bin/env bash
set -euo pipefail

cd /mnt/afs/UMO_debug/hy201_to_kimodo273

ROOT="${ROOT:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data}"
SOURCE_HY_ROOT="${SOURCE_HY_ROOT:-/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272}"
OUT_JSON="${OUT_JSON:-/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/semantic_audit_summary.json}"
KIMODO_ROOT="${KIMODO_ROOT:-/mnt/afs/UMO_debug/outside_material/kimodo}"
PYTHON="${PYTHON:-/root/miniconda3/envs/mogo/bin/python}"

PYTHONPATH=. "${PYTHON}" -m hy201_to_kimodo273.semantic_audit \
  --root "${ROOT}" \
  --source-hy-root "${SOURCE_HY_ROOT}" \
  --kimodo-root "${KIMODO_ROOT}" \
  --fps "${FPS:-30}" \
  --write-json "${OUT_JSON}"
