# HY201 to Kimodo273 Conversion Report

Status: smoke conversion and QA passed on MotionFix HY201 validation samples.

## Inputs and References

Guide:

```text
/mnt/afs/UMO_debug/outside_material/HY201_to_kimodo273_guide.md
/mnt/afs/UMO_debug/outside_material/HY201_to_kimodo273_guide.pdf
```

Reference Kimodo repo:

```text
/mnt/afs/UMO_debug/outside_material/kimodo
commit: 6bb58488037dd65360ff0c5d1692b403a23309f7
upstream: https://github.com/nv-tlabs/kimodo
```

Source HY201 dataset:

```text
/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272
```

This conversion repo:

```text
/mnt/afs/UMO_debug/hy201_to_kimodo273
```

## Representation Verdict

Kimodo273 is built with official `KimodoMotionRep(SMPLXSkeleton22, fps=30)`.
Feature slices:

```text
[0:3]     smooth_root_pos
[3:5]     global_root_heading = [cos(theta), sin(theta)]
[5:71]    local_joints_positions, 22x3
[71:203]  global_rot_data, 22x6
[203:269] velocities, 22x3
[269:273] foot_contacts, 4
```

The Kimodo `global_root_heading` is computed from hips:

```text
right_hip - left_hip -> atan2(diff_z, -diff_x)
```

It is not copied from HY root yaw.

HY201 and Kimodo SMPLX22 use the same first-22 joint order and parent topology:

```text
pelvis, left_hip, right_hip, spine1, left_knee, right_knee, spine2,
left_ankle, right_ankle, spine3, left_foot, right_foot, neck,
left_collar, right_collar, head, left_shoulder, right_shoulder,
left_elbow, right_elbow, left_wrist, right_wrist
```

Parent list:

```text
[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
```

Coordinate convention:

```text
Y-up
XZ ground
+Z forward
```

Rest-pose caveat: HY WoodenMesh and Kimodo SMPLX22 neutral joints are not
identical skeleton assets. They share order/topology and canonical orientation,
but limb proportions and neutral joint offsets differ. Therefore the converter
uses HY201 rotations/translations as source motion and lets official Kimodo
SMPLX22 FK regenerate Kimodo positions, velocities, heading, smooth root, and
contacts.

## Critical 6D Detail

HY201 o6dp 6D layout is not Kimodo cont6d layout.

```text
HY identity:     [1, 0, 0, 1, 0, 0]
Kimodo identity: [1, 0, 0, 0, 1, 0]
```

Conversion path:

```text
HY201 [3:135] -> HY 6D decode -> local rotation matrices
local rotation matrices + HY201 [0:3] root translation
  -> official KimodoMotionRep
  -> raw Kimodo273 [T,273]
```

HY201 `[135:201]` auxiliary positions are not used to construct Kimodo273. They
are audited only as a reference, because they came from the previous 272/HY
conversion skeleton and are not Kimodo's official SMPLX22 rest skeleton.

## Smoke Conversion

Command:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/convert_motionfix_smoke.sh
```

Output:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/manifest.jsonl
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/conversion_summary.json
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/stats/Mean.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/stats/Std.npy
```

Converted files:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000283_source.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000283_target.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000476_source.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000476_target.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000571_source.npy
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data/val/000571_target.npy
```

Summary:

```text
files: 6
frames: 721
shape per clip: [T,273]
```

## Numeric QA

Command:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/audit_motionfix_smoke.sh
```

Audit JSON:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/audit_summary.json
```

Key results:

```text
bad_shape: []
non_finite: []
heading_norm_abs_err_max: 4.0233e-08
global_rot_orthogonality_abs_err_max: 8.8818e-16
foot_contact_min/max: 0.0 / 1.0
foot_contact_non_binary_frames: 0
inverse_root_abs_err_max: 0.0
inverse_source_root_abs_err_max: 3.7253e-09
inverse_local_rot_abs_err_max: 3.5763e-07
inverse_pos_rotation_vs_position_abs_err_max: 7.1526e-07
```

Interpretation: the current HY201 -> Kimodo273 conversion is internally
self-consistent and preserves source HY root translations and local rotations
to float precision.

Auxiliary-position comparison:

```text
hy_aux_vs_kimodo_local_pos_l2_mean: 0.1379 m
hy_aux_vs_kimodo_local_pos_l2_p95: 0.6206 m
```

This is not treated as a conversion failure. It reflects the skeleton/rest-pose
asset mismatch between the old HY auxiliary position source and official
Kimodo SMPLX22 FK.

## Visual QA

Rest-pose image:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/rest_pose_hy201_vs_kimodo273.png
```

Motion comparison GIFs:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/000283_source_hy_vs_kimodo.gif
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/000476_source_hy_vs_kimodo.gif
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/000571_target_hy_vs_kimodo.gif
```

Static contact sheet:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/visual/hy_vs_kimodo_contact_sheet.jpg
```

Visual rule:

```text
left panel:  HY201 [0:135] through HY WoodenMesh FK
right panel: Kimodo273 through official Kimodo inverse + SMPLX22 FK
ground: XZ plane at Y=0
red axis: +X
green axis: +Z
blue axis: +Y
black arrow: HY root +Z or Kimodo hips-based heading
```

First visual check shows upright motions, consistent Y-up/XZ-ground display,
and no obvious global axis flip. Kimodo skeleton proportions differ from HY
WoodenMesh as expected.

## Next Step

Run full MotionFix HY201 conversion after the smoke result is accepted:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
PYTHONPATH=. /root/miniconda3/envs/mogo/bin/python -m hy201_to_kimodo273.convert \
  --input-root /mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272 \
  --output-root /mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22 \
  --pattern "**/*.npy" \
  --kimodo-root /mnt/afs/UMO_debug/outside_material/kimodo \
  --fps 30 \
  --force
```
