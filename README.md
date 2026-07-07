# hy201_to_kimodo273

Convert HY-Motion 201D `o6dp` clips to Kimodo SMPLX22 273D features.

This repo is the working conversion/QA repo for:

```text
source HY201 data:
/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272

reference Kimodo repo:
/mnt/afs/UMO_debug/outside_material/kimodo
https://github.com/nv-tlabs/kimodo

target smoke output:
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data

target full MotionFix output:
/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22
```

## Representation Contract

HY201 input:

```text
[0:3]     root translation, world XYZ, Y-up
[3:9]     root local rotation, HY interleaved-column 6D
[9:135]   21 body local rotations, HY interleaved-column 6D
[135:201] auxiliary 22x3 pelvis-relative joint positions
```

Kimodo273 output, official `KimodoMotionRep(SMPLXSkeleton22)` order:

```text
[0:3]     smooth_root_pos
[3:5]     global_root_heading = [cos(theta), sin(theta)], hips-based
[5:71]    local_joints_positions, 22x3
[71:203]  global_rot_data, 22x6 Kimodo cont6d
[203:269] velocities, 22x3, fps-scaled
[269:273] foot_contacts, [left_ankle,left_foot,right_ankle,right_foot]
```

Important: HY201 and Kimodo both use Y-up / XZ-ground / +Z-forward semantics,
and their first 22 joint names and parent topology match. The rest skeleton
assets are not byte-identical: HY visualization uses WoodenMesh, Kimodo uses
its official SMPLX22 neutral joints. Therefore visual QA should compare
motion/axis/facing behavior, not require every limb endpoint to overlay exactly.

## 6D Rule

Do not copy HY201 rotation channels into Kimodo channels.

HY identity 6D:

```text
[1, 0, 0, 1, 0, 0]
```

Kimodo identity cont6d:

```text
[1, 0, 0, 0, 1, 0]
```

The converter decodes HY201 local rotations to matrices and calls official
Kimodo code to produce the 273D feature tensor.

## Smoke Conversion

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/convert_motionfix_smoke.sh
```

Defaults:

```text
input:  /mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272/val/*.npy
output: /mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_smoke/data
files:  first 6 validation clips
```

## Numeric QA

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/audit_motionfix_smoke.sh
```

This checks shape, finite values, heading norm, Kimodo cont6d orthogonality,
binary contacts, official inverse consistency, and optional source-HY rotation
roundtrip.

## Visual QA

Rest pose:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/render_rest_pose.sh
```

Motion compare GIF:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/render_motionfix_sample.sh
```

The GIF uses each side's own rules:

```text
left:  HY201 [0:135] -> HY WoodenMesh FK
right: Kimodo273 -> official Kimodo inverse + SMPLX22 FK
ground: XZ plane at Y=0
red axis: +X
green axis: +Z
blue axis: +Y
black arrow: HY root local +Z or Kimodo hips-based heading
```

## Full Conversion

The MotionFix HY201 dataset has already been fully converted here:

```text
/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22
```

Reproduce it with:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/convert_motionfix_full.sh
```

The converter writes:

```text
manifest.jsonl
conversion_summary.json
stats/Mean.npy
stats/Std.npy
```

Current full conversion summary:

```text
source: /mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272
target: /mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22
files: 13460
frames: 1489149
splits: train=10774, val=660, test=2026
stats: /mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22/stats/{Mean.npy,Std.npy}
```

Full numeric audit:

```bash
cd /mnt/afs/UMO_debug/hy201_to_kimodo273
bash scripts/audit_motionfix_full.sh
```

Full audit output:

```text
/mnt/afs/UMO_debug/eval_runs/hy201_to_kimodo273_motionfix_full/audit_summary.json
```

Key full-QA result:

```text
bad_shape: []
non_finite: []
heading_norm_abs_err_max: 4.5053e-08
global_rot_orthogonality_abs_err_max: 1.1102e-15
foot_contact_min/max: 0.0 / 1.0
foot_contact_non_binary_frames: 0
inverse_source_root_abs_err_max: 3.7253e-09
inverse_local_rot_abs_err_max: 4.7684e-07
inverse_pos_rotation_vs_position_abs_err_max: 7.7486e-07
```

## Dataset Loader

```python
from hy201_to_kimodo273 import Kimodo273MotionDataset

dataset = Kimodo273MotionDataset(
    "/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22",
    split="train",
    normalize=False,
)
item = dataset[0]
motion = item["motion"]  # [T, 273], float32
```

For PyTorch:

```python
from torch.utils.data import DataLoader
from hy201_to_kimodo273 import Kimodo273TorchDataset, collate_kimodo273_batch

dataset = Kimodo273TorchDataset(
    "/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22",
    split="train",
)
loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_kimodo273_batch)
```
