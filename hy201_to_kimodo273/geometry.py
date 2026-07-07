"""Representation constants and rotation helpers for HY201 and Kimodo273.

The main trap in this conversion is the 6D rotation layout:

* HY-Motion o6dp stores the first two matrix columns interleaved by row:
  ``R[..., :, :2].reshape(6)``. Identity is ``[1, 0, 0, 1, 0, 0]``.
* Kimodo stores continuous 6D as first column followed by second column:
  ``concat(R[..., :, 0], R[..., :, 1])``. Identity is
  ``[1, 0, 0, 0, 1, 0]``.

Do not copy the rotation channels directly. Decode HY201 to matrices first,
then let Kimodo's official representation code encode global rotations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NUM_JOINTS = 22
DIM_HY201 = 201
DIM_KIMODO273 = 273

HY_TRANSL_SLICE = slice(0, 3)
HY_ROOT_ROT_6D_SLICE = slice(3, 9)
HY_BODY_ROT_6D_SLICE = slice(9, 135)
HY_AUX_POS_SLICE = slice(135, 201)

K_SMOOTH_ROOT_SLICE = slice(0, 3)
K_ROOT_HEADING_SLICE = slice(3, 5)
K_LOCAL_JOINT_POS_SLICE = slice(5, 71)
K_GLOBAL_ROT_6D_SLICE = slice(71, 203)
K_VELOCITY_SLICE = slice(203, 269)
K_FOOT_CONTACT_SLICE = slice(269, 273)

SMPLX22_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]

SMPLX22_PARENTS = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19],
    dtype=np.int64,
)


@dataclass(frozen=True)
class Kimodo273Channels:
    smooth_root_pos: np.ndarray
    global_root_heading: np.ndarray
    local_joints_positions: np.ndarray
    global_rot_data: np.ndarray
    velocities: np.ndarray
    foot_contacts: np.ndarray


def _normalize(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.maximum(norm, eps)


def validate_hy201(hy201: np.ndarray) -> np.ndarray:
    hy201 = np.asarray(hy201)
    if hy201.ndim != 2 or hy201.shape[1] != DIM_HY201:
        raise ValueError(f"Expected HY201 shape [T,{DIM_HY201}], got {hy201.shape}")
    if not np.isfinite(hy201).all():
        raise ValueError("HY201 clip contains non-finite values")
    return hy201.astype(np.float64, copy=False)


def validate_kimodo273(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != DIM_KIMODO273:
        raise ValueError(f"Expected Kimodo273 shape [T,{DIM_KIMODO273}], got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Kimodo273 clip contains non-finite values")
    return features.astype(np.float64, copy=False)


def hymotion_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """Decode HY-Motion interleaved-column 6D rotations to matrices."""
    d6 = np.asarray(d6, dtype=np.float64)
    if d6.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6, got {d6.shape}")
    x = d6.reshape(*d6.shape[:-1], 3, 2)
    a1 = x[..., 0]
    a2 = x[..., 1]
    b1 = _normalize(a1)
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-1)


def matrix_to_hymotion_6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices [...,3,3], got {matrix.shape}")
    return matrix[..., :, :2].reshape(*matrix.shape[:-2], 6)


def kimodo_cont6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """Decode Kimodo cont6d rotations to matrices."""
    d6 = np.asarray(d6, dtype=np.float64)
    if d6.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6, got {d6.shape}")
    a1 = d6[..., :3]
    a2 = d6[..., 3:]
    b1 = _normalize(a1)
    b2 = _normalize(a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-1)


def matrix_to_kimodo_cont6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices [...,3,3], got {matrix.shape}")
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def decode_hy201_rot_trans(hy201: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode HY201 into local rotation matrices and root translations.

    Returns:
        ``local_rot_mats`` with shape ``[T,22,3,3]`` and ``root_positions`` with
        shape ``[T,3]``. The joint order is SMPL-X body-22 / HY WoodenMesh order.
    """
    hy201 = validate_hy201(hy201)
    nframes = hy201.shape[0]
    root = hymotion_6d_to_matrix(hy201[:, HY_ROOT_ROT_6D_SLICE]).reshape(nframes, 1, 3, 3)
    body = hymotion_6d_to_matrix(hy201[:, HY_BODY_ROT_6D_SLICE].reshape(nframes, 21, 6))
    rotations = np.concatenate([root, body], axis=1)
    translation = hy201[:, HY_TRANSL_SLICE].astype(np.float64, copy=False)
    return rotations, translation


def split_kimodo273(features: np.ndarray) -> Kimodo273Channels:
    features = validate_kimodo273(features)
    nframes = features.shape[0]
    return Kimodo273Channels(
        smooth_root_pos=features[:, K_SMOOTH_ROOT_SLICE],
        global_root_heading=features[:, K_ROOT_HEADING_SLICE],
        local_joints_positions=features[:, K_LOCAL_JOINT_POS_SLICE].reshape(nframes, NUM_JOINTS, 3),
        global_rot_data=features[:, K_GLOBAL_ROT_6D_SLICE].reshape(nframes, NUM_JOINTS, 6),
        velocities=features[:, K_VELOCITY_SLICE].reshape(nframes, NUM_JOINTS, 3),
        foot_contacts=features[:, K_FOOT_CONTACT_SLICE],
    )


def face_forward_from_hy_rotations(local_rot_mats: np.ndarray) -> np.ndarray:
    """World-space forward direction of HY root local +Z."""
    local_rot_mats = np.asarray(local_rot_mats, dtype=np.float64)
    return (local_rot_mats[:, 0] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).astype(np.float64)


def face_forward_from_kimodo_heading(global_root_heading: np.ndarray) -> np.ndarray:
    """Horizontal face direction implied by Kimodo heading ``[cos(theta), sin(theta)]``."""
    heading = np.asarray(global_root_heading, dtype=np.float64)
    if heading.ndim != 2 or heading.shape[1] != 2:
        raise ValueError(f"Expected [T,2] heading, got {heading.shape}")
    cos = heading[:, 0]
    sin = heading[:, 1]
    forward = np.stack([sin, np.zeros_like(cos), cos], axis=-1)
    return _normalize(forward)


def summarize_array(name: str, array: np.ndarray) -> dict[str, object]:
    arr = np.asarray(array, dtype=np.float64)
    return {
        f"{name}_shape": list(arr.shape),
        f"{name}_min": float(np.min(arr)),
        f"{name}_max": float(np.max(arr)),
        f"{name}_mean": float(np.mean(arr)),
        f"{name}_abs_max": float(np.max(np.abs(arr))),
    }
