"""Channel-by-channel semantic audit for HY201 -> Kimodo273 data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .geometry import (
    DIM_KIMODO273,
    K_FOOT_CONTACT_SLICE,
    K_GLOBAL_ROT_6D_SLICE,
    K_LOCAL_JOINT_POS_SLICE,
    K_ROOT_HEADING_SLICE,
    K_SMOOTH_ROOT_SLICE,
    K_VELOCITY_SLICE,
    decode_hy201_rot_trans,
    kimodo_cont6d_to_matrix,
    split_kimodo273,
)
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep


DEFAULT_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22")
DEFAULT_SOURCE_HY_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272")
SKIP_FILENAMES = {"Mean.npy", "Std.npy"}
EXPECTED_SLICES = {
    "smooth_root_pos": K_SMOOTH_ROOT_SLICE,
    "global_root_heading": K_ROOT_HEADING_SLICE,
    "local_joints_positions": K_LOCAL_JOINT_POS_SLICE,
    "global_rot_data": K_GLOBAL_ROT_6D_SLICE,
    "velocities": K_VELOCITY_SLICE,
    "foot_contacts": K_FOOT_CONTACT_SLICE,
}


def _slice_to_pair(value: slice) -> list[int]:
    return [int(value.start), int(value.stop)]


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def _update_max(summary: dict[str, object], key: str, value: float) -> None:
    summary[key] = max(float(summary[key]), float(value))


def _relative_source_path(source_hy_root: Path, output_root: Path, out_path: Path) -> Path:
    return source_hy_root / out_path.relative_to(output_root)


def semantic_audit_tree(
    *,
    root: Path,
    source_hy_root: Path,
    pattern: str,
    max_files: int,
    kimodo_root: Path,
    fps: int,
) -> dict[str, object]:
    root = root.expanduser().resolve()
    source_hy_root = source_hy_root.expanduser().resolve()
    files = sorted(path for path in root.glob(pattern) if path.is_file() and path.name not in SKIP_FILENAMES)
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise RuntimeError(f"No Kimodo273 files found under {root} with pattern {pattern!r}")

    skeleton, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=fps)

    official_slices = {name: _slice_to_pair(value) for name, value in motion_rep.slice_dict.items()}
    expected_slices = {name: _slice_to_pair(value) for name, value in EXPECTED_SLICES.items()}
    slice_matches_official = all(official_slices.get(name) == pair for name, pair in expected_slices.items())

    summary: dict[str, object] = {
        "root": str(root),
        "source_hy_root": str(source_hy_root),
        "kimodo_root": str(kimodo_root.expanduser().resolve()),
        "files_checked": 0,
        "frames_checked": 0,
        "missing_source_files": [],
        "bad_shape": [],
        "non_finite": [],
        "official_slice_dict": official_slices,
        "repo_expected_slices": expected_slices,
        "slice_matches_official": bool(slice_matches_official),
        "joint_names_match_smplx22": list(skeleton.bone_order_names),
        "parents": [int(x) for x in skeleton.joint_parents.detach().cpu().tolist()],
        "coordinate_contract": {
            "system": "right-handed",
            "up_axis": "Y+",
            "ground_plane": "XZ",
            "forward_reference": "+Z when first_heading_angle=0",
            "position_units": "meters",
            "raw_archive": "to_canonicalize=False",
        },
        "saved_vs_official_full_feature_abs_err_max": 0.0,
        "smooth_root_saved_vs_recomputed_abs_err_max": 0.0,
        "smooth_root_y_vs_source_root_y_abs_err_max": 0.0,
        "heading_saved_vs_hips_recomputed_abs_err_max": 0.0,
        "heading_norm_abs_err_max": 0.0,
        "local_joint_pos_saved_vs_recomputed_abs_err_max": 0.0,
        "local_joint_pos_xz_plus_smooth_root_vs_global_pos_abs_err_max": 0.0,
        "local_joint_pos_y_vs_global_y_abs_err_max": 0.0,
        "global_rot_saved_vs_fk_global_rot_abs_err_max": 0.0,
        "global_rot6d_saved_vs_official_cont6d_abs_err_max": 0.0,
        "velocity_saved_vs_global_finite_diff_abs_err_max": 0.0,
        "foot_contact_saved_vs_official_detector_abs_err_max": 0.0,
        "foot_contact_non_binary_frames": 0,
        "first_heading_zero_forward_vector": [0.0, 0.0, 1.0],
    }

    from kimodo.geometry import matrix_to_cont6d
    from kimodo.motion_rep.feature_utils import compute_heading_angle, compute_vel_xyz
    from kimodo.motion_rep.feet import foot_detect_from_pos_and_vel
    from kimodo.motion_rep.smooth_root import get_smooth_root_pos
    from kimodo.skeleton.kinematics import fk

    for path in tqdm(files, desc="Semantic audit"):
        saved = np.load(path)
        if saved.ndim != 2 or saved.shape[1] != DIM_KIMODO273:
            summary["bad_shape"].append({"path": str(path), "shape": list(saved.shape)})
            continue
        if not np.isfinite(saved).all():
            summary["non_finite"].append(str(path))
            continue

        source_path = _relative_source_path(source_hy_root, root, path)
        if not source_path.is_file():
            summary["missing_source_files"].append(str(source_path))
            continue

        hy201 = np.load(source_path)
        local_rot_np, root_pos_np = decode_hy201_rot_trans(hy201)
        local_rot = torch.from_numpy(local_rot_np[None]).to(dtype=torch.float32)
        root_pos = torch.from_numpy(root_pos_np[None]).to(dtype=torch.float32)

        with torch.no_grad():
            lengths = torch.tensor([root_pos.shape[1]], device=root_pos.device)
            global_rots, global_pos, local_origin = fk(local_rot, root_pos, skeleton)
            smooth_root = get_smooth_root_pos(root_pos)
            heading_angle = compute_heading_angle(global_pos, skeleton)
            heading = torch.stack([torch.cos(heading_angle), torch.sin(heading_angle)], dim=-1)
            hips_offset = root_pos - smooth_root
            hips_offset[..., 1] = root_pos[..., 1]
            local_pos = local_origin + hips_offset[:, :, None]
            velocities = compute_vel_xyz(global_pos, fps, lengths=lengths)
            contacts = foot_detect_from_pos_and_vel(global_pos, velocities, skeleton, 0.15, 0.10)
            global_rot_6d = matrix_to_cont6d(global_rots)
            official_full = motion_rep(
                local_rot,
                root_pos,
                to_normalize=False,
                to_canonicalize=False,
            )

        official_np = official_full.detach().cpu().numpy()[0].astype(np.float64)
        saved_np = saved.astype(np.float64, copy=False)
        channels = split_kimodo273(saved_np)
        n = min(saved_np.shape[0], official_np.shape[0])
        saved_np = saved_np[:n]
        official_np = official_np[:n]

        smooth_np = smooth_root.detach().cpu().numpy()[0][:n]
        heading_np = heading.detach().cpu().numpy()[0][:n]
        local_pos_np = local_pos.detach().cpu().numpy()[0][:n]
        global_pos_np = global_pos.detach().cpu().numpy()[0][:n]
        global_rot_np = global_rots.detach().cpu().numpy()[0][:n]
        global_rot_6d_np = global_rot_6d.detach().cpu().numpy()[0][:n]
        velocity_np = velocities.detach().cpu().numpy()[0][:n]
        contacts_np = contacts.detach().cpu().numpy()[0][:n]

        _update_max(summary, "saved_vs_official_full_feature_abs_err_max", _max_abs(saved_np, official_np))
        _update_max(
            summary,
            "smooth_root_saved_vs_recomputed_abs_err_max",
            _max_abs(channels.smooth_root_pos[:n], smooth_np),
        )
        _update_max(
            summary,
            "smooth_root_y_vs_source_root_y_abs_err_max",
            _max_abs(channels.smooth_root_pos[:n, 1], root_pos_np[:n, 1]),
        )
        _update_max(
            summary,
            "heading_saved_vs_hips_recomputed_abs_err_max",
            _max_abs(channels.global_root_heading[:n], heading_np),
        )
        _update_max(
            summary,
            "heading_norm_abs_err_max",
            float(np.max(np.abs(np.linalg.norm(channels.global_root_heading[:n], axis=-1) - 1.0))),
        )
        _update_max(
            summary,
            "local_joint_pos_saved_vs_recomputed_abs_err_max",
            _max_abs(channels.local_joints_positions[:n], local_pos_np),
        )

        reconstructed_global_from_pos = channels.local_joints_positions[:n].copy()
        reconstructed_global_from_pos[..., 0] += channels.smooth_root_pos[:n, None, 0]
        reconstructed_global_from_pos[..., 2] += channels.smooth_root_pos[:n, None, 2]
        _update_max(
            summary,
            "local_joint_pos_xz_plus_smooth_root_vs_global_pos_abs_err_max",
            _max_abs(reconstructed_global_from_pos[..., [0, 2]], global_pos_np[..., [0, 2]]),
        )
        _update_max(
            summary,
            "local_joint_pos_y_vs_global_y_abs_err_max",
            _max_abs(channels.local_joints_positions[:n, :, 1], global_pos_np[:, :, 1]),
        )

        saved_global_rot = kimodo_cont6d_to_matrix(channels.global_rot_data[:n])
        _update_max(
            summary,
            "global_rot_saved_vs_fk_global_rot_abs_err_max",
            _max_abs(saved_global_rot, global_rot_np),
        )
        _update_max(
            summary,
            "velocity_saved_vs_global_finite_diff_abs_err_max",
            _max_abs(channels.velocities[:n], velocity_np),
        )
        _update_max(
            summary,
            "foot_contact_saved_vs_official_detector_abs_err_max",
            _max_abs(channels.foot_contacts[:n], contacts_np),
        )

        non_binary = np.logical_not(
            np.isclose(channels.foot_contacts[:n], 0.0) | np.isclose(channels.foot_contacts[:n], 1.0)
        )
        summary["foot_contact_non_binary_frames"] += int(non_binary.any(axis=1).sum())

        # A direct 6D layout check: saved cont6d should be official first-column then second-column.
        _update_max(
            summary,
            "global_rot6d_saved_vs_official_cont6d_abs_err_max",
            _max_abs(channels.global_rot_data[:n], global_rot_6d_np),
        )
        summary["files_checked"] += 1
        summary["frames_checked"] += int(n)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--source-hy-root", type=Path, default=DEFAULT_SOURCE_HY_ROOT)
    parser.add_argument("--pattern", type=str, default="**/*.npy")
    parser.add_argument("--max-files", type=int, default=0, help="0 means all matched files.")
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--write-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = semantic_audit_tree(
        root=args.root,
        source_hy_root=args.source_hy_root,
        pattern=args.pattern,
        max_files=args.max_files,
        kimodo_root=args.kimodo_root,
        fps=args.fps,
    )
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
