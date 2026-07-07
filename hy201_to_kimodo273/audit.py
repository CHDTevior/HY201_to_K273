"""Numeric QA for HY201 -> Kimodo273 conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .geometry import (
    DIM_KIMODO273,
    HY_AUX_POS_SLICE,
    kimodo_cont6d_to_matrix,
    split_kimodo273,
    validate_kimodo273,
)
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep


SKIP_FILENAMES = {"Mean.npy", "Std.npy"}


def _update_minmax(summary: dict[str, object], key: str, values: np.ndarray) -> None:
    mins = values.reshape(-1, values.shape[-1]).min(axis=0)
    maxs = values.reshape(-1, values.shape[-1]).max(axis=0)
    summary[f"{key}_min"] = np.minimum(summary[f"{key}_min"], mins).tolist()
    summary[f"{key}_max"] = np.maximum(summary[f"{key}_max"], maxs).tolist()


def _source_hy_path(source_hy_root: Path | None, output_root: Path, out_path: Path) -> Path | None:
    if source_hy_root is None:
        return None
    rel = out_path.relative_to(output_root)
    candidate = source_hy_root / rel
    return candidate if candidate.is_file() else None


def audit_tree(
    *,
    root: Path,
    pattern: str,
    max_files: int,
    source_hy_root: Path | None,
    kimodo_root: Path,
    fps: int,
    inverse_check_files: int,
) -> dict[str, object]:
    root = root.expanduser().resolve()
    source_hy_root = source_hy_root.expanduser().resolve() if source_hy_root is not None else None
    files = sorted(path for path in root.glob(pattern) if path.is_file() and path.name not in SKIP_FILENAMES)
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise RuntimeError(f"No Kimodo273 files found under {root} with pattern {pattern!r}")

    skeleton, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=fps)

    summary: dict[str, object] = {
        "root": str(root),
        "source_hy_root": str(source_hy_root) if source_hy_root else None,
        "kimodo_root": str(kimodo_root.expanduser().resolve()),
        "files_checked": 0,
        "frames_checked": 0,
        "bad_shape": [],
        "non_finite": [],
        "global_min": float("inf"),
        "global_max": float("-inf"),
        "abs_max": 0.0,
        "smooth_root_min": [float("inf")] * 3,
        "smooth_root_max": [float("-inf")] * 3,
        "local_joints_pos_min": [float("inf")] * 3,
        "local_joints_pos_max": [float("-inf")] * 3,
        "velocity_min": [float("inf")] * 3,
        "velocity_max": [float("-inf")] * 3,
        "heading_norm_abs_err_max": 0.0,
        "global_rot_orthogonality_abs_err_max": 0.0,
        "foot_contact_min": float("inf"),
        "foot_contact_max": float("-inf"),
        "foot_contact_mean": 0.0,
        "foot_contact_non_binary_frames": 0,
        "inverse_root_abs_err_max": None,
        "inverse_source_root_abs_err_max": None,
        "inverse_local_rot_abs_err_max": None,
        "inverse_pos_rotation_vs_position_abs_err_max": None,
        "hy_aux_vs_kimodo_local_pos_l2_mean": None,
        "hy_aux_vs_kimodo_local_pos_l2_p95": None,
    }
    contact_sum = 0.0
    contact_count = 0
    inverse_root_max = 0.0
    inverse_source_root_max = 0.0
    inverse_local_rot_max = 0.0
    inverse_pos_max = 0.0
    aux_l2_values: list[np.ndarray] = []
    inv_checked = 0

    for path in tqdm(files, desc="Auditing Kimodo273"):
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != DIM_KIMODO273:
            summary["bad_shape"].append({"path": str(path), "shape": list(arr.shape)})
            continue
        if not np.isfinite(arr).all():
            summary["non_finite"].append(str(path))
            continue
        features = validate_kimodo273(arr)
        channels = split_kimodo273(features)
        heading_norm = np.linalg.norm(channels.global_root_heading, axis=-1)
        summary["heading_norm_abs_err_max"] = max(
            float(summary["heading_norm_abs_err_max"]),
            float(np.max(np.abs(heading_norm - 1.0))),
        )
        rot_mats = kimodo_cont6d_to_matrix(channels.global_rot_data)
        ortho = rot_mats @ np.swapaxes(rot_mats, -1, -2)
        ident = np.eye(3, dtype=np.float64)[None, None]
        summary["global_rot_orthogonality_abs_err_max"] = max(
            float(summary["global_rot_orthogonality_abs_err_max"]),
            float(np.max(np.abs(ortho - ident))),
        )
        contacts = channels.foot_contacts
        non_binary = np.logical_not(np.isclose(contacts, 0.0) | np.isclose(contacts, 1.0))
        summary["foot_contact_non_binary_frames"] += int(non_binary.any(axis=1).sum())
        contact_sum += float(contacts.sum())
        contact_count += int(contacts.size)

        summary["global_min"] = min(float(summary["global_min"]), float(features.min()))
        summary["global_max"] = max(float(summary["global_max"]), float(features.max()))
        summary["abs_max"] = max(float(summary["abs_max"]), float(np.abs(features).max()))
        summary["foot_contact_min"] = min(float(summary["foot_contact_min"]), float(contacts.min()))
        summary["foot_contact_max"] = max(float(summary["foot_contact_max"]), float(contacts.max()))
        _update_minmax(summary, "smooth_root", channels.smooth_root_pos)
        _update_minmax(summary, "local_joints_pos", channels.local_joints_positions)
        _update_minmax(summary, "velocity", channels.velocities)
        summary["files_checked"] += 1
        summary["frames_checked"] += int(features.shape[0])

        if inv_checked < inverse_check_files:
            with torch.no_grad():
                tensor = torch.from_numpy(features[None].astype(np.float32))
                out_rot = motion_rep.inverse(tensor, is_normalized=False, posed_joints_from="rotations")
                out_pos = motion_rep.inverse(tensor, is_normalized=False, posed_joints_from="positions")
            root_rot = out_rot["root_positions"].detach().cpu().numpy()[0]
            root_pos = out_pos["root_positions"].detach().cpu().numpy()[0]
            local_rot = out_rot["local_rot_mats"].detach().cpu().numpy()[0]
            posed_rot = out_rot["posed_joints"].detach().cpu().numpy()[0]
            posed_pos = out_pos["posed_joints"].detach().cpu().numpy()[0]
            inverse_root_max = max(inverse_root_max, float(np.max(np.abs(root_rot - root_pos))))
            inverse_pos_max = max(inverse_pos_max, float(np.max(np.abs(posed_rot - posed_pos))))

            source_path = _source_hy_path(source_hy_root, root, path)
            if source_path is not None:
                from .geometry import decode_hy201_rot_trans

                source_hy = np.load(source_path)
                source_rot, source_root = decode_hy201_rot_trans(source_hy)
                n = min(source_rot.shape[0], local_rot.shape[0])
                inverse_local_rot_max = max(inverse_local_rot_max, float(np.max(np.abs(source_rot[:n] - local_rot[:n]))))
                inverse_source_root_max = max(
                    inverse_source_root_max,
                    float(np.max(np.abs(source_root[:n] - root_rot[:n]))),
                )

                aux = source_hy[:n, HY_AUX_POS_SLICE].reshape(n, 22, 3)
                kimodo_local = channels.local_joints_positions[:n] - channels.local_joints_positions[:n, 0:1]
                aux_l2_values.append(np.linalg.norm(aux - kimodo_local, axis=-1).reshape(-1))
            inv_checked += 1

    summary["foot_contact_mean"] = contact_sum / max(contact_count, 1)
    if inv_checked > 0:
        summary["inverse_root_abs_err_max"] = inverse_root_max
        summary["inverse_source_root_abs_err_max"] = inverse_source_root_max if source_hy_root is not None else None
        summary["inverse_local_rot_abs_err_max"] = inverse_local_rot_max if source_hy_root is not None else None
        summary["inverse_pos_rotation_vs_position_abs_err_max"] = inverse_pos_max
    if aux_l2_values:
        aux_l2 = np.concatenate(aux_l2_values)
        summary["hy_aux_vs_kimodo_local_pos_l2_mean"] = float(np.mean(aux_l2))
        summary["hy_aux_vs_kimodo_local_pos_l2_p95"] = float(np.percentile(aux_l2, 95))
    summary["skeleton_joint_names"] = list(skeleton.bone_order_names)
    summary["skeleton_parents"] = [int(x) for x in skeleton.joint_parents.detach().cpu().tolist()]
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pattern", type=str, default="**/*.npy")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--source-hy-root", type=Path, default=None)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--inverse-check-files", type=int, default=20)
    parser.add_argument("--write-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = audit_tree(
        root=args.root,
        pattern=args.pattern,
        max_files=args.max_files,
        source_hy_root=args.source_hy_root,
        kimodo_root=args.kimodo_root,
        fps=args.fps,
        inverse_check_files=args.inverse_check_files,
    )
    if args.write_json is not None:
        args.write_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
