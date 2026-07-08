"""Convert HY201 o6dp clips to official Kimodo SMPLX22 273D features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import einops
import numpy as np
import torch
from tqdm import tqdm

from .geometry import DIM_KIMODO273, decode_hy201_rot_trans
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep


DEFAULT_INPUT_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272")
DEFAULT_OUTPUT_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22")
SKIP_FILENAMES = {"Mean.npy", "Std.npy"}


def _is_singular_smoothing_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return "singular" in message and ("smooth" in message or "factor" in message)


def _smooth_root_pos_or_fallback(root_positions: torch.Tensor) -> tuple[torch.Tensor, bool, str | None]:
    """Run Kimodo's smooth-root solver, falling back for singular short clips.

    Kimodo's official ADMM smoother can produce a singular sparse system for
    very short or degenerate trajectories. The fallback keeps the same channel
    semantics and units, but leaves root XZ unsmoothed for that clip while still
    preserving Y exactly.
    """
    from kimodo.motion_rep.smooth_root import get_smooth_root_pos

    try:
        return get_smooth_root_pos(root_positions), False, None
    except RuntimeError as exc:
        if not _is_singular_smoothing_error(exc):
            raise
        return root_positions.clone(), True, str(exc)


def build_kimodo273_tensors(
    local_joint_rots: torch.Tensor,
    root_positions: torch.Tensor,
    motion_rep,
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, object]]:
    """Reproduce official Kimodo273 packing with a smooth-root fallback."""
    from kimodo.geometry import matrix_to_cont6d
    from kimodo.motion_rep.feature_utils import compute_heading_angle, compute_vel_xyz
    from kimodo.motion_rep.feet import foot_detect_from_pos_and_vel
    from kimodo.skeleton.kinematics import fk

    if local_joint_rots.ndim != 5 or root_positions.ndim != 3:
        raise ValueError(
            f"Expected local rotations [B,T,J,3,3] and root positions [B,T,3], "
            f"got {tuple(local_joint_rots.shape)} and {tuple(root_positions.shape)}"
        )

    lengths = torch.full(
        (local_joint_rots.shape[0],),
        int(local_joint_rots.shape[1]),
        dtype=torch.long,
        device=local_joint_rots.device,
    )

    global_rots, global_pos, local_origin = fk(local_joint_rots, root_positions, motion_rep.skeleton)
    heading_angle = compute_heading_angle(global_pos, motion_rep.skeleton)
    heading = torch.stack([torch.cos(heading_angle), torch.sin(heading_angle)], dim=-1)

    smooth_root, smooth_fallback, smooth_fallback_reason = _smooth_root_pos_or_fallback(root_positions)
    hips_offset = root_positions - smooth_root
    hips_offset[..., 1] = root_positions[..., 1]
    local_pos = local_origin + hips_offset[:, :, None]

    velocity_fallback = False
    if local_joint_rots.shape[1] < 2:
        velocities = torch.zeros_like(global_pos)
        velocity_fallback = True
    else:
        velocities = compute_vel_xyz(global_pos, motion_rep.fps, lengths=lengths)
    contacts = foot_detect_from_pos_and_vel(global_pos, velocities, motion_rep.skeleton, 0.15, 0.10)
    global_rot_6d = matrix_to_cont6d(global_rots)

    features, _ = einops.pack(
        [
            smooth_root,
            heading,
            local_pos,
            global_rot_6d,
            velocities,
            contacts,
        ],
        "batch time *",
    )
    components = {
        "smooth_root_pos": smooth_root,
        "global_root_heading": heading,
        "local_joints_positions": local_pos,
        "global_rot_data": global_rot_6d,
        "velocities": velocities,
        "foot_contacts": contacts,
        "global_joints_rots": global_rots,
        "global_joints_positions": global_pos,
    }
    info: dict[str, object] = {
        "smooth_root_fallback": bool(smooth_fallback),
        "smooth_root_fallback_reason": smooth_fallback_reason,
        "velocity_single_frame_fallback": bool(velocity_fallback),
    }
    return features, components, info


def hy201_to_kimodo273_array(
    hy201: np.ndarray,
    motion_rep,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Convert one raw HY201 clip to raw Kimodo273 features."""
    out, _ = hy201_to_kimodo273_array_with_info(hy201, motion_rep, device=device)
    return out


def hy201_to_kimodo273_array_with_info(
    hy201: np.ndarray,
    motion_rep,
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, object]]:
    """Convert one raw HY201 clip and return conversion edge-case metadata."""
    local_rot_mats, root_positions = decode_hy201_rot_trans(hy201)
    local = torch.from_numpy(local_rot_mats).to(device=device, dtype=torch.float32)
    root = torch.from_numpy(root_positions).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        features, _, info = build_kimodo273_tensors(local[None], root[None], motion_rep)
        features = features.squeeze(0)
    out = features.detach().cpu().numpy().astype(np.float32)
    if out.ndim != 2 or out.shape[1] != DIM_KIMODO273:
        raise RuntimeError(f"Kimodo returned unexpected shape {out.shape}")
    return out, info


def collect_input_files(root: Path, pattern: str, max_files: int) -> list[Path]:
    files = sorted(path for path in root.glob(pattern) if path.is_file() and path.name not in SKIP_FILENAMES)
    if max_files > 0:
        files = files[:max_files]
    return files


def _write_stats(output_root: Path, sums: np.ndarray, sums_sq: np.ndarray, frame_count: int) -> None:
    stats_root = output_root / "stats"
    stats_root.mkdir(parents=True, exist_ok=True)
    mean = sums / max(frame_count, 1)
    var = np.maximum(sums_sq / max(frame_count, 1) - np.square(mean), 1e-12)
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    np.save(stats_root / "Mean.npy", mean.astype(np.float32))
    np.save(stats_root / "Std.npy", std.astype(np.float32))


def convert_tree(
    *,
    input_root: Path,
    output_root: Path,
    pattern: str,
    kimodo_root: Path,
    fps: int,
    device: str,
    max_files: int,
    force: bool,
) -> dict[str, object]:
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    files = collect_input_files(input_root, pattern, max_files)
    if not files:
        raise RuntimeError(f"No input .npy files found under {input_root} with pattern {pattern!r}")

    _, motion_rep = load_kimodo_motion_rep(kimodo_root, fps=fps)

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.jsonl"
    summary_path = output_root / "conversion_summary.json"
    sums = np.zeros((DIM_KIMODO273,), dtype=np.float64)
    sums_sq = np.zeros((DIM_KIMODO273,), dtype=np.float64)
    frame_count = 0
    converted = 0
    skipped = 0
    smooth_root_fallback_files = 0
    smooth_root_fallback_examples: list[dict[str, str]] = []
    velocity_single_frame_fallback_files = 0

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for path in tqdm(files, desc="HY201 -> Kimodo273"):
            rel = path.relative_to(input_root)
            out_path = output_root / rel
            if out_path.exists() and not force:
                skipped += 1
                continue
            hy201 = np.load(path)
            kimodo, info = hy201_to_kimodo273_array_with_info(hy201, motion_rep, device=device)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, kimodo)
            sums += kimodo.astype(np.float64).sum(axis=0)
            sums_sq += np.square(kimodo.astype(np.float64)).sum(axis=0)
            frame_count += int(kimodo.shape[0])
            converted += 1
            if info.get("smooth_root_fallback"):
                smooth_root_fallback_files += 1
                if len(smooth_root_fallback_examples) < 20:
                    smooth_root_fallback_examples.append(
                        {
                            "input": str(path),
                            "relative_path": str(rel),
                            "reason": str(info.get("smooth_root_fallback_reason")),
                        }
                    )
            if info.get("velocity_single_frame_fallback"):
                velocity_single_frame_fallback_files += 1
            manifest.write(
                json.dumps(
                    {
                        "input": str(path),
                        "output": str(out_path),
                        "relative_path": str(rel),
                        "frames": int(kimodo.shape[0]),
                        "dim": DIM_KIMODO273,
                        "fps": fps,
                        "source_representation": "HY201_o6dp",
                        "target_representation": "Kimodo273_SMPLX22",
                        "smooth_root_fallback": bool(info.get("smooth_root_fallback")),
                        "velocity_single_frame_fallback": bool(info.get("velocity_single_frame_fallback")),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    if converted:
        _write_stats(output_root, sums, sums_sq, frame_count)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "kimodo_root": str(kimodo_root.expanduser().resolve()),
        "pattern": pattern,
        "fps": fps,
        "device": device,
        "files_found": len(files),
        "files_converted": converted,
        "files_skipped_existing": skipped,
        "frames_converted": frame_count,
        "smooth_root_fallback_files": smooth_root_fallback_files,
        "smooth_root_fallback_examples": smooth_root_fallback_examples,
        "velocity_single_frame_fallback_files": velocity_single_frame_fallback_files,
        "manifest": str(manifest_path),
        "stats_mean": str(output_root / "stats" / "Mean.npy") if converted else None,
        "stats_std": str(output_root / "stats" / "Std.npy") if converted else None,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pattern", type=str, default="**/*.npy")
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-files", type=int, default=0, help="0 means all matched files.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_tree(
        input_root=args.input_root,
        output_root=args.output_root,
        pattern=args.pattern,
        kimodo_root=args.kimodo_root,
        fps=args.fps,
        device=args.device,
        max_files=args.max_files,
        force=args.force,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
