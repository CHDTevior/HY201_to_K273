"""Render HY WoodenMesh and Kimodo SMPLX22 canonical zero-pose rest poses."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .geometry import SMPLX22_PARENTS
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep
from .visualize_compare import DEFAULT_HY_MOTION_ROOT, draw_face_arrow, draw_ground_and_axes, draw_parent_skeleton, set_axes


def compute_bounds(points: list[np.ndarray]) -> tuple[float, float, float, float, float, float]:
    flat = np.concatenate([p.reshape(-1, 3) for p in points if p.size], axis=0)
    flat = np.concatenate([flat, np.zeros((1, 3))], axis=0)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = max(float(np.max(maxs - mins)) / 2.0 + 0.25, 1.0)
    return (
        center[0] - radius,
        center[0] + radius,
        min(0.0, center[1] - radius),
        center[1] + radius,
        center[2] - radius,
        center[2] + radius,
    )


def load_hy_rest(hy_motion_root: Path) -> tuple[np.ndarray, np.ndarray]:
    hy_motion_root = hy_motion_root.expanduser().resolve()
    asset_root = hy_motion_root / "scripts" / "gradio" / "static" / "assets" / "dump_wooden"
    sys.path.insert(0, str(hy_motion_root))
    from hymotion.pipeline.body_model import WoodenMesh

    model = WoodenMesh(str(asset_root))
    model.eval()
    with torch.no_grad():
        identity = np.tile(np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32), (1, 22, 1))
        trans = torch.zeros((1, 3), dtype=torch.float32)
        out = model.forward({"rot6d": torch.from_numpy(identity), "trans": trans})
        joints = out["keypoints3d"].detach().cpu().numpy()[0, :22]
    parents = np.asarray(model.parents.detach().cpu().numpy()[:22], dtype=np.int64)
    return joints, parents


def load_kimodo_rest(kimodo_root: Path, fps: int) -> tuple[np.ndarray, np.ndarray]:
    skeleton, _ = load_kimodo_motion_rep(kimodo_root, fps=fps)
    local = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3).repeat(1, skeleton.nbjoints, 1, 1)
    root = torch.zeros((1, 3), dtype=torch.float32)
    with torch.no_grad():
        _, posed, _ = skeleton.fk(local, root)
    return posed.detach().cpu().numpy()[0], np.asarray(skeleton.joint_parents.detach().cpu().numpy(), dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--hy-motion-root", type=Path, default=DEFAULT_HY_MOTION_ROOT)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hy_joints, hy_parents = load_hy_rest(args.hy_motion_root)
    kimodo_joints, kimodo_parents = load_kimodo_rest(args.kimodo_root, args.fps)
    bounds = compute_bounds([hy_joints, kimodo_joints])

    fig = plt.figure(figsize=(14, 7), dpi=170)
    ax_hy = fig.add_subplot(121, projection="3d")
    ax_k = fig.add_subplot(122, projection="3d")
    for ax in (ax_hy, ax_k):
        draw_ground_and_axes(ax, bounds)
        set_axes(ax, bounds)
    draw_parent_skeleton(ax_hy, hy_joints, hy_parents, color="#d9480f", label="HY WoodenMesh zero rot")
    draw_face_arrow(ax_hy, hy_joints[0], np.array([0.0, 0.0, 1.0]), color="#111827", label="+Z forward", text="+Z")
    ax_hy.set_title("HY201 rest: WoodenMesh identity o6dp")
    draw_parent_skeleton(ax_k, kimodo_joints, kimodo_parents, color="#1f6feb", label="Kimodo SMPLX22 identity")
    draw_face_arrow(ax_k, kimodo_joints[0], np.array([0.0, 0.0, 1.0]), color="#111827", label="+Z forward", text="+Z")
    ax_k.set_title("Kimodo rest: SMPLX22 identity local rotations")
    fig.suptitle("Rest pose check | Y-up, +Z forward, XZ ground")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"[ok] wrote {args.output}")


if __name__ == "__main__":
    main()
