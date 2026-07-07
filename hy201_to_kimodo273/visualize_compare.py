"""Render HY201 and Kimodo273 with their own channel rules side by side."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .convert import hy201_to_kimodo273_array
from .geometry import (
    SMPLX22_PARENTS,
    decode_hy201_rot_trans,
    face_forward_from_hy_rotations,
    face_forward_from_kimodo_heading,
    split_kimodo273,
)
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep


DEFAULT_HY_MOTION_ROOT = Path("/mnt/afs/UMO_debug/outside_material/HY-Motion-1.0")


@dataclass
class HyRenderData:
    keypoints_world: np.ndarray
    vertices_world: np.ndarray
    translation_world: np.ndarray
    face_forward: np.ndarray
    parents: np.ndarray
    mesh_min_y: float


@dataclass
class KimodoRenderData:
    posed_joints: np.ndarray
    root_positions: np.ndarray
    smooth_root_pos: np.ndarray
    face_forward: np.ndarray
    foot_contacts: np.ndarray
    parents: np.ndarray


def load_hy201_render_data(hy: np.ndarray, hy_motion_root: Path, *, ground_align: bool) -> HyRenderData:
    hy_motion_root = hy_motion_root.expanduser().resolve()
    asset_root = hy_motion_root / "scripts" / "gradio" / "static" / "assets" / "dump_wooden"
    if not asset_root.is_dir():
        raise FileNotFoundError(f"HY WoodenMesh assets not found: {asset_root}")
    sys.path.insert(0, str(hy_motion_root))
    from hymotion.pipeline.body_model import WoodenMesh

    rotations, translation = decode_hy201_rot_trans(hy)
    model = WoodenMesh(str(asset_root))
    model.eval()
    with torch.no_grad():
        rot6d = torch.from_numpy(hy[:, 3:135].reshape(hy.shape[0], 22, 6)).float()
        trans = torch.from_numpy(translation).float()
        out = model.forward({"rot6d": rot6d, "trans": trans})
        vertices = out["vertices"].detach().cpu().numpy()
        keypoints = out["keypoints3d"].detach().cpu().numpy()[:, :22]

    mesh_min_y = float(vertices[..., 1].min())
    translation_world = translation.copy()
    vertices_world = vertices.copy()
    if ground_align:
        translation_world[:, 1] -= mesh_min_y
        vertices_world[:, :, 1] -= mesh_min_y
    keypoints_world = keypoints + translation_world[:, None, :]
    return HyRenderData(
        keypoints_world=keypoints_world,
        vertices_world=vertices_world,
        translation_world=translation_world,
        face_forward=face_forward_from_hy_rotations(rotations),
        parents=np.asarray(model.parents.detach().cpu().numpy()[:22], dtype=np.int64),
        mesh_min_y=mesh_min_y,
    )


def load_kimodo_render_data(kimodo: np.ndarray, motion_rep, skeleton) -> KimodoRenderData:
    channels = split_kimodo273(kimodo)
    with torch.no_grad():
        out = motion_rep.inverse(
            torch.from_numpy(kimodo[None].astype(np.float32)),
            is_normalized=False,
            posed_joints_from="rotations",
        )
    return KimodoRenderData(
        posed_joints=out["posed_joints"].detach().cpu().numpy()[0],
        root_positions=out["root_positions"].detach().cpu().numpy()[0],
        smooth_root_pos=channels.smooth_root_pos,
        face_forward=face_forward_from_kimodo_heading(channels.global_root_heading),
        foot_contacts=channels.foot_contacts,
        parents=np.asarray(skeleton.joint_parents.detach().cpu().numpy(), dtype=np.int64),
    )


def draw_ground_and_axes(ax, bounds: tuple[float, float, float, float, float, float]) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    xgrid = np.linspace(xmin, xmax, 9)
    zgrid = np.linspace(zmin, zmax, 9)
    for x in xgrid:
        ax.plot([x, x], [zmin, zmax], [0, 0], color="#d0d7de", linewidth=0.5, alpha=0.7)
    for z in zgrid:
        ax.plot([xmin, xmax], [z, z], [0, 0], color="#d0d7de", linewidth=0.5, alpha=0.7)
    span = max(xmax - xmin, ymax - ymin, zmax - zmin)
    axis_len = max(span * 0.18, 0.25)
    ax.quiver(0, 0, 0, axis_len, 0, 0, color="#d62728", linewidth=2.0)
    ax.quiver(0, 0, 0, 0, axis_len, 0, color="#2ca02c", linewidth=2.0)
    ax.quiver(0, 0, 0, 0, 0, axis_len, color="#1f77b4", linewidth=2.0)
    ax.text(axis_len * 1.08, 0, 0, "+X", color="#d62728")
    ax.text(0, axis_len * 1.08, 0, "+Z", color="#2ca02c")
    ax.text(0, 0, axis_len * 1.08, "+Y", color="#1f77b4")


def set_axes(ax, bounds: tuple[float, float, float, float, float, float]) -> None:
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_zlim(ymin, ymax)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.view_init(elev=20, azim=-65)


def draw_parent_skeleton(ax, joints: np.ndarray, parents: np.ndarray, *, color: str, label: str) -> None:
    ax.scatter(joints[:, 0], joints[:, 2], joints[:, 1], s=11, c=color, depthshade=False)
    first = True
    for child, parent in enumerate(parents):
        if parent < 0 or parent >= joints.shape[0]:
            continue
        pts = joints[[parent, child]]
        ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], color=color, linewidth=1.8, label=label if first else None)
        first = False


def draw_face_arrow(ax, root: np.ndarray, direction: np.ndarray, *, color: str, label: str, text: str) -> None:
    norm = max(float(np.linalg.norm(direction)), 1e-8)
    direction = direction / norm
    ax.quiver(
        root[0],
        root[2],
        root[1],
        direction[0] * 0.45,
        direction[2] * 0.45,
        direction[1] * 0.45,
        color=color,
        linewidth=2.6,
        label=label,
    )
    ax.text(root[0], root[2], root[1] + 0.12, text, color=color)


def draw_trajectory(ax, roots: np.ndarray, *, color: str, label: str) -> None:
    if roots.shape[0] < 2:
        return
    ax.plot(roots[:, 0], roots[:, 2], roots[:, 1], color=color, linewidth=1.4, alpha=0.8, label=label)


def compute_common_bounds(points: list[np.ndarray], pad: float = 0.25) -> tuple[float, float, float, float, float, float]:
    flat = np.concatenate([p.reshape(-1, 3) for p in points if p.size], axis=0)
    flat = np.concatenate([flat, np.array([[0.0, 0.0, 0.0]])], axis=0)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    center = (mins + maxs) / 2.0
    radius = max(float(np.max(maxs - mins)) / 2.0 + pad, 1.0)
    ymin = min(0.0, center[1] - radius)
    ymax = center[1] + radius
    return (
        center[0] - radius,
        center[0] + radius,
        ymin,
        ymax,
        center[2] - radius,
        center[2] + radius,
    )


def render_compare_gif(
    *,
    hy_data: HyRenderData,
    kimodo_data: KimodoRenderData,
    out_path: Path,
    title: str,
    max_frames: int,
    stride: int,
    fps: int,
    vertex_budget: int,
) -> None:
    frame_count = min(hy_data.keypoints_world.shape[0], kimodo_data.posed_joints.shape[0], max_frames)
    frames = list(range(0, frame_count, max(1, stride)))
    vertex_stride = max(1, hy_data.vertices_world.shape[1] // max(1, vertex_budget))
    bounds = compute_common_bounds(
        [
            hy_data.keypoints_world[frames],
            hy_data.vertices_world[frames, ::vertex_stride],
            hy_data.translation_world[:frame_count],
            kimodo_data.posed_joints[frames],
            kimodo_data.root_positions[:frame_count],
            kimodo_data.smooth_root_pos[:frame_count],
        ]
    )

    images = []
    for frame_idx in frames:
        fig = plt.figure(figsize=(18, 8), dpi=150)
        ax_hy = fig.add_subplot(121, projection="3d")
        ax_k = fig.add_subplot(122, projection="3d")
        for ax in (ax_hy, ax_k):
            draw_ground_and_axes(ax, bounds)
            set_axes(ax, bounds)

        verts = hy_data.vertices_world[frame_idx, ::vertex_stride]
        ax_hy.scatter(verts[:, 0], verts[:, 2], verts[:, 1], s=1, c="#f59f00", alpha=0.22, depthshade=False)
        draw_parent_skeleton(ax_hy, hy_data.keypoints_world[frame_idx], hy_data.parents, color="#d9480f", label="HY WoodenMesh FK")
        draw_trajectory(ax_hy, hy_data.translation_world[: frame_idx + 1], color="#6f42c1", label="HY root path")
        draw_face_arrow(ax_hy, hy_data.translation_world[frame_idx], hy_data.face_forward[frame_idx], color="#111827", label="HY root +Z", text="HY +Z")
        ax_hy.set_title("HY201 rules: transl + HY rot6d + WoodenMesh")

        draw_parent_skeleton(
            ax_k,
            kimodo_data.posed_joints[frame_idx],
            kimodo_data.parents,
            color="#1f6feb",
            label="Kimodo SMPLX22 FK",
        )
        draw_trajectory(ax_k, kimodo_data.root_positions[: frame_idx + 1], color="#6f42c1", label="Kimodo root path")
        draw_trajectory(ax_k, kimodo_data.smooth_root_pos[: frame_idx + 1], color="#2f9e44", label="Kimodo smooth root")
        draw_face_arrow(
            ax_k,
            kimodo_data.root_positions[frame_idx],
            kimodo_data.face_forward[frame_idx],
            color="#111827",
            label="Kimodo hip heading",
            text="heading",
        )
        contacts = kimodo_data.foot_contacts[frame_idx]
        contact_text = "".join("1" if v > 0.5 else "0" for v in contacts)
        ax_k.text2D(0.02, 0.96, f"foot contacts Lankle,Ltoe,Rankle,Rtoe={contact_text}", transform=ax_k.transAxes)
        ax_k.set_title("Kimodo273 rules: official inverse + SMPLX22 FK")

        for ax in (ax_hy, ax_k):
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                by_label = dict(zip(labels, handles))
                ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=8)

        fig.suptitle(f"{title} | frame {frame_idx + 1}/{frame_count}")
        fig.tight_layout()
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, images, duration=1.0 / float(fps))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input-hy", type=Path, required=True)
    parser.add_argument("--input-kimodo", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kimodo-root", type=Path, default=DEFAULT_KIMODO_ROOT)
    parser.add_argument("--hy-motion-root", type=Path, default=DEFAULT_HY_MOTION_ROOT)
    parser.add_argument("--title", type=str, default="HY201 -> Kimodo273 visual check")
    parser.add_argument("--fps-source", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--gif-fps", type=int, default=15)
    parser.add_argument("--vertex-budget", type=int, default=900)
    parser.add_argument("--no-hy-ground-align", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    skeleton, motion_rep = load_kimodo_motion_rep(args.kimodo_root, fps=args.fps_source)
    hy = np.load(args.input_hy).astype(np.float64)
    kimodo = (
        np.load(args.input_kimodo).astype(np.float64)
        if args.input_kimodo is not None
        else hy201_to_kimodo273_array(hy, motion_rep).astype(np.float64)
    )
    hy_data = load_hy201_render_data(hy, args.hy_motion_root, ground_align=not args.no_hy_ground_align)
    kimodo_data = load_kimodo_render_data(kimodo, motion_rep, skeleton)
    render_compare_gif(
        hy_data=hy_data,
        kimodo_data=kimodo_data,
        out_path=args.output,
        title=args.title,
        max_frames=args.max_frames,
        stride=args.stride,
        fps=args.gif_fps,
        vertex_budget=args.vertex_budget,
    )
    print(f"[ok] wrote {args.output}")
    print(f"[info] HY mesh_min_y={hy_data.mesh_min_y:.6f}; ground_align={not args.no_hy_ground_align}")


if __name__ == "__main__":
    main()
