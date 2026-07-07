"""Convert HY201 o6dp clips to official Kimodo SMPLX22 273D features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .geometry import DIM_KIMODO273, decode_hy201_rot_trans
from .kimodo_bridge import DEFAULT_KIMODO_ROOT, load_kimodo_motion_rep


DEFAULT_INPUT_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/hymotion201_o6dp_hml272")
DEFAULT_OUTPUT_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22")
SKIP_FILENAMES = {"Mean.npy", "Std.npy"}


def hy201_to_kimodo273_array(
    hy201: np.ndarray,
    motion_rep,
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Convert one raw HY201 clip to raw Kimodo273 features."""
    local_rot_mats, root_positions = decode_hy201_rot_trans(hy201)
    local = torch.from_numpy(local_rot_mats).to(device=device, dtype=torch.float32)
    root = torch.from_numpy(root_positions).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        features = motion_rep(
            local[None],
            root[None],
            to_normalize=False,
            to_canonicalize=False,
        ).squeeze(0)
    out = features.detach().cpu().numpy().astype(np.float32)
    if out.ndim != 2 or out.shape[1] != DIM_KIMODO273:
        raise RuntimeError(f"Kimodo returned unexpected shape {out.shape}")
    return out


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

    with manifest_path.open("w", encoding="utf-8") as manifest:
        for path in tqdm(files, desc="HY201 -> Kimodo273"):
            rel = path.relative_to(input_root)
            out_path = output_root / rel
            if out_path.exists() and not force:
                skipped += 1
                continue
            hy201 = np.load(path)
            kimodo = hy201_to_kimodo273_array(hy201, motion_rep, device=device)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, kimodo)
            sums += kimodo.astype(np.float64).sum(axis=0)
            sums_sq += np.square(kimodo.astype(np.float64)).sum(axis=0)
            frame_count += int(kimodo.shape[0])
            converted += 1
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
