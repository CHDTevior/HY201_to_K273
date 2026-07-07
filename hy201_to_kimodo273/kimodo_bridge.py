"""Thin import bridge to the official Kimodo repository."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


DEFAULT_KIMODO_ROOT = Path("/mnt/afs/UMO_debug/outside_material/kimodo")


def add_kimodo_to_path(kimodo_root: str | Path = DEFAULT_KIMODO_ROOT) -> Path:
    """Put a cloned Kimodo repo or installed package root on ``sys.path``."""
    root = Path(kimodo_root).expanduser().resolve()
    candidates = [root, root / "src"]
    for candidate in candidates:
        if (candidate / "kimodo").is_dir():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return candidate
    raise FileNotFoundError(f"Could not find a kimodo package under {root} or {root / 'src'}")


def load_kimodo_motion_rep(
    kimodo_root: str | Path = DEFAULT_KIMODO_ROOT,
    *,
    fps: int = 30,
) -> tuple[Any, Any]:
    """Instantiate official ``SMPLXSkeleton22`` and ``KimodoMotionRep``."""
    add_kimodo_to_path(kimodo_root)
    from kimodo.motion_rep.reps.kimodo_motionrep import KimodoMotionRep
    from kimodo.skeleton.definitions import SMPLXSkeleton22

    skeleton = SMPLXSkeleton22()
    motion_rep = KimodoMotionRep(skeleton, fps=fps)
    return skeleton, motion_rep
