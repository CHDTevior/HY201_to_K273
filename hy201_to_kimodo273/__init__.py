"""HY201 to Kimodo273 conversion helpers."""

from __future__ import annotations

__all__ = [
    "DIM_HY201",
    "DIM_KIMODO273",
    "NUM_JOINTS",
    "Kimodo273MotionDataset",
    "Kimodo273TorchDataset",
    "collate_kimodo273_batch",
    "decode_hy201_rot_trans",
]

from .geometry import DIM_HY201, DIM_KIMODO273, NUM_JOINTS, decode_hy201_rot_trans


def __getattr__(name: str):
    if name in {"Kimodo273MotionDataset", "Kimodo273TorchDataset", "collate_kimodo273_batch"}:
        from .dataset import Kimodo273MotionDataset, Kimodo273TorchDataset, collate_kimodo273_batch

        return {
            "Kimodo273MotionDataset": Kimodo273MotionDataset,
            "Kimodo273TorchDataset": Kimodo273TorchDataset,
            "collate_kimodo273_batch": collate_kimodo273_batch,
        }[name]
    raise AttributeError(name)
