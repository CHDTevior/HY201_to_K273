"""Dataset helpers for converted Kimodo273 ``.npy`` clips."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .geometry import DIM_KIMODO273
from .geometry import K_FOOT_CONTACT_SLICE


DEFAULT_KIMODO273_ROOT = Path("/mnt/afs/mogo_base/datasets/MotionFix/kimodo273_from_hy201_smplx22")
SKIP_FILENAMES = {"Mean.npy", "Std.npy"}


@dataclass(frozen=True)
class Kimodo273Record:
    path: Path
    relative_path: str
    frames: int | None = None
    input_path: str | None = None


def _iter_npy_files(root: Path, split: str | None = None) -> Iterable[Path]:
    base = root / split if split else root
    for path in sorted(base.glob("**/*.npy")):
        if path.is_file() and path.name not in SKIP_FILENAMES:
            yield path


def read_manifest(root: Path, manifest_path: Path | None = None) -> list[Kimodo273Record]:
    root = root.expanduser().resolve()
    manifest_path = manifest_path or (root / "manifest.jsonl")
    rows: list[Kimodo273Record] = []
    with manifest_path.expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            relative_path = str(row["relative_path"])
            rows.append(
                Kimodo273Record(
                    path=root / relative_path,
                    relative_path=relative_path,
                    frames=int(row["frames"]) if "frames" in row else None,
                    input_path=str(row["input"]) if "input" in row else None,
                )
            )
    return rows


def _read_split_ids(root: Path, split: str) -> set[str] | None:
    candidates = [
        root / "split_existing" / f"{split}.txt",
        root / "splits" / f"{split}.txt",
        root / f"{split}.txt",
    ]
    for path in candidates:
        if path.is_file():
            ids = set()
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    value = line.strip()
                    if value:
                        ids.add(Path(value).stem)
            return ids
    return None


def _filter_records_by_split(root: Path, records: list[Kimodo273Record], split: str | None) -> list[Kimodo273Record]:
    if split is None:
        return records
    prefix = f"{split}/"
    prefix_records = [record for record in records if record.relative_path.startswith(prefix)]
    if prefix_records:
        return prefix_records
    split_ids = _read_split_ids(root, split)
    if split_ids is not None:
        return [record for record in records if Path(record.relative_path).stem in split_ids]
    return []


class Kimodo273MotionDataset:
    """Map-style dataset for raw or normalized Kimodo273 feature clips."""

    def __init__(
        self,
        root: str | Path = DEFAULT_KIMODO273_ROOT,
        *,
        split: str | None = None,
        manifest_path: str | Path | None = None,
        normalize: bool = False,
        normalize_contacts: bool = False,
        mean_path: str | Path | None = None,
        std_path: str | Path | None = None,
        dtype: np.dtype | str = np.float32,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.dtype = np.dtype(dtype)
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)

        manifest = Path(manifest_path).expanduser().resolve() if manifest_path else self.root / "manifest.jsonl"
        if manifest.is_file():
            records = read_manifest(self.root, manifest)
        else:
            records = [
                Kimodo273Record(path=path, relative_path=str(path.relative_to(self.root)))
                for path in _iter_npy_files(self.root, split)
            ]
        records = _filter_records_by_split(self.root, records, split)
        if not records:
            raise RuntimeError(f"No Kimodo273 .npy clips found under {self.root} for split={split!r}")
        self.records = records

        self.normalize = normalize
        self.normalize_contacts = normalize_contacts
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        if normalize:
            mean_file = Path(mean_path).expanduser() if mean_path else self.root / "stats" / "Mean.npy"
            std_file = Path(std_path).expanduser() if std_path else self.root / "stats" / "Std.npy"
            self.mean = np.load(mean_file).astype(np.float32)
            self.std = np.load(std_file).astype(np.float32)
            if self.mean.shape != (DIM_KIMODO273,) or self.std.shape != (DIM_KIMODO273,):
                raise ValueError(
                    f"Expected Mean/Std shape ({DIM_KIMODO273},), got {self.mean.shape} and {self.std.shape}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        motion = np.load(record.path).astype(self.dtype, copy=False)
        if motion.ndim != 2 or motion.shape[1] != DIM_KIMODO273:
            raise ValueError(f"{record.path} expected [T,{DIM_KIMODO273}], got {motion.shape}")
        if self.normalize:
            assert self.mean is not None and self.std is not None
            motion = ((motion - self.mean) / self.std).astype(self.dtype, copy=False)
            if not self.normalize_contacts:
                raw_motion = np.load(record.path).astype(self.dtype, copy=False)
                motion[:, K_FOOT_CONTACT_SLICE] = raw_motion[:, K_FOOT_CONTACT_SLICE]
        return {
            "motion": motion,
            "length": int(motion.shape[0]),
            "relative_path": record.relative_path,
            "path": str(record.path),
            "input_path": record.input_path,
        }


class Kimodo273TorchDataset(Kimodo273MotionDataset):
    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        import torch

        item["motion"] = torch.from_numpy(item["motion"])
        item["length"] = torch.tensor(item["length"], dtype=torch.long)
        return item


def collate_kimodo273_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    lengths = torch.as_tensor([int(item["length"]) for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    motions = torch.zeros((len(batch), max_len, DIM_KIMODO273), dtype=torch.float32)
    mask = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for row, item in enumerate(batch):
        motion = item["motion"]
        if not torch.is_tensor(motion):
            motion = torch.from_numpy(motion)
        motion = motion.to(dtype=torch.float32)
        length = int(motion.shape[0])
        motions[row, :length] = motion
        mask[row, :length] = True
    return {
        "motion": motions,
        "length": lengths,
        "mask": mask,
        "relative_path": [item["relative_path"] for item in batch],
        "path": [item["path"] for item in batch],
        "input_path": [item.get("input_path") for item in batch],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_KIMODO273_ROOT)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test", "all"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--normalize-contacts", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = None if args.split == "all" else args.split
    dataset = Kimodo273MotionDataset(
        args.root,
        split=split,
        normalize=args.normalize,
        normalize_contacts=args.normalize_contacts,
    )
    item = dataset[args.index]
    motion = item["motion"]
    summary = {
        "root": str(args.root.expanduser().resolve()),
        "split": split,
        "clips": len(dataset),
        "index": args.index,
        "relative_path": item["relative_path"],
        "shape": list(motion.shape),
        "dtype": str(motion.dtype),
        "min": float(np.min(motion)),
        "max": float(np.max(motion)),
        "mean": float(np.mean(motion)),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
