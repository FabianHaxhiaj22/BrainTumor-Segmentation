"""Build train/val/test datasets for one source from its split file."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from monai.data import Dataset, PersistentDataset
from monai.data.utils import json_hashing

from brats_seg.sources import get_source
from brats_seg.split import apply_split, load_split
from brats_seg.transforms import (
    DEFAULT_PATCH_SIZE,
    DEFAULT_SPACING,
    get_eval_transforms,
    get_train_transforms,
)


def build_datasets(
    source: str,
    root: Path,
    split_path: Path,
    *,
    patch_size: Sequence[int] = DEFAULT_PATCH_SIZE,
    spacing: Sequence[float] = DEFAULT_SPACING,
    cache_dir: Path | None = None,
    sampling: str = "random",
    label_ratios: Sequence[float] | None = None,
) -> dict[str, Dataset]:
    """Return ``{"train", "val", "test"}`` datasets.

    With ``cache_dir``, the deterministic preprocessing is cached on disk
    (``PersistentDataset``), so only the random training transforms run each epoch. The
    cache key includes a hash of the deterministic transforms, so a changed pipeline (other
    spacing, other sampling) never reads items cached by another one.
    """
    src = get_source(source)
    subsets = apply_split(src.build_datalist(root), load_split(split_path))
    train_tf = get_train_transforms(src.convention, patch_size, spacing, sampling, label_ratios)
    eval_tf = get_eval_transforms(src.convention, spacing)

    datasets: dict[str, Dataset] = {}
    for name, items in subsets.items():
        transform = train_tf if name == "train" else eval_tf
        if cache_dir is None:
            datasets[name] = Dataset(items, transform=transform)
        else:
            datasets[name] = PersistentDataset(
                items,
                transform=transform,
                cache_dir=Path(cache_dir) / src.name,
                hash_transform=json_hashing,
            )
    return datasets
