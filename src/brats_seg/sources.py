"""Data sources: find the cases of one dataset on disk and say how its labels are numbered.

Each source turns a root folder into a MONAI-style datalist, a list of
``{"id": str, "image": path | list[path], "label": path}`` dicts. Images always end up with
the channel order ``CHANNELS``, so models trained on one source accept the other.

- ``msd``: Medical Segmentation Decathlon Task01_BrainTumour (one 4-channel NIfTI per case).
- ``brats2023``: BraTS 2023+ GLI layout (one folder per case, one NIfTI per sequence).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from brats_seg.labels import BRATS_2023, MSD_TASK01, LabelConvention

# Canonical input channel order (the MSD order): FLAIR, T1 native, T1 post-contrast, T2.
CHANNELS: tuple[str, ...] = ("FLAIR", "T1", "T1c", "T2")

# BraTS 2023+ file suffixes, listed in CHANNELS order.
BRATS_2023_SUFFIXES: tuple[str, ...] = ("t2f", "t1n", "t1c", "t2w")

Datalist = list[dict[str, object]]


def _strip_nii(name: str) -> str:
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def msd_datalist(root: Path) -> Datalist:
    """Datalist for MSD Task01. ``root`` is the task folder or its parent."""
    root = Path(root)
    if not (root / "dataset.json").is_file() and (root / "Task01_BrainTumour").is_dir():
        root = root / "Task01_BrainTumour"
    meta = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    items = []
    for entry in meta["training"]:
        image = root / entry["image"]
        items.append(
            {"id": _strip_nii(image.name), "image": str(image), "label": str(root / entry["label"])}
        )
    return sorted(items, key=lambda item: str(item["id"]))


def brats2023_datalist(root: Path) -> Datalist:
    """Datalist for the BraTS 2023+ layout: ``root/<case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz``."""
    items = []
    for seg in sorted(Path(root).rglob("*-seg.nii*")):
        case = seg.parent
        case_id = _strip_nii(seg.name).removesuffix("-seg")
        images = []
        for suffix in BRATS_2023_SUFFIXES:
            matches = sorted(case.glob(f"{case_id}-{suffix}.nii*"))
            if not matches:
                raise FileNotFoundError(f"{case_id}: missing the {suffix} sequence in {case}")
            images.append(str(matches[0]))
        items.append({"id": case_id, "image": images, "label": str(seg)})
    return items


def brats_patient_id(case_id: str) -> str:
    """``BraTS-GLI-00012-001`` -> ``BraTS-GLI-00012`` (the trailing number is the timepoint)."""
    return case_id.rsplit("-", 1)[0]


@dataclass(frozen=True)
class Source:
    name: str
    convention: LabelConvention
    build_datalist: Callable[[Path], Datalist]
    # Maps a case ID to a patient ID, so a split never puts one patient in two subsets.
    patient_id: Callable[[str], str]


SOURCES: dict[str, Source] = {
    "msd": Source("msd", MSD_TASK01, msd_datalist, patient_id=lambda case_id: case_id),
    "brats2023": Source("brats2023", BRATS_2023, brats2023_datalist, brats_patient_id),
}


def get_source(name: str) -> Source:
    try:
        return SOURCES[name]
    except KeyError:
        raise ValueError(f"Unknown source {name!r}; choose from {sorted(SOURCES)}") from None
