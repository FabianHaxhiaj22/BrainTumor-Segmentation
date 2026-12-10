"""Synthetic MRI-like cases for tests. No real patient data is used anywhere in the suite."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from brats_seg.sources import msd_datalist
from brats_seg.split import make_split, save_split

SHAPE = (40, 36, 32)


def synthetic_case(seed: int = 0, shape: tuple[int, int, int] = SHAPE):
    """A 4-channel "head" (ellipsoid brain in zero background) with a nested 3-label tumor.

    Returns ``(image (*shape, 4), label (*shape), centre)``. Label values are 1 = outer shell,
    2 = middle shell, 3 = inner ball, i.e. nested from outside in like edema -> core -> ET.
    """
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"))
    centre = np.array(shape) / 2
    radii = np.array(shape) * 0.4
    brain = (((grid - centre[:, None, None, None]) / radii[:, None, None, None]) ** 2).sum(0) <= 1

    image = np.zeros((*shape, 4), dtype=np.float32)
    for c in range(4):
        image[..., c] = brain * rng.normal(100 + 50 * c, 10 + 5 * c, size=shape)
        image[..., c][brain] = np.clip(image[..., c][brain], 1, None)  # keep the brain non-zero

    tumor_centre = centre + np.array([4, -3, 2])
    dist = np.sqrt(((grid - tumor_centre[:, None, None, None]) ** 2).sum(0))
    label = np.zeros(shape, dtype=np.uint8)
    label[dist <= 7] = 1
    label[dist <= 5] = 2
    label[dist <= 2.5] = 3
    label[~brain] = 0
    return image, label, tumor_centre


def _save(array: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, affine=np.eye(4)), path)
    return str(path)


@pytest.fixture
def msd_root(tmp_path: Path) -> Path:
    """Three synthetic cases in the MSD Task01 layout (one 4D NIfTI per case + dataset.json)."""
    root = tmp_path / "Task01_BrainTumour"
    training = []
    for i in range(1, 4):
        image, label, _ = synthetic_case(seed=i)
        name = f"BRATS_{i:03d}.nii.gz"
        _save(image, root / "imagesTr" / name)
        _save(label, root / "labelsTr" / name)
        training.append({"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"})
    meta = {
        "name": "BRATS",
        "licence": "CC-BY-SA 4.0",
        "labels": {"0": "background", "1": "edema", "2": "non-enhancing tumor", "3": "enhancing"},
        "training": training,
    }
    (root / "dataset.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture
def brats_root(tmp_path: Path) -> Path:
    """Two synthetic cases (two timepoints of one patient) in the BraTS 2023+ folder layout.

    Each sequence file gets a constant offset so tests can check the channel order.
    """
    root = tmp_path / "brats"
    offsets = {"t2f": 1000.0, "t1n": 2000.0, "t1c": 3000.0, "t2w": 4000.0}
    for case_id in ("BraTS-GLI-00001-000", "BraTS-GLI-00001-001"):
        image, label, _ = synthetic_case(seed=7)
        brain = image[..., 0] > 0
        for suffix, offset in offsets.items():
            _save(
                (brain * offset).astype(np.float32), root / case_id / f"{case_id}-{suffix}.nii.gz"
            )
        _save(label, root / case_id / f"{case_id}-seg.nii.gz")
    return root


@pytest.fixture
def tiny_cfg(msd_root: Path, tmp_path: Path) -> list[str]:
    """`--set` overrides for a 2-epoch run on the synthetic MSD cases, outputs in tmp_path."""
    ids = [i["id"] for i in msd_datalist(msd_root)]
    split = tmp_path / "split.json"
    save_split(make_split(ids, val_fraction=0.34, test_fraction=0.34, seed=0), split)
    overrides = [
        f"data.root={msd_root.as_posix()}",
        f"data.split={split.as_posix()}",
        "data.patch_size=[16, 16, 16]",
        "data.num_workers=0",
        "data.val_num_workers=0",
        "model.init_filters=8",
        "train.epochs=2",
        "train.val_every=1",
        "val.sw_batch_size=1",
        f"output.checkpoint_dir={(tmp_path / 'ckpt').as_posix()}",
        f"output.log_dir={(tmp_path / 'runs').as_posix()}",
        "run_name=tiny",
    ]
    return overrides
