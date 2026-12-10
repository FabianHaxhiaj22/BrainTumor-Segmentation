"""Duplicate-patient detection and the split that keeps duplicates together (synthetic data)."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from brats_seg.duplicates import find_duplicates, fingerprint, group_patient_id, load_image
from brats_seg.split import SUBSETS, load_split, make_split

ROOT = Path(__file__).resolve().parents[1]


def _brain(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.normal(100, 20, (32, 32, 24, 4)).astype(np.float32)
    img = np.clip(img, 1, None)
    img[:4] = 0  # background
    return img


def test_rescaled_copy_is_found_and_other_scans_are_not() -> None:
    a = _brain(0)
    copy = a * 3.0 + 50.0
    copy[:4] = 0
    prints = np.stack([fingerprint(a), fingerprint(copy), fingerprint(_brain(1)),
                       fingerprint(_brain(2))])  # fmt: skip
    result = find_duplicates(["A", "B", "C", "D"], prints)
    assert result["groups"] == [["A", "B"]]
    assert result["pairs"][0]["r"] > 0.999
    assert result["max_r_below_threshold"] < 0.9


def test_groups_join_transitively() -> None:
    x = np.random.default_rng(0).normal(size=(2, 500))
    prints = np.stack([x[0], x[0] + 1e-3, x[0] + 2e-3, x[1]])
    prints = (prints - prints.mean(1, keepdims=True)) / prints.std(1, keepdims=True)
    assert find_duplicates(["d", "b", "c", "a"], prints)["groups"] == [["b", "c", "d"]]


def test_load_image_stacks_channel_files(tmp_path: Path) -> None:
    paths = []
    for c in range(2):
        path = tmp_path / f"c{c}.nii.gz"
        nib.save(nib.Nifti1Image(np.full((4, 4, 3), c, np.float32), np.eye(4)), path)
        paths.append(str(path))
    assert load_image(paths).shape == (4, 4, 3, 2)
    assert load_image(paths[0]).shape == (4, 4, 3, 1)


def test_split_keeps_groups_together_and_sizes_close() -> None:
    ids = [f"BRATS_{i:03d}" for i in range(1, 201)]
    groups = [[ids[i], ids[i + 100]] for i in range(0, 60)]  # 60 duplicated pairs
    split = make_split(ids, seed=0, patient_id=group_patient_id(groups))
    where = {c: s for s in SUBSETS for c in split[s]}
    assert all(len({where[c] for c in g}) == 1 for g in groups)
    assert abs(len(split["test"]) - 30) <= 1 and abs(len(split["val"]) - 30) <= 1
    assert group_patient_id(groups)("BRATS_150") == "BRATS_050"


def test_committed_patient_split_is_valid() -> None:
    split = load_split(ROOT / "splits" / "msd_task01_patients.json")
    dups = json.loads((ROOT / "splits" / "msd_task01_duplicates.json").read_text())
    where = {c: s for s in SUBSETS for c in split[s]}
    assert len(where) == 484 and [len(split[s]) for s in SUBSETS] == [338, 73, 73]
    assert len(dups["groups"]) == 114
    assert all(len({where[c] for c in g}) == 1 for g in dups["groups"])
    regenerated = make_split(list(where), seed=split["seed"],
                             patient_id=group_patient_id(dups["groups"]))  # fmt: skip
    assert all(regenerated[s] == split[s] for s in SUBSETS)
