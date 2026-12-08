import json
from pathlib import Path

import pytest

from brats_seg.sources import brats_patient_id
from brats_seg.split import SUBSETS, apply_split, load_split, make_split, save_split

IDS = [f"BRATS_{i:03d}" for i in range(1, 101)]


def test_split_is_disjoint_complete_and_sized() -> None:
    split = make_split(IDS, val_fraction=0.15, test_fraction=0.15, seed=42)
    subsets = [set(split[s]) for s in SUBSETS]
    assert sum(len(s) for s in subsets) == len(IDS)
    assert set().union(*subsets) == set(IDS)
    assert len(subsets[1]) == 15 and len(subsets[2]) == 15


def test_split_is_reproducible_and_order_independent() -> None:
    a = make_split(IDS, seed=42)
    b = make_split(list(reversed(IDS)), seed=42)
    assert a == b
    assert make_split(IDS, seed=43)["test"] != a["test"]


def test_patients_stay_together() -> None:
    ids = [f"BraTS-GLI-{p:05d}-{t:03d}" for p in range(30) for t in range(3)]
    split = make_split(ids, seed=0, patient_id=brats_patient_id)
    owner = {}
    for subset in SUBSETS:
        for case_id in split[subset]:
            patient = brats_patient_id(case_id)
            assert owner.setdefault(patient, subset) == subset, f"{patient} is in two subsets"


@pytest.mark.parametrize(("val", "test"), [(-0.1, 0.1), (0.5, 0.5), (0.2, 1.0)])
def test_bad_fractions(val, test) -> None:
    with pytest.raises(ValueError):
        make_split(IDS, val_fraction=val, test_fraction=test)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    split = make_split(IDS, seed=1)
    path = tmp_path / "splits" / "s.json"
    save_split(split, path)
    assert load_split(path) == split
    assert json.loads(path.read_text())["seed"] == 1


def test_load_rejects_incomplete_split(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"train": [], "val": []}))
    with pytest.raises(ValueError, match="test"):
        load_split(path)


def test_apply_split() -> None:
    datalist = [{"id": i, "image": f"{i}.nii.gz"} for i in IDS]
    split = make_split(IDS, seed=3)
    subsets = apply_split(datalist, split)
    assert [item["id"] for item in subsets["val"]] == split["val"]
    with pytest.raises(KeyError, match="not found"):
        apply_split(datalist[:10], split)


def test_committed_msd_split_is_valid() -> None:
    path = Path(__file__).resolve().parents[1] / "splits" / "msd_task01.json"
    split = load_split(path)
    ids = [c for s in SUBSETS for c in split[s]]
    assert len(ids) == len(set(ids)) == 484, "MSD Task01 has 484 labelled cases"
    assert split["source"] == "msd"
    # Regenerating from the same IDs and seed must give the same file.
    regenerated = make_split(ids, seed=split["seed"])
    assert all(regenerated[s] == split[s] for s in SUBSETS)
