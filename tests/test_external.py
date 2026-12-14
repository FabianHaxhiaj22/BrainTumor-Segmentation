"""External validation pieces on synthetic data: label conversion, orientation, the mapping
rule, case selection, bootstrap and an end-to-end run. No real patient data."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from conftest import synthetic_case

from brats_seg.config import load_config
from brats_seg.external import (
    BRATS_2023_TO_MSD,
    _fingerprint_item,
    brats2023_to_msd_labels,
    build_exclusions,
    cluster_bootstrap,
    convert,
    evaluate_external,
    external_report,
    msd_unlabelled_images,
    nearest,
    paired_relabel,
    parse_mapping,
    plot_external,
    read_mapping,
    select_cases,
)
from brats_seg.labels import BRATS_2023, MSD_TASK01, labels_to_regions
from brats_seg.sources import BRATS_2023_SUFFIXES, brats2023_datalist, msd_datalist
from brats_seg.split import save_split
from brats_seg.train import train
from brats_seg.transforms import get_eval_transforms

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "segresnet_baseline.yaml"

# --- labels ----------------------------------------------------------------------------------


def test_label_renumbering() -> None:
    # BraTS 2023: 1 NCR, 2 edema, 3 ET  ->  MSD: 2 non-enhancing, 1 edema, 3 ET
    assert brats2023_to_msd_labels(np.array([0, 1, 2, 3])).tolist() == [0, 2, 1, 3]
    assert BRATS_2023_TO_MSD.dtype == np.uint8
    assert brats2023_to_msd_labels(np.array([0.0, 2.0])).tolist() == [0, 1]  # float files
    with pytest.raises(ValueError, match="not BraTS 2023"):
        brats2023_to_msd_labels(np.array([0, 4]))


def test_converted_labels_give_the_same_regions() -> None:
    label = np.random.default_rng(0).integers(0, 4, size=(9, 8, 7))
    direct = labels_to_regions(label, BRATS_2023)
    via_msd = labels_to_regions(brats2023_to_msd_labels(label), MSD_TASK01)
    np.testing.assert_array_equal(direct, via_msd)
    # spot check: NCR is in WT and TC, edema only in WT
    assert direct[:, label == 1].all(axis=1).tolist() == [True, True, False]
    assert direct[:, label == 2].all(axis=1).tolist() == [True, False, False]


# --- orientation and conversion ---------------------------------------------------------------

# BraTS 2023 headers: x and y run towards the patient's left and posterior (LPS).
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _brats2023_case(
    root: Path, case_id: str, seed: int, msd_label: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """One synthetic case saved like BraTS 2023 (LPS header). Returns the RAS arrays.

    With ``msd_label``, the synthetic label is read as MSD values and renumbered to BraTS 2023
    (the renumbering is its own inverse), as for a scan that is also in MSD.
    """
    image, label, _ = synthetic_case(seed=seed)
    if msd_label:
        label = BRATS_2023_TO_MSD[label]
    affine = LPS.copy()
    affine[:3, 3] = [image.shape[0] - 1, image.shape[1] - 1, 0]
    folder = root / case_id
    folder.mkdir(parents=True, exist_ok=True)
    # The stored arrays are the RAS arrays mirrored in x and y, as found on the real data.
    for c, suffix in enumerate(BRATS_2023_SUFFIXES):
        stored = np.flip(image[..., c], axis=(0, 1)).copy()
        nib.save(nib.Nifti1Image(stored, affine), folder / f"{case_id}-{suffix}.nii.gz")
    stored = np.flip(label, axis=(0, 1)).astype(np.float32).copy()
    nib.save(nib.Nifti1Image(stored, affine), folder / f"{case_id}-seg.nii.gz")
    return image, label


def test_lps_case_matches_its_msd_twin_after_preprocessing(tmp_path: Path) -> None:
    """A BraTS 2023 (LPS) case and an MSD-style copy of the same scan (identity header) give
    the model the same input; the conversion and the direct path agree too."""
    image, label, _ = synthetic_case(seed=3)
    _brats2023_case(tmp_path / "b23", "BraTS-GLI-00007-000", seed=3)
    item = brats2023_datalist(tmp_path / "b23")[0]

    # MSD twin: same RAS array, identity affine, MSD label numbering.
    twin_dir = tmp_path / "msd"
    twin_dir.mkdir()
    nib.save(nib.Nifti1Image(image, np.eye(4)), twin_dir / "img.nii.gz")
    nib.save(nib.Nifti1Image(brats2023_to_msd_labels(label), np.eye(4)), twin_dir / "lab.nii.gz")
    twin = {"image": str(twin_dir / "img.nii.gz"), "label": str(twin_dir / "lab.nii.gz")}

    direct = get_eval_transforms(BRATS_2023)(item)
    from_twin = get_eval_transforms(MSD_TASK01)(twin)
    converted = convert([item], tmp_path / "converted")
    via_converter = get_eval_transforms(MSD_TASK01)(msd_datalist(converted)[0])
    for other in (from_twin, via_converter):
        assert direct["image"].shape == other["image"].shape
        torch.testing.assert_close(direct["image"].as_tensor(), other["image"].as_tensor())
        torch.testing.assert_close(direct["label"].as_tensor(), other["label"].as_tensor())
    assert direct["label"][2].sum() > 0  # the tumor survived, ET included


def test_fingerprints_match_across_headers(tmp_path: Path) -> None:
    _brats2023_case(tmp_path, "BraTS-GLI-00007-000", seed=3)
    query = _fingerprint_item(brats2023_datalist(tmp_path)[0])
    refs = []
    for seed in (1, 3, 5):  # the twin is the middle one
        img, _, _ = synthetic_case(seed=seed)
        path = tmp_path / f"msd_{seed}.nii.gz"
        nib.save(nib.Nifti1Image(img, np.eye(4)), path)
        refs.append(_fingerprint_item({"image": str(path)}))
    best, r = nearest(query[None], np.stack(refs))
    assert best.tolist() == [1] and r[0] > 0.999


def test_msd_unlabelled_images_skip_resource_forks(msd_root: Path) -> None:
    (msd_root / "imagesTs").mkdir()
    for name in ("BRATS_485.nii.gz", "BRATS_486.nii.gz", "._BRATS_485.nii.gz"):
        (msd_root / "imagesTs" / name).write_bytes(b"")
    found = msd_unlabelled_images(msd_root.parent)
    assert [i["id"] for i in found] == ["BRATS_485", "BRATS_486"]


# --- the mapping rule ---------------------------------------------------------------------

HEADER = ("BraTS2023", "BraTS2021", "BraTS2020", "BraTS2019", "BraTS2018", "BraTS2017",
          "Cohort Name (if publicly available)", "Site No", "Local ID ", None)  # fmt: skip
ROWS = [
    ("BraTS-GLI-00001-000", "BraTS2021_00001", "N/A", "N/A", "N/A", "N/A", "Private", 1, "N/A"),
    ("BraTS-GLI-00002-000", "B21_2", "B20_2", "B19_2", "B18_2", "B17_2", "TCGA-GBM", 2, "x"),
    ("BraTS-GLI-00003-000", "B21_3", "B20_3", "N/A", "N/A", "N/A", "IvyGAP", 3, "N/A"),
    ("BraTS-GLI-00002-001", "B21_4", "N/A", "N/A", "N/A", "N/A", None, 2, "N/A"),
    (None, None, None, None, None, None, None, None, None),
]


def test_parse_mapping_finds_the_first_edition() -> None:
    table = parse_mapping([HEADER, *ROWS])
    assert {k: v["first_edition"] for k, v in table.items()} == {
        "BraTS-GLI-00001-000": 2021,
        "BraTS-GLI-00002-000": 2017,
        "BraTS-GLI-00003-000": 2020,
        "BraTS-GLI-00002-001": 2021,
    }
    assert table["BraTS-GLI-00003-000"]["cohort"] == "IvyGAP"
    assert table["BraTS-GLI-00002-001"]["cohort"] == "unknown"
    with pytest.raises(ValueError, match="BraTS2023"):
        parse_mapping([("ID", "BraTS2017")])


def test_read_mapping_from_xlsx(tmp_path: Path) -> None:
    import openpyxl

    workbook = openpyxl.Workbook()
    for row in [HEADER, *ROWS]:
        workbook.active.append(list(row))
    path = tmp_path / "mapping.xlsx"
    workbook.save(path)
    assert read_mapping(path) == parse_mapping([HEADER, *ROWS])


def test_select_cases_drops_mapped_matched_and_same_patient() -> None:
    first = {k: int(v["first_edition"]) for k, v in parse_mapping([HEADER, *ROWS]).items()}
    first["BraTS-GLI-00005-000"] = 2021
    groups = select_cases(first, first, image_matches=["BraTS-GLI-00005-000"])
    assert groups == {
        "kept": ["BraTS-GLI-00001-000", "BraTS-GLI-00003-000"],
        "mapping": ["BraTS-GLI-00002-000"],
        "image_match": ["BraTS-GLI-00005-000"],
        # second timepoint of the patient whose first timepoint is in BraTS 2017
        "same_patient": ["BraTS-GLI-00002-001"],
    }
    # every case lands in exactly one list
    assert sorted(c for v in groups.values() for c in v) == sorted(first)
    with pytest.raises(KeyError, match="not in the mapping"):
        select_cases(["BraTS-GLI-09999-000"], first)


def test_build_exclusions_on_synthetic_data(msd_root: Path, tmp_path: Path) -> None:
    import openpyxl

    # MSD: BRATS_001-003 labelled (fixture), BRATS_004 a second copy of BRATS_002's scan with a
    # different mask (as MSD's duplicated patients), BRATS_485 an unlabelled test image.
    image2, label2, _ = synthetic_case(seed=2)
    changed = label2.copy()
    changed[changed == 3] = 2
    meta = json.loads((msd_root / "dataset.json").read_text(encoding="utf-8"))
    for folder, array in (("imagesTr", image2), ("labelsTr", changed)):
        nib.save(nib.Nifti1Image(array, np.eye(4)), msd_root / folder / "BRATS_004.nii.gz")
    meta["training"].append(
        {"image": "./imagesTr/BRATS_004.nii.gz", "label": "./labelsTr/BRATS_004.nii.gz"}
    )
    (msd_root / "dataset.json").write_text(json.dumps(meta), encoding="utf-8")
    (msd_root / "imagesTs").mkdir()
    nib.save(
        nib.Nifti1Image(synthetic_case(seed=9)[0], np.eye(4)),
        msd_root / "imagesTs" / "BRATS_485.nii.gz",
    )

    b23 = tmp_path / "b23"
    cases = {  # case ID: (seed of the scan, first edition in the mapping)
        "BraTS-GLI-00001-000": (2, 2017),  # in MSD twice, labelled
        "BraTS-GLI-00002-000": (9, 2017),  # in MSD's unlabelled test images only
        "BraTS-GLI-00003-000": (20, 2021),  # new
        "BraTS-GLI-00004-000": (1, 2021),  # in MSD although the mapping says 2021
        "BraTS-GLI-00004-001": (21, 2021),  # new scan, but the patient's other timepoint is out
    }
    workbook = openpyxl.Workbook()
    workbook.active.append(["BraTS2023", "BraTS2021", "BraTS2017", "Cohort Name"])
    for case_id, (seed, first) in cases.items():
        _brats2023_case(b23, case_id, seed, msd_label=True)
        workbook.active.append([case_id, "x", "y" if first == 2017 else "N/A", "Private"])
    workbook.save(tmp_path / "mapping.xlsx")

    result = build_exclusions(b23, tmp_path / "mapping.xlsx", msd_root.parent, workers=1)

    assert result["test"] == ["BraTS-GLI-00003-000"] and result["n_kept"] == 1
    assert result["excluded"] == {
        "mapping": ["BraTS-GLI-00001-000", "BraTS-GLI-00002-000"],
        "image_match": ["BraTS-GLI-00004-000"],
        "same_patient": ["BraTS-GLI-00004-001"],
    }
    fp = result["fingerprint"]
    assert fp["msd_images"] == {"labelled": 4, "unlabelled_test": 1}
    assert fp["excluded_by_mapping_above_threshold"] == 2
    assert fp["excluded_by_mapping_labelled_copies"] == {"0": 1, "2": 1}
    assert fp["not_in_mapping_best_r"]["max"] > 0.99  # the case the mapping missed
    # The 2023 label equals the closest MSD copy (BRATS_002), not the changed one.
    assert result["twin_label_dice"]["n"] == 1 and result["twin_label_dice"]["identical"] == 1


# --- statistics ---------------------------------------------------------------------------


def test_cluster_bootstrap_resamples_patients() -> None:
    # Two patients with two identical cases each: a mean can only be 0, 0.5 or 1.
    boot = cluster_bootstrap([0, 0, 1, 1], ["a", "a", "b", "b"], n_boot=500)
    assert set(np.round(boot, 6)) <= {0.0, 0.5, 1.0}
    # Unequal group sizes: the mean is over cases, not over patient means.
    boot = cluster_bootstrap([1, 1, 1, 0], ["a", "a", "a", "b"], n_boot=2000)
    assert set(np.round(boot, 6)) <= {0.0, 0.75, 1.0}
    assert np.allclose(cluster_bootstrap([0.4] * 5, list("abcde"), n_boot=50), 0.4)


def _row(dice: float, wt: float, et: float) -> dict[str, float]:
    row = {"gt_ml_wt": wt, "gt_ml_tc": wt / 2, "gt_ml_et": et, "pred_ml_et": et}
    for r in ("wt", "tc", "et"):
        row[f"dice_{r}"] = dice
        row[f"hd95_{r}"] = 3.0
    row["dice_mean"] = dice
    return row


def test_external_report_tables() -> None:
    ext = {f"BraTS-GLI-{i:05d}-000": _row(0.8, 20 + 30 * i, 2.0 * i) for i in range(6)}
    ext["BraTS-GLI-00000-001"] = _row(0.6, 40, 0.0)
    msd = {f"BRATS_{i:03d}": _row(0.9, 60, 10) for i in range(4)}
    cohorts = {"Cohort": {c: "A" if c < "BraTS-GLI-00003" else "B" for c in ext}}
    text = external_report(
        ext, msd, msd_patient=lambda c: "same" if c < "BRATS_002" else c, groups=cohorts
    )
    assert "BraTS 2023: 7 cases (6 patients). MSD test: 4 cases (3 patients)" in text
    assert "| WT | 0.771 [" in text and "| 0.900 [0.900, 0.900] |" in text
    assert "| WT < 50 mL | 2 |" in text and "| WT ≥ 100 mL | 3 |" in text
    assert "BraTS 2023: 2 cases without ET in the reference" in text
    assert "| Timepoint: second (-001) | 1 | 0.600 |" in text
    assert "| Cohort: A | 4 |" in text and "| Cohort: B | 3 |" in text


def test_paired_relabel_table() -> None:
    msd = {"BRATS_001": _row(0.8, 50, 5), "BRATS_002": _row(0.6, 50, 5)}
    brats = {"BraTS-GLI-00001-000": _row(0.8, 50, 5), "BraTS-GLI-00002-000": _row(0.4, 50, 5)}
    text = paired_relabel(
        msd, brats, {"BRATS_001": "BraTS-GLI-00001-000", "BRATS_002": "BraTS-GLI-00002-000"}
    )
    assert text.startswith("2 MSD test cases are also in BraTS 2023")
    assert "| WT | 0.700 | 0.600 | -0.100 [" in text and "| 1 / 2 |" in text


# --- end to end ---------------------------------------------------------------------------


def test_evaluate_external_end_to_end(tiny_cfg, brats_root: Path, tmp_path: Path) -> None:
    cfg = load_config(CONFIG, [*tiny_cfg, "train.epochs=1"])
    train(cfg)
    ckpt = tmp_path / "ckpt" / "tiny" / "best.pt"
    ids = [str(i["id"]) for i in brats2023_datalist(brats_root)]
    split = tmp_path / "external.json"
    save_split({"train": [], "val": [], "test": ids}, split)
    out = tmp_path / "eval"

    result = evaluate_external(ckpt, brats_root, split, out_dir=out, workers=0)

    with (out / "per_case.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ids and result["n_cases"] == 2
    assert all(0 <= float(r["dice_mean"]) <= 1 for r in rows)
    assert not (out / "per_case.partial.csv").exists()
    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["split"] == split.as_posix()
    for theme in ("LIGHT", "DARK"):
        figure = plot_external(out / "per_case.csv", tmp_path / f"fig_{theme}.png", theme)
        assert figure.stat().st_size > 0
