import numpy as np
import pytest
import torch
from monai.data import MetaTensor

from brats_seg.labels import (
    BRATS_2023,
    BRATS_LEGACY,
    MSD_TASK01,
    REGIONS,
    LabelsToRegionsd,
    labels_to_regions,
)


def _row(values):
    return np.array(values, dtype=np.uint8).reshape(1, 1, -1)


@pytest.mark.parametrize(
    ("convention", "labels", "expected"),
    [
        # MSD: 1 edema, 2 non-enhancing, 3 enhancing
        (MSD_TASK01, [0, 1, 2, 3], {"WT": [0, 1, 1, 1], "TC": [0, 0, 1, 1], "ET": [0, 0, 0, 1]}),
        # BraTS 2023+: 1 NETC, 2 SNFH (edema), 3 ET
        (BRATS_2023, [0, 1, 2, 3], {"WT": [0, 1, 1, 1], "TC": [0, 1, 0, 1], "ET": [0, 0, 0, 1]}),
        # BraTS 2017-2021: 1 NCR/NET, 2 ED, 4 ET
        (BRATS_LEGACY, [0, 1, 2, 4], {"WT": [0, 1, 1, 1], "TC": [0, 1, 0, 1], "ET": [0, 0, 0, 1]}),
    ],
)
def test_region_mapping(convention, labels, expected) -> None:
    regions = labels_to_regions(_row(labels), convention)
    assert regions.shape == (3, 1, 1, 4)
    assert regions.dtype == np.float32
    for i, name in enumerate(REGIONS):
        np.testing.assert_array_equal(regions[i, 0, 0], expected[name], err_msg=name)


@pytest.mark.parametrize("convention", [MSD_TASK01, BRATS_2023, BRATS_LEGACY])
def test_regions_are_nested(convention) -> None:
    values = sorted(convention.valid_labels)
    label = np.random.default_rng(0).choice(values, size=(6, 6, 6)).astype(np.uint8)
    wt, tc, et = labels_to_regions(label, convention).astype(bool)
    assert np.all(tc <= wt), "TC must lie inside WT"
    assert np.all(et <= tc), "ET must lie inside TC"
    np.testing.assert_array_equal(wt, label > 0)


def test_channel_first_input_and_torch() -> None:
    label = torch.tensor([0, 1, 2, 3], dtype=torch.uint8).reshape(1, 1, 2, 2)
    regions = labels_to_regions(label, MSD_TASK01)
    assert isinstance(regions, torch.Tensor)
    assert regions.shape == (3, 1, 2, 2)
    assert regions.flatten().tolist() == [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1]


def test_metatensor_keeps_affine() -> None:
    affine = torch.diag(torch.tensor([2.0, 2.0, 2.0, 1.0]))
    label = MetaTensor(torch.zeros(1, 2, 2, 2), affine=affine)
    regions = labels_to_regions(label, MSD_TASK01)
    assert isinstance(regions, MetaTensor)
    torch.testing.assert_close(regions.affine.float(), affine)


def test_unknown_label_is_rejected() -> None:
    # Legacy BraTS data (ET = 4) loaded with the 2023 convention must fail loudly.
    with pytest.raises(ValueError, match="not part of"):
        labels_to_regions(_row([0, 1, 4]), BRATS_2023)
    labels_to_regions(_row([0, 1, 4]), BRATS_2023, check=False)


def test_dict_transform() -> None:
    out = LabelsToRegionsd(keys="label", convention=MSD_TASK01)({"label": _row([0, 3]), "x": 1})
    assert out["label"].shape == (3, 1, 1, 2)
    assert out["x"] == 1
