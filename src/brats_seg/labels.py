"""Map dataset-specific label values to the three standard BraTS evaluation regions.

Every source numbers its labels differently, but all of them are evaluated on the same
three nested regions:

- **WT**, whole tumor: every tumor label (core plus edema / FLAIR hyperintensity)
- **TC**, tumor core: necrotic / non-enhancing core plus enhancing tumor
- **ET**, enhancing tumor

The output always has the channel order ``REGIONS`` = (WT, TC, ET).
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform

REGIONS: tuple[str, ...] = ("WT", "TC", "ET")


@dataclass(frozen=True)
class LabelConvention:
    """Which raw label values make up each region for one data source."""

    name: str
    whole_tumor: tuple[int, ...]
    tumor_core: tuple[int, ...]
    enhancing_tumor: tuple[int, ...]

    @property
    def regions(self) -> tuple[tuple[int, ...], ...]:
        """Label values per region, in ``REGIONS`` order."""
        return (self.whole_tumor, self.tumor_core, self.enhancing_tumor)

    @property
    def valid_labels(self) -> frozenset[int]:
        """All label values this convention allows, including background (0)."""
        return frozenset({0, *self.whole_tumor, *self.tumor_core, *self.enhancing_tumor})


# MSD Task01_BrainTumour (dataset.json): 1 edema, 2 non-enhancing tumor, 3 enhancing tumour.
MSD_TASK01 = LabelConvention(
    "msd_task01", whole_tumor=(1, 2, 3), tumor_core=(2, 3), enhancing_tumor=(3,)
)

# BraTS 2023+ (GLI): 1 necrotic / non-enhancing core (NETC), 2 edema (SNFH), 3 enhancing (ET).
BRATS_2023 = LabelConvention(
    "brats_2023", whole_tumor=(1, 2, 3), tumor_core=(1, 3), enhancing_tumor=(3,)
)

# BraTS 2017-2021: 1 necrotic / non-enhancing core, 2 edema, 4 enhancing (3 is unused).
BRATS_LEGACY = LabelConvention(
    "brats_legacy", whole_tumor=(1, 2, 4), tumor_core=(1, 4), enhancing_tumor=(4,)
)

CONVENTIONS: dict[str, LabelConvention] = {
    c.name: c for c in (MSD_TASK01, BRATS_2023, BRATS_LEGACY)
}


def labels_to_regions[T: (np.ndarray, torch.Tensor)](
    label: T, convention: LabelConvention, *, check: bool = True
) -> T:
    """Turn an integer label map into a binary (WT, TC, ET) region map.

    ``label`` may have shape ``(*spatial)`` or ``(1, *spatial)``; the result has shape
    ``(3, *spatial)`` and the same array type (NumPy or torch, including MONAI MetaTensor).
    With ``check=True``, a label value the convention doesn't know raises ``ValueError``,
    which catches a mix-up of sources early.
    """
    if label.ndim >= 4 and label.shape[0] == 1:
        label = label[0]

    if isinstance(label, torch.Tensor):
        if check:
            _check_values(set(torch.unique(label).tolist()), convention)
        channels = [
            torch.isin(label, torch.tensor(values, device=label.device))
            for values in convention.regions
        ]
        return torch.stack(channels).to(torch.float32)

    label = np.asarray(label)
    if check:
        _check_values(set(np.unique(label).tolist()), convention)
    return np.stack([np.isin(label, values) for values in convention.regions]).astype(np.float32)


def _check_values(found: set[float], convention: LabelConvention) -> None:
    unknown = {v for v in found if v not in convention.valid_labels}
    if unknown:
        raise ValueError(
            f"Label values {sorted(unknown)} are not part of the {convention.name!r} convention "
            f"(allowed: {sorted(convention.valid_labels)}). Is the right data source selected?"
        )


class LabelsToRegionsd(MapTransform):
    """Dictionary transform wrapping :func:`labels_to_regions`."""

    def __init__(
        self,
        keys: KeysCollection,
        convention: LabelConvention,
        check: bool = True,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys)
        self.convention = convention
        self.check = check

    def __call__(self, data: Mapping[Hashable, object]) -> dict[Hashable, object]:
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = labels_to_regions(d[key], self.convention, check=self.check)
        return d
