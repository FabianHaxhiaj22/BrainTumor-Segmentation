"""MONAI preprocessing and augmentation pipelines.

Both pipelines load the four MRI channels and the label, turn the label into binary
(WT, TC, ET) channels, reorient to RAS, resample to a common spacing, crop to the brain and
normalize each channel over brain (non-zero) voxels. Training adds a fixed-size patch
(random, or centred on a voxel of a chosen class), flips and intensity jitter.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import (
    CastToTyped,
    Compose,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    Orientationd,
    RandCropByLabelClassesd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    Spacingd,
    SpatialPadd,
)

from brats_seg.labels import LabelConvention, LabelsToRegionsd

KEYS = ("image", "label")
DEFAULT_PATCH_SIZE: tuple[int, int, int] = (128, 128, 128)
DEFAULT_SPACING: tuple[float, float, float] = (1.0, 1.0, 1.0)
SAMPLING = ("random", "labels")
CROP_CLASSES = ("background", "WT", "TC", "ET")
CROP_LABEL = "crop_label"


class Compactd(MapTransform):
    """Copy each tensor into storage of its own size.

    ``CropForegroundd`` returns a view of the uncropped volume, and ``torch.save`` (the disk
    cache) writes a view's whole storage: about 2.7x the cropped image. Copying is cheap next
    to loading and resampling.
    """

    def __call__(self, data: Mapping[Hashable, object]) -> dict[Hashable, object]:
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = torch.as_tensor(d[key]).clone(memory_format=torch.contiguous_format)
        return d


class CropClassesd(MapTransform):
    """Add ``crop_label``: 4 channels (no tumor, WT, TC, ET) to pick patch centres from.

    The input label holds the nested WT / TC / ET channels, so the classes overlap on
    purpose: a voxel of ET is also a voxel of TC and WT. Only the patch sampler reads this key.
    """

    def __init__(self, keys: KeysCollection = "label", out_key: str = CROP_LABEL) -> None:
        super().__init__(keys)
        self.out_key = out_key

    def __call__(self, data: Mapping[Hashable, object]) -> dict[Hashable, object]:
        d = dict(data)
        for key in self.key_iterator(d):
            regions = torch.as_tensor(d[key]) > 0
            d[self.out_key] = torch.cat([~regions[:1], regions]).to(torch.uint8)
        return d


def _preprocess(convention: LabelConvention, spacing: Sequence[float]) -> list:
    return [
        LoadImaged(keys=KEYS, image_only=True),
        EnsureChannelFirstd(keys=KEYS),
        # Map labels before resampling, so nearest-neighbour keeps them binary.
        LabelsToRegionsd(keys="label", convention=convention),
        Orientationd(keys=KEYS, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
        Spacingd(keys=KEYS, pixdim=tuple(spacing), mode=("bilinear", "nearest")),
        # Foreground = voxels where any channel is > 0 (the skull-stripped brain).
        CropForegroundd(keys=KEYS, source_key="image", allow_smaller=True),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        Compactd(keys=KEYS),
    ]


def _patch_sampler(
    patch_size: tuple[int, ...], sampling: str, label_ratios: Sequence[float] | None
) -> list:
    if sampling == "random":
        # A cropped brain is roughly 140 x 170 x 140 voxels, so a 128^3 patch nearly always
        # contains the tumor and plain random cropping is enough.
        return [RandSpatialCropd(keys=KEYS, roi_size=patch_size, random_size=False)]
    if sampling == "labels":
        ratios = list(label_ratios or [1.0] * len(CROP_CLASSES))
        if len(ratios) != len(CROP_CLASSES) or min(ratios) < 0 or sum(ratios) <= 0:
            raise ValueError(f"label_ratios needs {len(CROP_CLASSES)} weights >= 0 for "
                             f"{CROP_CLASSES}, got {ratios}")  # fmt: skip
        return [
            CropClassesd(keys="label"),
            RandCropByLabelClassesd(
                keys=KEYS,
                label_key=CROP_LABEL,
                spatial_size=patch_size,
                ratios=ratios,
                num_classes=len(CROP_CLASSES),
                num_samples=1,
                allow_smaller=True,
                warn=False,
            ),
            DeleteItemsd(keys=CROP_LABEL),
        ]
    raise ValueError(f"Unknown sampling {sampling!r}; use one of {SAMPLING}")


def get_train_transforms(
    convention: LabelConvention,
    patch_size: Sequence[int] = DEFAULT_PATCH_SIZE,
    spacing: Sequence[float] = DEFAULT_SPACING,
    sampling: str = "random",
    label_ratios: Sequence[float] | None = None,
) -> Compose:
    """Preprocessing plus a ``patch_size`` crop, flips and intensity jitter.

    ``sampling="labels"`` centres each patch on a voxel of a class drawn with ``label_ratios``
    (weights for no tumor, WT, TC, ET), e.g. ``[1, 1, 1, 2]`` to see more ET.
    """
    patch_size = tuple(patch_size)
    return Compose(
        [
            *_preprocess(convention, spacing),
            # The label is binary: uint8 is exact and keeps a disk cache 4x smaller.
            CastToTyped(keys="label", dtype=np.uint8),
            # Pad first for small brains.
            SpatialPadd(keys=KEYS, spatial_size=patch_size),
            *_patch_sampler(patch_size, sampling, label_ratios),
            RandFlipd(keys=KEYS, prob=0.5, spatial_axis=0),
            RandFlipd(keys=KEYS, prob=0.5, spatial_axis=1),
            RandFlipd(keys=KEYS, prob=0.5, spatial_axis=2),
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            EnsureTyped(keys=KEYS, track_meta=False),
        ]
    )


def get_inference_transforms(spacing: Sequence[float] = DEFAULT_SPACING) -> Compose:
    """The evaluation preprocessing for an image without a label (new cases, the demo).

    ``image`` may be one 4D file or a list of 3D files in ``CHANNELS`` order.
    """
    return Compose(
        [
            LoadImaged(keys="image", image_only=True),
            EnsureChannelFirstd(keys="image"),
            Orientationd(keys="image", axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
            Spacingd(keys="image", pixdim=tuple(spacing), mode="bilinear"),
            CropForegroundd(keys="image", source_key="image", allow_smaller=True),
            NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
            EnsureTyped(keys="image"),
        ]
    )


def get_eval_transforms(
    convention: LabelConvention,
    spacing: Sequence[float] = DEFAULT_SPACING,
) -> Compose:
    """Deterministic preprocessing on the whole (cropped) volume, for validation and test."""
    return Compose([*_preprocess(convention, spacing), EnsureTyped(keys=KEYS)])
