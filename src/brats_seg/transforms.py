"""MONAI preprocessing and augmentation pipelines.

Both pipelines load the four MRI channels and the label, turn the label into binary
(WT, TC, ET) channels, reorient to RAS, resample to a common spacing, crop to the brain and
normalize each channel over brain (non-zero) voxels. Training adds a random fixed-size
patch, flips and intensity jitter.
"""

from __future__ import annotations

from collections.abc import Sequence

from monai.transforms import (
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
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
    ]


def get_train_transforms(
    convention: LabelConvention,
    patch_size: Sequence[int] = DEFAULT_PATCH_SIZE,
    spacing: Sequence[float] = DEFAULT_SPACING,
) -> Compose:
    """Preprocessing plus a random ``patch_size`` crop, flips and intensity jitter."""
    patch_size = tuple(patch_size)
    return Compose(
        [
            *_preprocess(convention, spacing),
            # A cropped brain is roughly 140 x 170 x 140 voxels, so a 128^3 patch nearly always
            # contains the tumor and plain random cropping is enough. Pad first for small brains.
            SpatialPadd(keys=KEYS, spatial_size=patch_size),
            RandSpatialCropd(keys=KEYS, roi_size=patch_size, random_size=False),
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
