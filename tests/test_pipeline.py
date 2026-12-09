"""Datalists, transforms, datasets and previews, end to end on synthetic NIfTI files."""

from pathlib import Path

import numpy as np
import pytest
import torch
from monai.transforms import NormalizeIntensityd
from PIL import Image

from brats_seg.datasets import build_datasets
from brats_seg.labels import BRATS_2023, MSD_TASK01
from brats_seg.preview import main as preview_main
from brats_seg.preview import regions_to_overlay, save_preview
from brats_seg.sources import brats2023_datalist, get_source, msd_datalist
from brats_seg.split import make_split, save_split
from brats_seg.transforms import get_eval_transforms, get_train_transforms

PATCH = (16, 16, 16)


def test_msd_datalist(msd_root: Path) -> None:
    for root in (msd_root, msd_root.parent):  # task folder or its parent
        items = msd_datalist(root)
        assert [i["id"] for i in items] == ["BRATS_001", "BRATS_002", "BRATS_003"]
        assert all(Path(i["image"]).is_file() and Path(i["label"]).is_file() for i in items)


def test_brats_datalist_channel_order(brats_root: Path) -> None:
    items = brats2023_datalist(brats_root)
    assert [i["id"] for i in items] == ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001"]
    suffixes = [Path(p).name.split("-")[-1].split(".")[0] for p in items[0]["image"]]
    assert suffixes == ["t2f", "t1n", "t1c", "t2w"]  # FLAIR, T1, T1c, T2


def test_brats_datalist_missing_sequence(brats_root: Path) -> None:
    next(brats_root.rglob("*-t1c.nii.gz")).unlink()
    with pytest.raises(FileNotFoundError, match="t1c"):
        brats2023_datalist(brats_root)


def test_unknown_source() -> None:
    with pytest.raises(ValueError, match="Unknown source"):
        get_source("nope")


def _check_sample(sample: dict, spatial: tuple[int, ...] | None = None) -> None:
    image, label = sample["image"], sample["label"]
    assert image.shape[0] == 4 and label.shape[0] == 3
    assert image.shape[1:] == label.shape[1:]
    if spatial is not None:
        assert tuple(image.shape[1:]) == spatial
    assert torch.isfinite(torch.as_tensor(image)).all()
    lab = torch.as_tensor(label)
    assert set(torch.unique(lab).tolist()) <= {0.0, 1.0}
    wt, tc, et = lab.bool()
    assert (tc <= wt).all() and (et <= tc).all()


def test_eval_transforms_msd(msd_root: Path) -> None:
    item = msd_datalist(msd_root)[0]
    sample = get_eval_transforms(MSD_TASK01)(item)
    _check_sample(sample)

    image = torch.as_tensor(sample["image"])
    # Cropped to the brain: smaller than the 40 x 36 x 32 input.
    assert all(s < full for s, full in zip(image.shape[1:], (40, 36, 32), strict=True))
    # Each channel is ~N(0, 1) over brain voxels; background stays 0.
    brain = image.abs().sum(0) > 0
    for c in range(4):
        values = image[c][brain]
        assert abs(values.mean().item()) < 1e-3
        assert abs(values.std().item() - 1) < 1e-2
    # The tumor survives preprocessing with all three labels present.
    assert all(sample["label"][i].sum() > 0 for i in range(3))


def test_train_transforms_give_fixed_patches(msd_root: Path) -> None:
    transform = get_train_transforms(MSD_TASK01, patch_size=PATCH)
    transform.set_random_state(seed=0)
    item = msd_datalist(msd_root)[0]
    samples = [transform(item) for _ in range(4)]
    for s in samples:
        _check_sample(s, PATCH)
        assert isinstance(s["image"], torch.Tensor)
    # Random crops and flips differ between draws.
    assert not all(torch.equal(samples[0]["image"], s["image"]) for s in samples[1:])


def test_train_transforms_pad_small_volumes(msd_root: Path) -> None:
    transform = get_train_transforms(MSD_TASK01, patch_size=(48, 48, 48))
    _check_sample(transform(msd_datalist(msd_root)[0]), (48, 48, 48))


def test_brats_pipeline_stacks_channels_in_order(brats_root: Path) -> None:
    item = brats2023_datalist(brats_root)[0]
    transform = get_eval_transforms(BRATS_2023)
    # Without normalization each channel would hold its constant offset; check the order
    # before the last (normalizing) transform.
    loaded = item
    for t in transform.transforms:
        if isinstance(t, NormalizeIntensityd):
            break
        loaded = t(loaded)
    image = torch.as_tensor(loaded["image"])
    brain = image[0] > 0
    assert [image[c][brain].mean().item() for c in range(4)] == [1000.0, 2000.0, 3000.0, 4000.0]
    _check_sample(transform(item))


def test_build_datasets(msd_root: Path, tmp_path: Path) -> None:
    split_path = tmp_path / "split.json"
    ids = [i["id"] for i in msd_datalist(msd_root)]
    save_split(make_split(ids, val_fraction=0.34, test_fraction=0.34, seed=0), split_path)

    for cache_dir in (None, tmp_path / "cache"):
        datasets = build_datasets(
            "msd", msd_root, split_path, patch_size=PATCH, cache_dir=cache_dir
        )
        assert {k: len(v) for k, v in datasets.items()} == {"train": 1, "val": 1, "test": 1}
        _check_sample(datasets["train"][0], PATCH)
        _check_sample(datasets["val"][0])
    assert any((tmp_path / "cache" / "msd").iterdir())


def test_regions_to_overlay() -> None:
    regions = np.zeros((3, 4, 1, 1), dtype=np.float32)
    regions[0, 1:] = 1  # WT
    regions[1, 2:] = 1  # TC
    regions[2, 3:] = 1  # ET
    assert regions_to_overlay(regions)[:, 0, 0].tolist() == [0, 1, 2, 3]


def test_save_preview(msd_root: Path, tmp_path: Path) -> None:
    sample = get_eval_transforms(MSD_TASK01)(msd_datalist(msd_root)[0])
    out = save_preview(sample["image"].numpy(), sample["label"].numpy(), tmp_path / "p.png", "c")
    with Image.open(out) as png:
        assert png.format == "PNG" and png.width > png.height > 100


def test_preview_cli(msd_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "previews"
    no_split = tmp_path / "none.json"
    preview_main(["--root", str(msd_root), "--split", str(no_split), "--n", "2", "--out", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["BRATS_001.png", "BRATS_002.png"]
