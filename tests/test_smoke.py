"""Smoke tests: the core stack imports and NIfTI I/O works without any real data."""

from pathlib import Path

import nibabel as nib
import numpy as np

import brats_seg


def test_package_version() -> None:
    assert brats_seg.__version__ == "0.1.0"


def test_core_stack_imports() -> None:
    import monai
    import torch

    assert torch.__version__
    assert monai.__version__


def test_nifti_roundtrip(tmp_path: Path) -> None:
    """Write and read back a tiny synthetic volume (no patient data involved)."""
    volume = np.random.default_rng(0).random((8, 8, 8), dtype=np.float32)
    path = tmp_path / "synthetic.nii.gz"
    nib.save(nib.Nifti1Image(volume, affine=np.eye(4)), path)

    loaded = nib.load(path)
    assert loaded.shape == (8, 8, 8)
    np.testing.assert_allclose(loaded.get_fdata(dtype=np.float32), volume)
