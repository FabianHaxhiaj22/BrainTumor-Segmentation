from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from brats_seg.eda import case_stats, collect_stats, main, summarize
from brats_seg.labels import BRATS_2023, MSD_TASK01
from brats_seg.sources import brats2023_datalist, msd_datalist


def test_case_stats_msd(msd_root: Path) -> None:
    item = msd_datalist(msd_root)[0]
    row = case_stats(item, MSD_TASK01)
    label = np.asarray(nib.load(item["label"]).dataobj)
    assert row["id"] == "BRATS_001"
    assert row["shape"] == "x".join(map(str, label.shape))
    assert row["spacing"] == "1x1x1"
    assert row["orientation"] == "RAS"
    assert row["shape_match"] is True
    # 1 mm voxels: 1000 voxels = 1 mL. MSD: WT = 1+2+3, TC = 2+3, ET = 3.
    assert row["WT_ml"] == pytest.approx((label > 0).sum() / 1000)
    assert row["TC_ml"] == pytest.approx((label >= 2).sum() / 1000)
    assert row["ET_ml"] == pytest.approx((label == 3).sum() / 1000)
    assert row["FLAIR_p1"] <= row["FLAIR_p50"] <= row["FLAIR_p99"] <= row["FLAIR_max"]
    assert row["T2_p50"] > row["FLAIR_p50"]  # channel offsets of the synthetic case
    assert row["FLAIR_coverage"] == 1.0


def test_case_stats_brats_files(brats_root: Path) -> None:
    row = case_stats(brats2023_datalist(brats_root)[0], BRATS_2023)
    assert [row[f"{c}_p50"] for c in ("FLAIR", "T1", "T1c", "T2")] == [1000, 2000, 3000, 4000]


def test_summary_and_cli(msd_root: Path, tmp_path: Path) -> None:
    rows = collect_stats(msd_datalist(msd_root), MSD_TASK01, workers=1)
    text = summarize(rows)
    assert "Cases analysed: 3" in text
    assert "cases where FLAIR covers < 90% of the brain: 0" in text
    assert all(f"| {r} |" in text for r in ("WT", "TC", "ET"))

    out, figures = tmp_path / "eda", tmp_path / "figures"
    no_split = tmp_path / "none.json"
    args = ["--root", str(msd_root), "--split", str(no_split), "--out", str(out)]
    main([*args, "--figures", str(figures), "--workers", "1"])
    assert (out / "case_stats.csv").read_text().count("\n") == 4  # header + 3 cases
    for name in ("region_volumes.png", "intensity_ranges.png"):
        with Image.open(figures / name) as png:
            assert png.format == "PNG" and png.width > 500
    assert np.isfinite(rows[0]["WT_ml"])
