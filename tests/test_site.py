"""The static project site: sprite sheets on synthetic arrays, and checks of the committed site/."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brats_seg.overlay import regions_to_overlay, render_slice
from brats_seg.site import axial_tiles, export_case, grid_columns, outlines, sprite

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "site"
MAX_FILE_BYTES = 1_000 * 1024  # the large-file pre-commit hook
MAX_SITE_BYTES = 30 * 1024 * 1024


def _tile(sheet: np.ndarray, index: int, cols: int, h: int, w: int) -> np.ndarray:
    r, c = divmod(index, cols)
    return sheet[r * h : (r + 1) * h, c * w : (c + 1) * w]


# --- generator ---------------------------------------------------------------------------


def test_axial_tiles_match_the_demo_orientation() -> None:
    volume = np.random.default_rng(0).integers(0, 255, size=(7, 9, 5), dtype=np.uint8)
    tiles = axial_tiles(volume)
    assert tiles.shape == (5, 9, 7)
    for k in range(5):
        expected = render_slice(volume, None, "axial", k, scale=1)[..., 0]
        np.testing.assert_array_equal(tiles[k], expected)


def test_sprite_layout_round_trip() -> None:
    tiles = np.arange(7 * 3 * 4, dtype=np.uint8).reshape(7, 3, 4)
    cols = grid_columns(7, 3, 4)
    sheet = sprite(tiles, cols)
    assert sheet.shape == (int(np.ceil(7 / cols)) * 3, cols * 4)
    for i in range(7):
        np.testing.assert_array_equal(_tile(sheet, i, cols, 3, 4), tiles[i])


def test_grid_columns_refuses_oversized_sheets() -> None:
    with pytest.raises(ValueError, match="do not fit"):
        grid_columns(10_000, 200, 200)


def test_outlines_keep_only_region_borders() -> None:
    classes = np.zeros((2, 9, 9), dtype=np.uint8)
    classes[0, 2:7, 2:7] = 1  # a 5x5 square in slice 0
    classes[0, 4, 4] = 3  # a single ET voxel inside it
    edge = outlines(classes)
    assert edge[0, 2, 2:7].tolist() == [1] * 5  # top border
    assert edge[0, 3, 3] == 0  # interior
    assert edge[0, 4, 4] == 3  # a one-voxel region is all border
    assert not edge[1].any()  # nothing leaks into the empty slice


def test_export_case_writes_aligned_sheets(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    shape = (12, 14, 10)
    image = rng.normal(size=(4, *shape)).astype(np.float32)
    gt = np.zeros((3, *shape), dtype=bool)
    gt[0, 3:9, 4:10, 2:8] = True
    gt[1, 4:8, 5:9, 3:7] = True
    gt[2, 5:7, 6:8, 4:6] = True
    pred = np.roll(gt, 1, axis=1)
    entry = export_case("CASE_1", image, gt, pred, tmp_path)

    assert entry["slices"] == shape[2]
    w, h, cols = entry["tile"]["width"], entry["tile"]["height"], entry["columns"]
    assert (w, h) == (shape[0], shape[1])
    for name in ("FLAIR", "T1", "T1c", "T2", "pred", "gt"):
        assert (tmp_path / entry["files"][name]).is_file()

    png = Image.open(tmp_path / entry["files"]["pred"])
    assert png.mode == "P" and png.info.get("transparency") == 0
    sheet = np.asarray(png)
    expected = axial_tiles(regions_to_overlay(pred))
    for k in range(entry["slices"]):
        np.testing.assert_array_equal(_tile(sheet, k, cols, h, w), expected[k])
    assert 0 <= entry["start"] < entry["slices"]


# --- committed site ----------------------------------------------------------------------


def test_site_cases_are_held_out_test_cases() -> None:
    meta = json.loads((SITE / "cases" / "cases.json").read_text(encoding="utf-8"))
    split = json.loads((REPO / meta["model"]["split"]).read_text(encoding="utf-8"))
    ids = [c["id"] for c in meta["cases"]]
    assert 3 <= len(ids) <= 4
    assert set(ids) <= set(split["test"])
    for entry in meta["cases"]:
        for path in entry["files"].values():
            assert (SITE / "cases" / path).is_file(), path


def test_site_size_limits() -> None:
    files = [f for f in SITE.rglob("*") if f.is_file()]
    assert all(f.stat().st_size < MAX_FILE_BYTES for f in files)
    assert sum(f.stat().st_size for f in files) < MAX_SITE_BYTES


@pytest.mark.parametrize("page", ["index.html", "viewer.html"])
def test_site_pages_carry_disclaimer_and_credit(page: str) -> None:
    html = (SITE / page).read_text(encoding="utf-8")
    assert "Not for clinical use" in html and "Not medical advice" in html
    assert "CC BY-SA 4.0" in html and "Medical Segmentation Decathlon" in html
