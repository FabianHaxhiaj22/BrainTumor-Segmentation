"""The static project site: sprite sheets on synthetic arrays, and checks of the committed site/."""

import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from brats_seg.overlay import regions_to_overlay, render_slice
from brats_seg.site import axial_tiles, export_case, figures, grid_columns, outlines, sprite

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


def test_site_figure_is_redrawn_dark_from_saved_scores(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    rows = []
    for i in range(12):
        row = {"case_id": f"CASE_{i}"}
        for key in ("wt", "tc", "et"):
            row[f"dice_{key}"] = f"{rng.uniform(0.3, 1.0):.3f}"
            row[f"gt_ml_{key}"] = f"{rng.uniform(0.0 if key == 'et' else 0.5, 120):.2f}"
        rows.append(row)
    csv_path = tmp_path / "per_case.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = figures(csv_path, tmp_path / "img")
    image = Image.open(out).convert("RGB")
    assert image.getpixel((2, 2)) == (0x11, 0x11, 0x14)  # the site's card background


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


REPO_URL = "https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation"
HF_URL = "https://huggingface.co/FabianAimodel/brain-tumor-segresnet"


class _Page(HTMLParser):
    """Collects what the page links to, what it loads and the alt text of its images."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.loads: list[str] = []  # scripts, stylesheets, icons and images
        self.images: list[dict] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = dict(attrs)
        if "id" in a:
            self.ids.add(a["id"])
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
        elif tag == "link" and "href" in a:
            self.loads.append(a["href"])
        elif tag in ("script", "img") and "src" in a:
            self.loads.append(a["src"])
        if tag == "img":
            self.images.append(a)


def _parse(page: str) -> _Page:
    parsed = _Page()
    parsed.feed((SITE / page).read_text(encoding="utf-8"))
    return parsed


@pytest.mark.parametrize("page", ["index.html", "viewer.html"])
def test_site_pages_load_only_local_files_that_exist(page: str) -> None:
    parsed = _parse(page)
    for url in parsed.loads:
        assert not re.match(r"^(https?:)?//", url), f"{page} loads a third-party resource: {url}"
        assert (SITE / url).is_file(), f"{page} loads a missing file: {url}"
    for url in parsed.links:
        if re.match(r"^(https?:|mailto:)", url):
            continue
        path, _, anchor = url.partition("#")
        target = SITE / (path or page)
        if target.is_dir():
            target = target / "index.html"
        assert target.is_file(), f"{page} links to a missing page: {url}"
        if anchor and target.suffix == ".html" and target.name != "viewer.html":
            assert anchor in _parse(str(target.relative_to(SITE))).ids, f"{page}: no #{anchor}"


@pytest.mark.parametrize("page", ["index.html", "viewer.html"])
def test_site_images_have_alt_text(page: str) -> None:
    for img in _parse(page).images:
        assert "alt" in img, f"{page}: <img src={img.get('src')}> has no alt attribute"


def test_site_landing_page_links_repo_model_and_model_card() -> None:
    links = _parse("index.html").links
    assert REPO_URL in links and HF_URL in links and "viewer.html" in links
    assert f"{REPO_URL}/blob/main/docs/MODEL_CARD.md" in links


def test_site_scripts_use_only_local_files() -> None:
    for js in (SITE / "assets").glob("*.js"):
        text = js.read_text(encoding="utf-8")
        assert not re.search(r"https?://", text), f"{js.name} refers to a remote URL"
        for module in re.findall(r'from "(\./[^"]+)"', text):
            assert (js.parent / module).is_file(), f"{js.name} imports a missing module {module}"
