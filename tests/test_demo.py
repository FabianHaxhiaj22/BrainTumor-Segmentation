"""Demo pieces on synthetic volumes: overlays, inference, the Gradio app and the Space folder."""

import json
from pathlib import Path

import gradio as gr
import nibabel as nib
import numpy as np
import pytest
import torch

from brats_seg import inference
from brats_seg.app import DISCLAIMER_HTML, TEST_DICE, DemoApp, build_demo, find_examples
from brats_seg.config import load_config
from brats_seg.inference import InputError, Segmenter, export_weights, validate_inputs
from brats_seg.labels import MSD_TASK01
from brats_seg.overlay import (
    OVERLAY_COLORS,
    best_slice,
    regions_to_overlay,
    render_slice,
    to_display,
)
from brats_seg.sources import msd_datalist
from brats_seg.space import export_example, prepare_space
from brats_seg.train import build_model
from brats_seg.transforms import get_eval_transforms, get_inference_transforms

# --- overlays ----------------------------------------------------------------------------


def _nested_regions(shape=(10, 12, 8)) -> np.ndarray:
    regions = np.zeros((3, *shape), dtype=bool)
    regions[0, 2:8, 2:8, 2:6] = True
    regions[1, 3:7, 3:7, 3:5] = True
    regions[2, 4:6, 4:6, 3:5] = True
    return regions


def test_regions_to_overlay_innermost_wins() -> None:
    overlay = regions_to_overlay(_nested_regions())
    assert overlay[2, 2, 2] == 1 and overlay[3, 3, 3] == 2 and overlay[4, 4, 4] == 3
    assert overlay[0, 0, 0] == 0


def test_to_display_keeps_background_black() -> None:
    image = np.zeros((2, 6, 6, 6), dtype=np.float32)
    image[:, 1:5, 1:5, 1:5] = np.random.default_rng(0).normal(size=(2, 4, 4, 4)) + 3
    display = to_display(image)
    assert display.dtype == np.uint8
    assert (display[:, 0] == 0).all()
    assert (display[:, 1:5, 1:5, 1:5] >= 1).all() and display.max() == 255


@pytest.mark.parametrize(("plane", "expected"), [("axial", (24, 20)), ("coronal", (16, 20)),
                                                 ("sagittal", (16, 24))])  # fmt: skip
def test_render_slice_shapes_and_colors(plane: str, expected) -> None:
    regions = _nested_regions()
    display = np.full(regions.shape[1:], 100, dtype=np.uint8)
    overlay = regions_to_overlay(regions)
    index = 4  # passes through ET on every plane
    rgb = render_slice(display, overlay, plane, index, alpha=1.0)
    assert rgb.shape == (*expected, 3) and rgb.dtype == np.uint8
    colors = {tuple(c) for c in rgb.reshape(-1, 3)}
    red = tuple(int(OVERLAY_COLORS[2][i : i + 2], 16) for i in (1, 3, 5))
    assert (100, 100, 100) in colors and red in colors
    plain = render_slice(display, None, plane, index)
    assert (plain[..., 0] == plain[..., 1]).all()


def test_best_slice_and_bad_plane() -> None:
    overlay = regions_to_overlay(_nested_regions())
    assert best_slice(overlay, "axial") == 2  # ties: first slice with the largest area
    peaked = np.zeros((4, 4, 6), dtype=np.uint8)
    peaked[:, :, 1] = 1
    peaked[1:3, 1:3, 4] = 3
    peaked[:, :2, 5] = 1
    assert best_slice(peaked, "axial") == 1 and best_slice(peaked, "coronal") in (0, 1)
    assert best_slice(np.zeros((4, 4, 6), dtype=np.uint8), "axial") == 3
    with pytest.raises(ValueError, match="plane"):
        best_slice(overlay, "oblique")
    with pytest.raises(ValueError, match="plane"):
        render_slice(np.zeros((4, 4, 4), np.uint8), None, "oblique", 0)


# --- fixtures: tiny checkpoint, exported weights, per-sequence files -------------------------


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    cfg = load_config(None, ["model.init_filters=8", "data.patch_size=[16, 16, 16]",
                             "val.sw_batch_size=1", "run_name=tiny"])  # fmt: skip
    torch.manual_seed(0)
    model = build_model(cfg.model)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": 3,
                "best_dice": 0.5}, path)  # fmt: skip
    return path


@pytest.fixture
def weights(checkpoint: Path, tmp_path: Path) -> Path:
    return export_weights(checkpoint, tmp_path / "model" / "model.pt")


@pytest.fixture
def examples(msd_root: Path, tmp_path: Path) -> Path:
    out = tmp_path / "examples"
    for item in msd_datalist(msd_root)[:2]:
        export_example(item, out, f"Synthetic {item['id']}")
    return out


def _files(folder: Path) -> list[Path]:
    return [folder / f"{n}.nii.gz" for n in ("flair", "t1", "t1c", "t2")]


# --- inference ---------------------------------------------------------------------------


def test_export_weights_loads_safely(weights: Path) -> None:
    state = torch.load(weights, weights_only=True)
    assert state["meta"]["epoch"] == 3 and state["meta"]["regions"] == ["WT", "TC", "ET"]
    assert "optimizer" not in state
    assert all(v.dtype != torch.float16 for v in state["model"].values())


def test_inference_preprocessing_matches_evaluation(msd_root: Path) -> None:
    item = msd_datalist(msd_root)[0]
    ours = get_inference_transforms()({"image": item["image"]})["image"]
    ref = get_eval_transforms(MSD_TASK01)(dict(item))["image"]
    assert ours.shape == ref.shape
    assert torch.allclose(ours.as_tensor(), ref.as_tensor())


def test_segmenter_on_split_sequences(weights: Path, examples: Path) -> None:
    seg = Segmenter(weights)
    result = seg(_files(examples / "BRATS_001"))
    assert result.masks.shape == (3, *result.image.shape[1:])
    assert result.masks.dtype == bool and result.image.shape[0] == 4
    assert set(result.volumes_ml()) == {"WT", "TC", "ET"}
    assert all(v >= 0 for v in result.volumes_ml().values())
    assert set(result.seconds) == {"preprocess", "model", "total"}


def _write(path: Path, array: np.ndarray, affine=None) -> Path:
    nib.save(nib.Nifti1Image(array.astype(np.float32), np.eye(4) if affine is None else affine),
             path)  # fmt: skip
    return path


def test_validate_inputs_rejects_bad_uploads(examples: Path, tmp_path: Path) -> None:
    good = _files(examples / "BRATS_001")
    assert validate_inputs(good) == []
    with pytest.raises(InputError, match="Missing"):
        validate_inputs([good[0], None, good[2], good[3]])
    txt = tmp_path / "flair.txt"
    txt.write_text("x")
    with pytest.raises(InputError, match=r"\.nii"):
        validate_inputs([txt, *good[1:]])
    small = _write(tmp_path / "small.nii.gz", np.zeros((8, 8, 8)))
    with pytest.raises(InputError, match="co-registered"):
        validate_inputs([*good[:3], small])
    shape = nib.load(good[0]).shape
    moved = np.eye(4)
    moved[0, 3] = 5.0
    shifted = _write(tmp_path / "moved.nii.gz", np.zeros(shape), moved)
    with pytest.raises(InputError, match="affines"):
        validate_inputs([*good[:3], shifted])
    multi = _write(tmp_path / "multi.nii.gz", np.zeros((*shape, 2)))
    with pytest.raises(InputError, match="one 3D volume"):
        validate_inputs([multi, *good[1:]])


def test_validate_inputs_limits_and_warnings(examples: Path, tmp_path: Path, monkeypatch) -> None:
    good = _files(examples / "BRATS_001")
    monkeypatch.setattr(inference, "MAX_INPUT_VOXELS", 100)
    with pytest.raises(InputError, match="too large"):
        validate_inputs(good)
    monkeypatch.undo()
    shape = nib.load(good[0]).shape
    head = _write(tmp_path / "head.nii.gz", np.ones(shape))  # no zero background
    assert "skull-stripped" in validate_inputs([head, *good[1:]])[0]


def test_segmenter_limits_brain_extent(weights: Path, examples: Path, monkeypatch) -> None:
    monkeypatch.setattr(inference, "MAX_BRAIN_EXTENT_MM", 10)
    with pytest.raises(InputError, match="spans"):
        Segmenter(weights)(_files(examples / "BRATS_001"))


# --- Gradio app --------------------------------------------------------------------------


def test_find_examples(examples: Path) -> None:
    (examples / "incomplete").mkdir()
    found = find_examples(examples)
    assert list(found) == ["Synthetic BRATS_001", "Synthetic BRATS_002"]
    assert find_examples(None) == {} and find_examples(examples / "nope") == {}


def test_app_callbacks(weights: Path, examples: Path) -> None:
    seg = Segmenter(weights)
    calls = []

    def counting(paths):
        calls.append(paths)
        return seg(paths)

    counting.meta, counting.device = seg.meta, seg.device  # type: ignore[attr-defined]
    app = DemoApp(counting, find_examples(examples))  # type: ignore[arg-type]
    title = "Synthetic BRATS_001"
    view, image, slider, volumes, status = app.segment_example(title, "axial", "FLAIR", True)
    assert image.ndim == 3 and image.shape[-1] == 3
    assert isinstance(slider, gr.Slider)
    assert "| **WT**: Whole tumor" in volumes and "| **ET**: Enhancing tumor" in volumes
    assert "on CPU" in status
    app.segment_example(title, "coronal", "T1c", False)
    assert len(calls) == 1  # second call comes from the cache

    image2, slider2 = app.change_plane(view, "sagittal", "T2", True)
    assert image2.shape[-1] == 3 and isinstance(slider2, gr.Slider)
    assert app.render(None, "axial", 0, "FLAIR", True) is None
    with pytest.raises(gr.Error):
        app.segment_example("unknown", "axial", "FLAIR", True)

    files = _files(examples / "BRATS_002")
    out = app.segment_uploads(*map(str, files), "axial", "FLAIR", True)
    assert "Your upload" in out[4]
    with pytest.raises(gr.Error, match="Missing"):
        app.segment_uploads(str(files[0]), None, None, None, "axial", "FLAIR", True)


def test_app_test_dice_matches_the_readme() -> None:
    """The Dice shown in the app and the Space card is the one reported in the README."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    table = readme[readme.index("**Test results**") :].split("\n\n")[1]
    for part in TEST_DICE.split(", "):
        region, dice = part.split()
        assert f"| {region}," in table and f"| {dice} ±" in table, part


def test_demo_builds_with_disclaimer(weights: Path, examples: Path) -> None:
    demo = build_demo(DemoApp(Segmenter(weights), find_examples(examples)))
    assert isinstance(demo, gr.Blocks)
    text = " ".join(str(getattr(b, "value", "")) for b in demo.blocks.values())
    assert "Not for clinical use" in text and "CC BY-SA 4.0" in text
    assert "Not for clinical use" in DISCLAIMER_HTML


# --- Space folder ------------------------------------------------------------------------


def test_prepare_space(checkpoint: Path, msd_root: Path, tmp_path: Path) -> None:
    out = prepare_space(checkpoint, tmp_path / "space", data_root=msd_root,
                        cases={"BRATS_001": "Example one"})  # fmt: skip
    for name in ("app.py", "requirements.txt", "README.md", "LICENSE-CODE", "model/model.pt",
                 "brats_seg/app.py", "brats_seg/inference.py"):  # fmt: skip
        assert (out / name).is_file(), name
    assert not list(out.rglob("__pycache__"))

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\n") and "license: cc-by-sa-4.0" in readme
    assert "sdk: gradio" in readme and "sdk_version: " in readme
    assert "Not for clinical use" in readme and "CC BY-SA 4.0" in readme
    reqs = (out / "requirements.txt").read_text(encoding="utf-8")
    assert "download.pytorch.org/whl/cpu" in reqs and "+" not in reqs.split("torch==")[1]

    info = json.loads((out / "examples" / "BRATS_001" / "info.json").read_text())
    assert info["title"] == "Example one" and "CC BY-SA 4.0" in info["source"]
    source = nib.load(msd_datalist(msd_root)[0]["image"]).get_fdata()
    t1c = nib.load(out / "examples" / "BRATS_001" / "t1c.nii.gz").get_fdata()
    np.testing.assert_allclose(t1c, source[..., 2])  # values unchanged, channel order kept

    with pytest.raises(KeyError, match="BRATS_999"):
        prepare_space(checkpoint, tmp_path / "s2", data_root=msd_root, cases={"BRATS_999": "x"})
