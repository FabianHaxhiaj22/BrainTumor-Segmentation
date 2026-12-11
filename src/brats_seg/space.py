"""Assemble a Hugging Face Space folder for the demo (local only, nothing is uploaded).

Usage::

    uv run --no-sync python -m brats_seg.space \\
        --checkpoint checkpoints/segresnet_baseline_v2/best.pt --cases BRATS_131 BRATS_459

Writes ``outputs/space/`` (git-ignored): ``app.py``, ``requirements.txt``, a ``README.md``
with the Space metadata, license and attribution, a copy of the ``brats_seg`` package, the
exported weights (``model/model.pt``) and the example cases (``examples/<id>/*.nii.gz``).
Review that folder, then upload it yourself (see docs/DEMO.md).
"""

from __future__ import annotations

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np

from brats_seg.app import EXAMPLE_FILES, TEST_DICE
from brats_seg.inference import export_weights
from brats_seg.sources import CHANNELS, get_source

PACKAGE_DIR = Path(__file__).resolve().parent
# What the Space installs besides Gradio (the Gradio SDK brings its own). Torch comes from
# the CPU wheel index: a CPU basic Space has no GPU, and the CPU wheel is much smaller.
REQUIREMENTS = ("torch", "monai", "nibabel", "numpy", "pyyaml")
DEFAULT_CASES = {
    "BRATS_131": "Test case BRATS_131 (median test Dice)",
    "BRATS_459": "Test case BRATS_459 (worst test Dice: small tumor)",
}

APP_PY = '''"""Hugging Face Space entry point. Not for clinical use."""

from brats_seg.app import main

if __name__ == "__main__":
    main()
'''

README_TEMPLATE = """---
title: Brain Tumor Segmentation (not for clinical use)
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {gradio_version}
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-sa-4.0
short_description: 3D MRI brain tumor segmentation demo. Not for clinical use.
---

# Brain tumor segmentation on multi-modal MRI

> **Not for clinical use. Not medical advice.** This is a research and portfolio demo. It is
> not a medical device, has not been clinically validated or approved, and must not be used to
> diagnose, treat or make any decision about a patient.

A 3D SegResNet (MONAI, 4.7 M parameters) segments whole tumor (WT), tumor core (TC) and
enhancing tumor (ET) from four co-registered, skull-stripped MRI sequences (FLAIR, T1, T1c,
T2). Held-out test results (73 cases, split by patient): Dice {test_dice}. Code, evaluation and
limitations: {repo_url}

## License and attribution

This Space contains material under two licenses:

| Part | License |
|---|---|
| Code (`app.py`, `brats_seg/`) | MIT, see `LICENSE-CODE` |
| Model weights (`model/model.pt`) | CC BY-SA 4.0 |
| Example cases (`examples/`) | CC BY-SA 4.0 |

**Model weights.** Trained by FabianHaxhiaj22 on the Medical Segmentation Decathlon (MSD)
Task01_BrainTumour training data, which is licensed CC BY-SA 4.0. The weights are shared under
the same license: <https://creativecommons.org/licenses/by-sa/4.0/>.

**Example cases** ({case_list}). From MSD Task01_BrainTumour
(<http://medicaldecathlon.com/>), licensed CC BY-SA 4.0
(<https://creativecommons.org/licenses/by-sa/4.0/>). Changes: each case's 4-channel NIfTI file
was split into one file per sequence (FLAIR, T1, T1c, T2); voxel values and geometry are
unchanged.

**MSD Task01 is derived from BraTS 2016/2017.** Please cite:

- M. Antonelli et al., "The Medical Segmentation Decathlon", *Nature Communications* 13,
  4128 (2022).
- A. L. Simpson et al., "A large annotated medical image dataset for the development and
  evaluation of segmentation algorithms", arXiv:1902.09063 (2019).
- B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)",
  *IEEE TMI* 34(10), 2015.
- S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert
  segmentation labels and radiomic features", *Scientific Data* 4, 170117 (2017).

No warranty: the material is provided as-is, as stated in the licenses. Neither the dataset
creators nor the BraTS organizers endorse this demo.
"""


def write_requirements(path: Path) -> Path:
    """Pin the locally tested versions; torch from the CPU wheel index."""
    lines = ["--extra-index-url https://download.pytorch.org/whl/cpu"]
    for name in REQUIREMENTS:
        lines.append(f"{name}=={version(name).split('+')[0]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def copy_package(out: Path) -> Path:
    target = out / "brats_seg"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(PACKAGE_DIR, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return target


def export_example(item: dict, out: Path, title: str) -> Path:
    """Split one MSD 4D image into ``flair/t1/t1c/t2.nii.gz`` (format change only)."""
    image = item["image"]
    folder = out / str(item["id"])
    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(image, list):  # already one file per sequence (BraTS layout)
        for c, path in zip(CHANNELS, image, strict=True):
            shutil.copyfile(path, folder / f"{EXAMPLE_FILES[c]}.nii.gz")
    else:
        img = nib.load(str(image))
        data = np.asarray(img.dataobj)
        for i, c in enumerate(CHANNELS):
            header = img.header.copy()
            header.set_data_shape(data.shape[:3])
            part = nib.Nifti1Image(data[..., i], img.affine, header)
            nib.save(part, folder / f"{EXAMPLE_FILES[c]}.nii.gz")
    info = {
        "title": title,
        "case_id": str(item["id"]),
        "source": "MSD Task01_BrainTumour (CC BY-SA 4.0), derived from BraTS 2016/2017",
        "changes": "4-channel NIfTI split into one file per sequence; values unchanged",
    }
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return folder


def prepare_space(
    checkpoint: Path,
    out: Path,
    *,
    source: str = "msd",
    data_root: Path = Path("data/raw"),
    cases: dict[str, str] | None = None,
    repo_url: str = "https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation",
    license_file: Path = PACKAGE_DIR.parents[1] / "LICENSE",
) -> Path:
    cases = DEFAULT_CASES if cases is None else cases
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    export_weights(checkpoint, out / "model" / "model.pt")

    by_id = {str(i["id"]): i for i in get_source(source).build_datalist(Path(data_root))}
    missing = sorted(set(cases) - set(by_id))
    if missing:
        raise KeyError(f"Cases not found under {data_root}: {missing}")
    examples = out / "examples"
    if examples.exists():
        shutil.rmtree(examples)
    for case_id, title in cases.items():
        export_example(by_id[case_id], examples, title)

    copy_package(out)
    (out / "app.py").write_text(APP_PY, encoding="utf-8", newline="\n")
    write_requirements(out / "requirements.txt")
    readme = README_TEMPLATE.format(
        gradio_version=version("gradio"),
        repo_url=repo_url,
        test_dice=TEST_DICE,
        case_list=", ".join(cases) or "none",
    )
    (out / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    if Path(license_file).is_file():
        shutil.copyfile(license_file, out / "LICENSE-CODE")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Hugging Face Space folder locally.")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/segresnet_baseline_v2/best.pt")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/space"))
    parser.add_argument("--source", default="msd")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--cases", nargs="*", default=list(DEFAULT_CASES))
    args = parser.parse_args(argv)
    cases = {c: DEFAULT_CASES.get(c, f"Test case {c}") for c in args.cases}
    out = prepare_space(args.checkpoint, args.out, source=args.source, data_root=args.root,
                        cases=cases)  # fmt: skip
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    size = sum((out / f).stat().st_size for f in files) / 1e6
    print(f"Wrote {out} ({len(files)} files, {size:.0f} MB). Nothing was uploaded.")


if __name__ == "__main__":
    main()
