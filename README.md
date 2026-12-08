# Brain Tumor Segmentation on MRI

[![CI](https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> [!WARNING]
> **Not for clinical use. Not medical advice.**
> This is a research and portfolio project. It is not a medical device, has not been
> clinically validated or approved by any regulator, and must not be used to diagnose,
> treat or make any decision about a patient. If you have a health concern, talk to a
> qualified clinician.

## Goal

Train and evaluate a 3D deep learning model that segments brain tumor sub-regions on
multi-modal MRI, report per-region accuracy honestly, and present the result in a small
interactive web demo.

**Status:** M1, data pipeline on the MSD Task01_BrainTumour set (download, preprocessing,
label mapping, fixed split, previews). No model yet; see [docs/PLAN.md](docs/PLAN.md) for milestones.

## Dataset

**Target: BraTS adult glioma (GLI)**, the Brain Tumor Segmentation challenge dataset
(RSNA-ASNR-MICCAI / MICCAI BraTS). It contains multi-institutional, de-identified,
skull-stripped MRI scans co-registered to a common template at 1 mm³, with expert-approved
tumor annotations.

| Input sequences (one NIfTI file each) | Annotated labels (BraTS 2023+ convention) |
|---|---|
| T1 (native), T1c (post-contrast), T2, T2-FLAIR | 1 = necrotic / non-enhancing tumor core, 2 = surrounding FLAIR hyperintensity (edema), 3 = enhancing tumor |

Evaluation uses the three standard overlapping regions:

- **ET**, enhancing tumor: label 3
- **TC**, tumor core: labels 1 + 3
- **WT**, whole tumor: labels 1 + 2 + 3

**Used for development now: Medical Segmentation Decathlon *Task01_BrainTumour*.** 484 labeled
cases derived from BraTS 2016/2017, one 4-channel NIfTI per case (FLAIR, T1, T1c, T2). MONAI
hosts a mirror, so it downloads with one command. Its labels are numbered differently
(1 edema, 2 non-enhancing tumor, 3 enhancing tumor); `brats_seg.labels` maps every source to
the same WT/TC/ET regions, so BraTS can be swapped in later without touching the rest of the
pipeline.

**MSD license: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**, as stated in
the `licence` field of the dataset's own `dataset.json` (checked after download on 2026-12-08).
This means:

- You may use, share and adapt the data, including commercially.
- **Attribution** is required: cite the Decathlon papers (Antonelli et al., *Nature
  Communications* 2022; Simpson et al., arXiv:1902.09063) and, because Task01 comes from
  BraTS, the BraTS papers (Menze et al., *IEEE TMI* 2015; Bakas et al., *Scientific Data* 2017).
- **ShareAlike:** anything that redistributes the data or adapted versions of it (for example
  preprocessed volumes, or slice images in this README or the demo) must carry the same
  license and credit.

**No imaging data, labels or model checkpoints are stored in this repository.** Get the data
from the official source under its own terms (see [docs/PLAN.md](docs/PLAN.md#manual-steps)).
`.gitignore`, a pre-commit hook and a test all guard against committing it by accident.

## Data pipeline (M1)

```bash
# 1. Download MSD Task01 (~7.6 GB archive, MD5-checked) into data/raw/ (git-ignored)
uv run --extra cu134 python -m brats_seg.download

# 2. (Re)create the fixed patient-level split (already committed: splits/msd_task01.json)
uv run --extra cu134 python -m brats_seg.split --source msd --seed 42

# 3. Save PNG previews with the WT/TC/ET mask overlaid to outputs/previews/
uv run --extra cu134 python -m brats_seg.preview --n 4
```

| Module | What it does |
|---|---|
| `brats_seg.sources` | Finds the cases of a source (`msd` or `brats2023`) and returns a datalist with the image channels in one canonical order (FLAIR, T1, T1c, T2). |
| `brats_seg.labels` | Label conventions per source (MSD, BraTS 2023+, BraTS 2017-21) and the mapping to binary WT/TC/ET channels. Unknown label values raise an error. |
| `brats_seg.transforms` | MONAI pipelines: load, map labels, RAS orientation, resample to 1 mm, crop to the brain, z-score each channel over brain voxels. Training adds a random 128³ patch, flips on all axes and intensity scale/shift. |
| `brats_seg.split` | Seeded train/val/test split (70/15/15) at patient level, saved as JSON with case IDs only. |
| `brats_seg.datasets` | Builds train/val/test MONAI datasets from a source and a split file, optionally caching preprocessing on disk. |
| `brats_seg.preview` | Writes PNG previews (axial, coronal, sagittal) of preprocessed cases with the regions overlaid. |

To switch to BraTS later, put the case folders under `data/raw/`, write a split with
`--source brats2023`, and pass `source="brats2023"` to `build_datasets`.

## Planned pipeline

1. **Preprocessing** (done in M1, see above): four channels, WT/TC/ET labels, RAS, 1 mm,
   brain crop, per-channel normalization, random 3D patches with flips and intensity shifts,
   fixed patient-level split.
2. **Model:** a 3D U-Net (MONAI) trained with Dice + cross-entropy loss, mixed precision and
   sliding-window inference, sized to fit an 8 GB GPU.
3. **Evaluation:** Dice per tumor region (ET, TC, WT), plus 95th-percentile Hausdorff
   distance, reported per case and as mean ± std on a held-out test split, with
   qualitative overlays of good and failure cases.
4. **Demo:** a Gradio app that loads a NIfTI case, runs inference and shows slice-by-slice
   overlays of the predicted regions, carrying the same disclaimer as this README.

## Tech stack

Python 3.12 · PyTorch · MONAI · nibabel · Gradio (demo) · uv · Ruff · pytest · pre-commit · GitHub Actions

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation.git
cd BrainTumor-Segmentation

# Install (pick one torch build)
uv sync --extra cu134   # NVIDIA GPU (CUDA 13.4 wheels)
uv sync --extra cpu     # CPU only

uv run pre-commit install
cp .env.example .env    # then set BRATS_DATA_DIR
```

Check that the GPU is visible:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Development

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run python -m pytest      # tests
uv run pre-commit run --all-files
```

## Project layout

```
src/brats_seg/   package code (data pipeline now; model and evaluation in later milestones)
splits/          fixed train/val/test splits (case IDs only, no images)
tests/           pytest suite (synthetic volumes only, no patient data)
docs/PLAN.md     milestones and manual setup steps
data/            local datasets, git-ignored (never committed)
checkpoints/     model weights, git-ignored (never committed)
```

## Data acknowledgement

MSD Task01_BrainTumour is used under CC BY-SA 4.0. Cite: M. Antonelli et al., "The Medical
Segmentation Decathlon", *Nature Communications* 13, 4128 (2022); A. L. Simpson et al., "A large
annotated medical image dataset for the development and evaluation of segmentation algorithms",
arXiv:1902.09063 (2019); and the BraTS papers it derives from: B. H. Menze et al., *IEEE TMI*
34(10), 2015; S. Bakas et al., *Scientific Data* 4, 170117 (2017).

If you use BraTS data, cite the BraTS papers listed by the challenge organizers and follow
the dataset's terms of use. This repository contains no imaging data, only case IDs in
`splits/`.

## License

Code: [MIT](LICENSE). Datasets keep their own licenses and terms; the MIT license does not
apply to them.
