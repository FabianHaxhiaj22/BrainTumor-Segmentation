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

**Status:** repository setup. No model code yet; see [docs/PLAN.md](docs/PLAN.md) for milestones.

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

**Fallback for development:** the Medical Segmentation Decathlon *Task01_BrainTumour*
set (derived from BraTS 2016/2017, CC BY-SA 4.0, no registration). It uses a different
label numbering, which the preprocessing step maps to the same ET/TC/WT regions.

**No imaging data, labels or model checkpoints are stored in this repository.** Get the data
from the official source under its own terms (see [docs/PLAN.md](docs/PLAN.md#manual-steps)).
`.gitignore`, a pre-commit hook and a test all guard against committing it by accident.

## Planned pipeline

1. **Preprocessing** (MONAI transforms): load the four sequences as channels, map labels to
   ET/TC/WT, reorient to RAS, normalize intensity per channel over brain voxels, crop to the
   brain. Augment with random 3D patches, flips and intensity shifts. Split train/val/test at
   patient level with a fixed seed.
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
src/brats_seg/   package code (preprocessing, model, evaluation; added in later milestones)
tests/           pytest suite (runs without any patient data)
docs/PLAN.md     milestones and manual setup steps
data/            local datasets, git-ignored (never committed)
checkpoints/     model weights, git-ignored (never committed)
```

## Data acknowledgement

If you use BraTS data, cite the BraTS papers listed by the challenge organizers and follow
the dataset's terms of use. This repository contains no BraTS data.

## License

Code: [MIT](LICENSE). Datasets keep their own licenses and terms; the MIT license does not
apply to them.
