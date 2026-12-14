# Brain Tumor Segmentation on MRI

[![CI](https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> [!WARNING]
> **Not for clinical use. Not medical advice.**
> This is a research and portfolio project. It is not a medical device, has not been
> clinically validated or approved by any regulator, and must not be used to diagnose,
> treat or make any decision about a patient. If you have a health concern, talk to a
> qualified clinician.

A 3D deep learning model that outlines brain tumors on MRI. Given four co-registered MRI
sequences (FLAIR, T1, T1c, T2), a SegResNet built with PyTorch and MONAI segments the three
nested tumor regions used in the BraTS challenge: whole tumor, tumor core and enhancing tumor.
I trained it from scratch on 338 cases of the Medical Segmentation Decathlon brain tumor set
(derived from BraTS 2016/2017) on one 8 GB consumer GPU in about 3 hours, split by patient,
and evaluated it once on 73 held-out test cases. A region-weighted SegResNet and a DynUNet
(an nnU-Net-style 3D U-Net) were trained and tested the same way for comparison. The repository
covers the whole workflow: a data pipeline with a [data card](docs/DATA.md), configurable and
resumable training, model selection on validation with a decision rule fixed in advance,
held-out evaluation with a failure analysis, a [model card](docs/MODEL_CARD.md), a Gradio demo
that runs on a CPU, tests on synthetic data only, and CI.

**Test results** (73 cases from 62 patients, none of them in training; used once, after the
model was chosen on validation):

| Region | Dice mean ± std | Dice median | HD95 median (mm) |
|---|---|---|---|
| WT, whole tumor | 0.898 ± 0.068 | 0.924 | 4.0 |
| TC, tumor core | 0.813 ± 0.156 | 0.873 | 5.9 |
| ET, enhancing tumor | 0.758 ± 0.233 | 0.843 | 2.2 |

Dice measures overlap with the expert annotation (1 = perfect); HD95 is the 95th-percentile
boundary distance. The main weakness is small enhancing regions: ET Dice is 0.63 on the 19 test
cases with less than 5 mL of enhancing tumor, and the model puts a little false ET into both
test cases that have none. The DynUNet (mean Dice 0.815) and the region-weighted loss (0.820)
did not beat the plain SegResNet (0.823). Details: **[docs/RESULTS.md](docs/RESULTS.md)**.

**External validation:** without retraining, the same model scores a mean Dice of **0.885**
[95% CI 0.875, 0.894] (WT 0.912, TC 0.893, ET 0.849) on 966 BraTS 2023 GLI cases that are not in
its training data, higher than on its own test split. See
[External validation (BraTS 2023)](#external-validation-brats-2023).

> [!NOTE]
> **Earlier numbers superseded.** MSD Task01 contains 114 patients twice under different case
> IDs. My first split was by case ID, so 23 of its 73 test cases had the same patient in
> training, and its test mean Dice (0.846: WT 0.905, TC 0.838, ET 0.795) was optimistic; the 50
> cases without a twin averaged 0.817. The split is now by patient
> ([`splits/msd_task01_patients.json`](splits/msd_task01_patients.json)) and all models were
> retrained. The first evaluation is kept, marked superseded, at the end of
> [RESULTS.md](docs/RESULTS.md#superseded-first-evaluation-on-the-leaky-split-2026-12-09).

![The Gradio demo running locally: the four MRI sequences of test case BRATS_131 are uploaded and segmented on CPU, then the slice slider, the overlay toggle, the T1c sequence and the coronal plane are shown next to the WT, TC and ET volumes in mL](docs/figures/demo.gif)

*The demo running locally on held-out test case BRATS_131 (MRI from the Medical Segmentation
Decathlon Task01 / BraTS, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), see
[Dataset](#dataset)). The wait is shortened in the GIF; the app reported 13.7 s on CPU.
How to run it: [Run the demo locally](#run-the-demo-locally).*

| Document | What it covers |
|---|---|
| [Results](docs/RESULTS.md) | Full metrics, training curves, best / median / worst cases, failure analysis, limitations |
| [Model card](docs/MODEL_CARD.md) | Model details, intended use, data, training, metrics, limitations |
| [Data card](docs/DATA.md) | Dataset source, license, labels, split, statistics and quirks |
| [Demo](docs/DEMO.md) | The Gradio app, CPU timing, input limits, license of weights and examples |
| [Project website](https://fabianhaxhiaj22.github.io/BrainTumor-Segmentation/) | Landing page and a slice viewer for four held-out test cases (static, GitHub Pages) |
| [Plan](docs/PLAN.md) | Milestones, decisions and the manual steps (data access, GPU) |

**Author:** [FabianHaxhiaj22](https://github.com/FabianHaxhiaj22) on GitHub · Questions and
feedback are welcome as GitHub issues.

## Setup and quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Pick the PyTorch build for your
machine once, at install time:

```bash
git clone https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation.git
cd BrainTumor-Segmentation

uv sync --extra cpu      # CPU only: enough for the demo and the tests
uv sync --extra cu134    # or: NVIDIA GPU (CUDA), needed for training in reasonable time
```

All other commands use `uv run --no-sync`, which runs in the environment exactly as installed.
A plain `uv run` would re-sync it and could swap the NVIDIA GPU (CUDA) build of PyTorch for the
CPU one. To check that PyTorch sees the GPU:

```bash
uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"
```

### Run the demo locally

**With the trained weights (no training, a few minutes).** The weights and two held-out example
cases are in the Hugging Face model repo
[`FabianAimodel/brain-tumor-segresnet`](https://huggingface.co/FabianAimodel/brain-tumor-segresnet)
(CC BY-SA 4.0). The repo is public, so the download needs no Hugging Face account.

```bash
uv run --no-sync python -m brats_seg.hub download          # 45 MB into outputs/hub/ (git-ignored)
uv run --no-sync python -m brats_seg.app --weights outputs/hub/model.pt --examples outputs/hub/examples
# then open http://127.0.0.1:7860 (Ctrl+C stops the app)
```

**Or train your own** (MSD Task01 download of about 7.6 GB, about 3 h on an RTX 3070 with
the 27 GB disk cache):

```bash
uv run --no-sync python -m brats_seg.download   # MSD Task01 into data/raw/ (git-ignored)
uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml
uv run --no-sync python -m brats_seg.space --checkpoint checkpoints/segresnet_baseline_v2/best.pt
uv run --no-sync python -m brats_seg.app --weights outputs/space/model/model.pt --examples outputs/space/examples
```

### Development

```bash
uv run --no-sync pre-commit install           # lint, format and data checks on every commit
uv run --no-sync ruff check .                 # lint
uv run --no-sync ruff format .                # format
uv run --no-sync python -m pytest             # tests (synthetic data only, CPU or GPU)
uv run --no-sync pre-commit run --all-files
```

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

## Data pipeline

```bash
# 1. Download MSD Task01 (~7.6 GB archive, MD5-checked) into data/raw/ (git-ignored)
uv run --no-sync python -m brats_seg.download

# 2. (Re)create the patient-level split (both files are committed). MSD repeats 114 patients
#    under two case IDs, so find them first and keep each pair in one subset.
uv run --no-sync python -m brats_seg.duplicates --out splits/msd_task01_duplicates.json
uv run --no-sync python -m brats_seg.split --source msd --seed 42 \
    --duplicates splits/msd_task01_duplicates.json --out splits/msd_task01_patients.json

# 3. Save PNG previews with the WT/TC/ET mask overlaid to outputs/previews/
uv run --no-sync python -m brats_seg.preview --n 4

# 4. Exploratory statistics: outputs/eda/ (CSV + summary) and docs/figures/
uv run --no-sync python -m brats_seg.eda
```

Dataset facts (license, label convention, split sizes, region volumes, intensity ranges and
quirks such as 12 cases without enhancing tumor) are in the **[data card](docs/DATA.md)**.

| Module | What it does |
|---|---|
| `brats_seg.sources` | Finds the cases of a source (`msd` or `brats2023`) and returns a datalist with the image channels in one canonical order (FLAIR, T1, T1c, T2). |
| `brats_seg.labels` | Label conventions per source (MSD, BraTS 2023+, BraTS 2017-21) and the mapping to binary WT/TC/ET channels. Unknown label values raise an error. |
| `brats_seg.transforms` | MONAI pipelines: load, map labels, RAS orientation, resample to 1 mm, crop to the brain, z-score each channel over brain voxels. Training adds a random 128³ patch, flips on all axes and intensity scale/shift. |
| `brats_seg.duplicates` | Finds cases that are the same patient under different IDs (image fingerprints, correlation > 0.99). |
| `brats_seg.split` | Seeded train/val/test split (70/15/15 of the cases) by patient, duplicates kept together, saved as JSON with case IDs only. |
| `brats_seg.datasets` | Builds train/val/test MONAI datasets from a source and a split file, optionally caching preprocessing on disk. |
| `brats_seg.preview` | Writes PNG previews (axial, coronal, sagittal) of preprocessed cases with the regions overlaid. |
| `brats_seg.eda` | Per-case geometry, region volumes, intensity percentiles and sequence coverage, plus the data-card figures. |
| `brats_seg.train` | SegResNet / UNet training with Dice + BCE, mixed precision and sliding-window validation. |
| `brats_seg.evaluate` | Test- or validation-split inference from a checkpoint; per-case Dice and HD95 per region, summary tables; optional post-processing and saved validation probabilities. |
| `brats_seg.postprocess` | Per-region thresholds, small-component removal and region nesting, tuned on validation only. |
| `brats_seg.external` | External test on BraTS 2023 GLI: removes the cases that overlap MSD (mapping file plus image fingerprints), converts cases to the MSD conventions, scores the frozen model and reports bootstrap intervals and size bins. |
| `brats_seg.compare` | Compares evaluated models case by case: overall table, tumor-size bins, small-ET detection, paired bootstrap differences. |
| `brats_seg.report` | Results figures: training curves, Dice vs tumor volume, prediction vs ground truth overlays. |
| `brats_seg.inference` | Weight export and single-case segmentation from four NIfTI files, with input checks. |
| `brats_seg.app` / `brats_seg.space` | The Gradio demo and the script that builds its Hugging Face Space folder. |
| `brats_seg.site` | Precomputes the project website's case viewer: runs the model on held-out test cases and writes every axial slice, prediction and reference outline as small sprite images to `site/cases/`. |
| `brats_seg.hub` | Builds, uploads (private by default) and downloads the Hugging Face model repo with the weights and example cases. |
| `brats_seg.architecture` | Draws the architecture figure from the config and the model. |

The `brats2023` source reads the BraTS 2023+ folder layout directly; it is used for the
[external test](#external-validation-brats-2023). To train on BraTS instead, write a split with
`--source brats2023` and pass `source="brats2023"` to `build_datasets`.

## Training

**Model: [SegResNet](https://arxiv.org/abs/1810.11654)** (MONAI), a 3D encoder-decoder
U-Net with residual blocks. I chose it over MONAI's plain `UNet` because:

- It was designed for this exact task. It won BraTS 2018 and uses the same 4 MRI inputs and
  3 overlapping sigmoid outputs as this project. It is also the network in MONAI's BraTS
  tutorial and one of the main networks in Auto3DSeg, so the setup is well tested.
- It uses GroupNorm, which works at batch size 1, the batch size that fits 128³ patches on
  an 8 GB card.
- It is small: 4.7 M parameters with 16 initial filters. Measured on the RTX 3070 it peaks at
  **3.6 GB** of GPU memory with mixed precision, leaving headroom next to the desktop.

`UNet` stays available as a comparison (`--set model.name=unet`).

![SegResNet as trained here: a 4-channel 128³ input, an encoder with 16, 32, 64 and 128 channels at 128³, 64³, 32³ and 16³, a decoder that upsamples and adds the encoder features of the same size, and a 1×1×1 convolution to three sigmoid outputs for WT, TC and ET](docs/figures/architecture.png)

The figure is drawn from the config and the model itself
(`uv run --no-sync python -m brats_seg.architecture`).

| Setting | Value |
|---|---|
| Input / output | 4 channels (FLAIR, T1, T1c, T2) → 3 sigmoid channels (WT, TC, ET) |
| Patches | random 128³, batch size 1, flips and intensity jitter |
| Loss | soft Dice + binary cross-entropy, per channel |
| Optimizer | AdamW, lr 2e-4, weight decay 1e-5, cosine schedule, gradient clipping at 1.0 |
| Precision | mixed (fp16 autocast + GradScaler) |
| Validation | every 5 epochs; sliding window (128³, overlap 0.5, Gaussian blending) on whole volumes; Dice per region (empty ground truth scores 1 if the prediction is also empty) |
| Reproducibility | seed 42 for Python, NumPy, torch and data loading; config saved next to the log |

All hyperparameters live in [`configs/segresnet_baseline.yaml`](configs/segresnet_baseline.yaml).
Any of them can be overridden on the command line with `--set key.sub=value`.

```bash
# Smoke test: 2 epochs on 16 train / 4 val cases (~1.5 min on an RTX 3070)
uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml     --set run_name=smoke train.epochs=2 train.val_every=1 data.max_train_cases=16 data.max_val_cases=4

# Full baseline: 200 epochs on all 338 training cases (~3 h on an RTX 3070 with the disk cache)
uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml

# Resume after an interruption
uv run --no-sync python -m brats_seg.train --config configs/segresnet_baseline.yaml --resume
```

Outputs (git-ignored): `checkpoints/<run_name>/last.pt` and `best.pt` (best mean val Dice),
plus `outputs/runs/<run_name>/log.csv` (loss, learning rate, val Dice per region, epoch time,
peak GPU memory) and `config.yaml`.

## Evaluation

`brats_seg.evaluate` loads a `best.pt` (picked on validation) and runs sliding-window
inference on the **test split, 73 cases**, then scores Dice and HD95 per region and case;
`brats_seg.compare` puts models side by side with size bins and paired bootstrap intervals.
The final model (SegResNet, epoch 190) was chosen on validation with a decision rule written
down before the test run; the test split was then evaluated once for all three models. The
results table is at the [top](#brain-tumor-segmentation-on-mri).

- Small regions are the main weakness: ET Dice averages 0.63 on the 19 test cases with less
  than 5 mL of enhancing tumor, and 0.85 when it is 15 mL or more.
- Both test cases without enhancing tumor get a little false ET (0.05 and 0.16 mL). Under the
  BraTS convention each scores ET Dice 0 and HD95 373 mm, which costs 2.7 points of mean ET Dice.
- No model difference is clear of noise: against the final SegResNet, mean Dice is −0.003
  [−0.011, +0.005] for the region-weighted loss and −0.008 [−0.020, +0.003] for DynUNet.
- MSD Task01 is older BraTS 2016/17 data, so these numbers are not comparable with BraTS
  challenge leaderboards.

Full tables, model selection, training curves, best / median / worst cases, failure analysis
and limitations: **[docs/RESULTS.md](docs/RESULTS.md)**.

```bash
uv run --no-sync python -m brats_seg.evaluate --checkpoint checkpoints/segresnet_baseline_v2/best.pt \
    --figures docs/figures/v2 --log outputs/runs/segresnet_baseline_v2/log.csv
```

## External validation (BraTS 2023)

The frozen final model was run once, with no retraining or tuning, on the BraTS 2023 adult glioma
(GLI) training data: newer, multi-site scans annotated under the BraTS 2021 protocol. MSD Task01
is built from BraTS 2016/2017, and BraTS 2023 contains those patients again, so 285 of the 1251
cases were excluded: every case that the organizers' BraTS 2023 → 2017 mapping lists in BraTS
2017. An image-fingerprint check against all 750 MSD images agrees (all 285 match at r = 1.000,
no other case above 0.469). That leaves **966 cases from 848 patients**. The conversion (channel
order, label numbers, a mirrored voxel layout) is unit-tested and was checked on a scan that is
in both datasets. Intervals are 95% bootstrap intervals over patients.

| Region | BraTS 2023 (n = 966) | MSD test (n = 73) | Difference |
|---|---|---|---|
| WT, whole tumor | 0.912 [0.904, 0.919] | 0.898 [0.879, 0.914] | +0.014 [−0.004, +0.034] |
| TC, tumor core | 0.893 [0.880, 0.906] | 0.813 [0.774, 0.848] | +0.080 [+0.041, +0.121] |
| ET, enhancing tumor | 0.849 [0.835, 0.861] | 0.758 [0.700, 0.810] | +0.091 [+0.037, +0.150] |
| **Mean Dice** | **0.885 [0.875, 0.894]** | 0.823 [0.791, 0.852] | +0.061 [+0.031, +0.096] |

- **The model generalizes, and scores higher on the newer data.** Not because of leakage (no kept
  case matches an MSD image), and not because the 2023 labels are easier: on 47 MSD test scans
  that are also in BraTS 2023, the 2023 labels give slightly *lower* Dice (−0.016). Tumors are
  larger on BraTS 2023, but it scores higher within every size bin too, so the newer cases
  themselves seem easier for it.
- **The weak spots are the same:** ET Dice is 0.646 on the 136 cases with less than 5 mL of
  enhancing tumor (0.632 on MSD test). Most of the 31 cases below a mean Dice of 0.5 are diffuse
  tumors that barely enhance. Four of the six cases without enhancing tumor get a little false ET.
- Size bins, subgroups by cohort and timepoint, the label check and the limits of this test are
  in [RESULTS.md](docs/RESULTS.md#external-validation-brats-2023); data terms and conversion in
  the [data card](docs/DATA.md#external-test-data-brats-2023-gli). The BraTS 2023 data is under
  CC BY-NC 4.0 and is not redistributed: no BraTS 2023 images appear in this repository, the demo
  or the website, only scores.

```bash
ROOT=C:/brats2023/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData   # unzipped, outside the repo
uv run --no-sync python -m brats_seg.external exclude --root $ROOT --mapping C:/brats2023/BraTS2023_2017_GLI_Mapping.xlsx
uv run --no-sync python -m brats_seg.external evaluate --root $ROOT
uv run --no-sync python -m brats_seg.external report --mapping C:/brats2023/BraTS2023_2017_GLI_Mapping.xlsx
```

## Demo

A Gradio app ([`brats_seg.app`](src/brats_seg/app.py)): upload four NIfTI sequences (FLAIR,
T1, T1c, T2) or pick one of two held-out test cases, then browse the slices with the WT / TC / ET
overlay and read the region volumes in mL. It shows the "not for clinical use" disclaimer at the
top and the data credits at the bottom. The model runs on the CPU: one case takes about 14 s on
my desktop CPU and about 22 s limited to 2 threads. Inputs are limited to BraTS-sized,
skull-stripped volumes.

**Local only for now.** The app was built for a Hugging Face Space, but hosting a Gradio Space on
Hugging Face's basic CPU hardware now needs a paid plan (PRO), so the demo is not hosted. The
Space folder and the upload steps are ready in [docs/DEMO.md](docs/DEMO.md) for when it is.
To run it yourself, see [Run the demo locally](#run-the-demo-locally).

Timing, input limits and the CC BY-SA 4.0 terms for the weights and example cases:
**[docs/DEMO.md](docs/DEMO.md)**.

### Project website

A static site in [`site/`](site/) (https://fabianhaxhiaj22.github.io/BrainTumor-Segmentation/): what the project does, the test results, the
external validation on BraTS 2023 (scores only), the story of the leaky split, and a viewer for four held-out test cases (BRATS_463 best, BRATS_131
median, BRATS_459 worst, BRATS_027 without enhancing tumor) with a slice slider, the four MRI
sequences and the prediction and reference overlays. Nothing runs in the browser except drawing
precomputed images (3.9 MB in total). The images are derived from MSD Task01 and shared under
CC BY-SA 4.0. The [Pages workflow](.github/workflows/pages.yml) publishes `site/` when it
changes on `main`. To rebuild the viewer data (needs the checkpoint and the MSD data):

```bash
uv run --no-sync python -m brats_seg.site --checkpoint checkpoints/segresnet_baseline_v2/best.pt
uv run --no-sync python -m brats_seg.site --figures-only   # only redraw the site figure from saved scores
python -m http.server 8000 --directory site   # preview on http://127.0.0.1:8000
```


## What I'd do next

- **Train on BraTS 2023+ adult glioma data** (now tested on as external data, see above) and
  report the lesion-wise metrics the challenge uses since 2023; look into the diffuse,
  barely-enhancing tumors that are its main external failure.
- **Fix the small-region weakness:** post-processing tuned on validation and an ET-weighted
  loss did not pass the decision rule; next are ET-centred patch sampling, test-time flips and
  a better rule for empty ET, which needs more empty-ET cases than validation has (for example
  cross-validated predictions on the training set).
- **Measure variance:** 5-fold cross-validation or several seeds, so differences between models
  can be told from noise; then compare against a strong reference such as nnU-Net on the same
  split.
- **Host the demo:** the weights are public on the Hugging Face Hub; the app itself still runs
  only locally. Host it on a paid Hugging Face Space or in the browser with ONNX Runtime Web.

## Tech stack

Python 3.12 · PyTorch · MONAI · nibabel · Gradio (demo) · uv · Ruff · pytest · pre-commit · GitHub Actions

## Project layout

```
src/brats_seg/      package code (data pipeline, EDA, training, evaluation, demo)
configs/            training configs (YAML)
splits/             fixed train/val/test splits and the BraTS 2023 external case list (IDs only)
tests/              pytest suite (synthetic volumes only, no patient data)
docs/PLAN.md        milestones and manual setup steps
docs/DATA.md        data card (source, license, labels, statistics)
docs/RESULTS.md     test results, figures, failure analysis and limitations
docs/MODEL_CARD.md  model card: intended use, data, training, metrics, limitations
docs/DEMO.md        demo: CPU timing, license for weights/examples, Space setup steps
docs/figures/       data-card and results figures, demo GIF (test-case slices, CC BY-SA 4.0)
site/               static project website for GitHub Pages; site/cases/ holds the precomputed
                    test-case slices (CC BY-SA 4.0)
data/               local datasets, git-ignored (never committed)
checkpoints/        model weights, git-ignored (never committed)
outputs/            previews, EDA tables, training logs and per-case metrics, git-ignored
```

## Data acknowledgement

MSD Task01_BrainTumour is used under CC BY-SA 4.0. Cite: M. Antonelli et al., "The Medical
Segmentation Decathlon", *Nature Communications* 13, 4128 (2022); A. L. Simpson et al., "A large
annotated medical image dataset for the development and evaluation of segmentation algorithms",
arXiv:1902.09063 (2019); and the BraTS papers it derives from: B. H. Menze et al., *IEEE TMI*
34(10), 2015; S. Bakas et al., *Scientific Data* 4, 170117 (2017).

**BraTS 2023 GLI** is used only for the external test, under the post-challenge terms on
Synapse ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use).
No BraTS 2023 images, labels or slices are redistributed here or on the website: only case IDs
([`splits/brats2023_external.json`](splits/brats2023_external.json)) and scores. Data used in
this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project
through Synapse ID: [syn51156910](https://www.synapse.org/brats2023). Cite: A. Karargyris et al.,
"Federated benchmarking of medical artificial intelligence with MedPerf", *Nature Machine
Intelligence* 5, 799–810 (2023); U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on
Brain Tumor Segmentation and Radiogenomic Classification", arXiv:2107.02314 (2021); B. H. Menze
et al., *IEEE TMI* 34(10), 1993–2024 (2015); S. Bakas et al., *Scientific Data* 4, 170117 (2017);
and the data citations S. Bakas et al., "Segmentation Labels and Radiomic Features for the
Pre-operative Scans of the TCGA-GBM collection" (doi:10.7937/K9/TCIA.2017.KLXWJJ1Q) and "… of the
TCGA-LGG collection" (doi:10.7937/K9/TCIA.2017.GJQ7R0EF), The Cancer Imaging Archive (2017).
Full list and the conversion details: [docs/DATA.md](docs/DATA.md#external-test-data-brats-2023-gli).

This repository contains no imaging data, only case IDs in `splits/`.

## License

Code: [MIT](LICENSE). Datasets keep their own licenses and terms; the MIT license does not
apply to them.
