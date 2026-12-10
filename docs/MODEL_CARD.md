# Model card: SegResNet brain tumor segmentation baseline

> [!WARNING]
> **Not for clinical use. Not medical advice.** This model is a research and portfolio
> artifact. It is not a medical device, has not been clinically validated or approved by any
> regulator, and must not be used to diagnose, treat or make any decision about a patient.

Structure after Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019). All numbers
come from [RESULTS.md](RESULTS.md), which has the figures and the per-case analysis.

## Model details

| | |
|---|---|
| Task | 3D semantic segmentation of brain tumor sub-regions on multi-modal MRI |
| Architecture | [SegResNet](https://arxiv.org/abs/1810.11654) (MONAI 1.6), a residual 3D encoder-decoder; 16 initial filters, encoder blocks 1-2-2-4, decoder blocks 1-1-1, dropout 0.2, GroupNorm |
| Size | 4.7 M parameters; exported weights 19 MB (float32, no optimizer state) |
| Input | 4 co-registered, skull-stripped MRI sequences in the order FLAIR, T1, T1c, T2, resampled to 1 mm, cropped to the brain and z-scored per sequence over brain voxels |
| Output | 3 sigmoid channels, thresholded at 0.5: whole tumor (WT), tumor core (TC), enhancing tumor (ET). The regions are nested and predicted independently |
| Inference | sliding window, 128³ patches, overlap 0.5, Gaussian blending; no test-time augmentation, no post-processing |
| Checkpoint | `best.pt`: epoch 105 of 200, chosen by the highest mean validation Dice (0.828) |
| Version / date | baseline, trained and evaluated December 2026 |
| Code | [`configs/segresnet_baseline.yaml`](../configs/segresnet_baseline.yaml), [`src/brats_seg/`](../src/brats_seg/); MIT license |
| Weights | Hugging Face model repo [`FabianAimodel/brain-tumor-segresnet`](https://huggingface.co/FabianAimodel/brain-tumor-segresnet), **private for now**; CC BY-SA 4.0 with the data attribution (reasoning in [DEMO.md](DEMO.md#license-what-publishing-the-weights-and-an-example-case-means)). Not in the GitHub repository |

## Intended use

- **Intended:** showing an end-to-end, reproducible medical image segmentation workflow (data
  pipeline, training, honest held-out evaluation, a small demo) for learning, research and
  portfolio purposes; a baseline to compare other methods against on the same split.
- **Intended users:** ML engineers, researchers and students; reviewers of this portfolio.
- **Out of scope:** any clinical or patient-facing use, including diagnosis, treatment planning,
  radiotherapy contouring, surgical planning, follow-up of tumor volume, triage or second
  reading. Also out of scope: scans that are not skull-stripped, not co-registered, missing a
  sequence, of non-glioma pathology, pediatric scans, and post-operative scans; the model was
  not trained or tested on them.

## Training data

- **Dataset:** Medical Segmentation Decathlon [Task01_BrainTumour](http://medicaldecathlon.com/),
  484 labeled cases derived from BraTS 2016/2017: adult gliomas (high- and low-grade), multi-
  institutional, 240×240×155 voxels at 1 mm, skull-stripped and co-registered.
  License [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- **Split:** by case ID, seed 42, 70 / 15 / 15: **338 train / 73 validation / 73 test**
  ([`splits/msd_task01.json`](../splits/msd_task01.json), case IDs only). **Not
  patient-level:** MSD Task01 contains 114 patients twice under different case IDs, and 23
  test and 23 validation cases have the same patient in training. A split by patient
  ([`splits/msd_task01_patients.json`](../splits/msd_task01_patients.json)) is used from M7 on.
- **Labels:** MSD labels 1 edema, 2 non-enhancing tumor and necrosis, 3 enhancing tumor, mapped
  to WT = 1+2+3, TC = 2+3, ET = 3.
- **Known quirks:** 12 cases have no enhancing tumor (2 in validation, 1 in test); in 7 cases one
  sequence covers less than 90% of the brain; intensity scales vary 4–5× between cases. Details
  in the [data card](DATA.md).

## Training procedure

| | |
|---|---|
| Loss | soft Dice + binary cross-entropy, per channel, weights 1:1 |
| Optimizer | AdamW, learning rate 2e-4, weight decay 1e-5, cosine schedule, gradient clipping at 1.0 |
| Sampling | one random 128³ patch per case, batch size 1; random flips on all axes, intensity scale and shift |
| Schedule | 200 epochs; validation every 5 epochs on whole volumes |
| Precision | mixed (fp16 autocast with gradient scaling) |
| Hardware | one RTX 3070 (8 GB): 10.3 h, peak 3.6 GB GPU memory |
| Seed | 42 for Python, NumPy, torch and data loading; one run |

Validation Dice levelled off from about epoch 100 (mean 0.828 at epoch 105, 0.825 at epoch 200).

## Evaluation

> [!IMPORTANT]
> **Superseded (leaky split).** 23 of these 73 test cases had a duplicate of the same patient in
> training. They averaged mean Dice 0.908, the other 50 cases 0.817, so the table overstates
> performance on new patients. A model trained on the patient-level split will replace it.

**Test split, 73 cases**, used only once, after training and checkpoint selection. Metrics per
case, then mean ± standard deviation and median over cases. HD95 is the 95th-percentile
Hausdorff distance in mm.

| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |
|---|---|---|---|---|
| WT (whole tumor) | 0.905 ± 0.068 | 0.919 | 8.9 ± 12.8 | 3.5 |
| TC (tumor core) | 0.838 ± 0.139 | 0.880 | 8.3 ± 8.1 | 5.4 |
| ET (enhancing tumor) | 0.795 ± 0.224 | 0.881 | 14.2 ± 60.5 | 2.2 |

- **Empty regions** follow the BraTS convention: if both ground truth and prediction are empty,
  Dice 1 and HD95 0 mm; if only one is empty, Dice 0 and HD95 373 mm (the image diagonal). One
  test case (BRATS_176) has no ET; the model correctly predicts none.
- **Two cases dominate the ET HD95 mean:** with 0.006 mL and 0.35 mL of true ET, the model
  predicts no ET and each scores the 373 mm penalty. Without them, the ET HD95 mean is 4.0 mm.
- **Uncertainty:** with 73 cases, the standard error of the mean Dice is about 0.008 (WT), 0.016
  (TC) and 0.026 (ET).

**Performance by tumor size** (the main factor; Spearman correlation of ET Dice with ET volume
0.65):

| ET volume (ground truth) | Cases | ET Dice mean |
|---|---|---|
| < 5 mL | 18 | 0.538 |
| 5–15 mL | 15 | 0.849 |
| ≥ 15 mL | 39 | 0.887 |

Volumes are not biased overall: the median ratio of predicted to true volume is 0.97 (WT), 0.96
(TC) and 0.99 (ET). The worst cases are small tumors, which are under-segmented.

## Limitations and risks

- **Small regions are the weak spot.** ET Dice drops to 0.54 below 5 mL, and tiny enhancing
  regions can be missed entirely. Any use that depends on small lesions would be affected most.
- **Old, narrow data.** BraTS 2016/2017 scans only (via MSD). Not tested on BraTS 2023+, other
  scanners, protocols or sites, or any external data set. MSD has no site or scanner metadata,
  so performance per site is unknown.
- **No demographic analysis.** MSD ships no age, sex or other patient metadata, so the model
  cannot be checked for performance differences between patient groups.
- **Strict input assumptions.** Skull-stripped, co-registered, all four sequences, about 1 mm.
  Other inputs give unreliable output without any warning beyond the demo's basic checks.
- **Leaky split.** Trained and tested on a split by case ID that put 23 duplicated patients in
  both train and test (see Training data), so the test metrics are optimistic.
- **One split, one seed, one run.** Run-to-run variance is unknown; small differences against
  other models are within noise. Not comparable with BraTS challenge leaderboards (different
  data, hidden test sets and, since 2023, lesion-wise metrics).
- **One reference annotation per case.** Human raters disagree as well, most for TC and ET, so
  the reference itself has error.
- **Independent channels.** WT, TC and ET are thresholded separately, so the prediction can break
  the nesting ET ⊂ TC ⊂ WT in places. No post-processing enforces it.

## How to reproduce

Training, evaluation and the demo run from the commands in the [README](../README.md) and
[RESULTS.md](RESULTS.md#reproduce). To run the demo without training, download the weights
and two example cases with `python -m brats_seg.hub download` (while the model repo is
private, this needs a Hugging Face login with access to it). Retraining from scratch takes
the MSD Task01 download and about 10 h on an RTX 3070.

## Citation and acknowledgement

Trained on MSD Task01_BrainTumour (CC BY-SA 4.0). Cite: M. Antonelli et al., *Nature
Communications* 13, 4128 (2022); A. L. Simpson et al., arXiv:1902.09063 (2019); B. H. Menze et
al., *IEEE TMI* 34(10), 2015; S. Bakas et al., *Scientific Data* 4, 170117 (2017).
SegResNet: A. Myronenko, "3D MRI brain tumor segmentation using autoencoder regularization",
BrainLes 2018 (arXiv:1810.11654).
