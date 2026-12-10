# Results: SegResNet baseline on MSD Task01

Test results for the first SegResNet baseline (run `segresnet_baseline`, 2026-12-09).
**Not for clinical use. Not medical advice.**

> [!IMPORTANT]
> **Superseded: leaky split.** MSD Task01 contains 114 patients twice under different case IDs
> (same scan, rescaled intensities). My first split was by case ID, so 23 of the 73 test cases
> had the same patient in the training set (found 2026-12-11 with `brats_seg.duplicates`).
> Within this test set, those 23 cases averaged mean Dice 0.908 and the other 50 0.817, so the
> numbers below overstate performance on new patients. The fix is
> [`splits/msd_task01_patients.json`](../splits/msd_task01_patients.json), which keeps each
> duplicated pair in one subset; models are being retrained on it (M7 in [PLAN.md](PLAN.md)).
> This page is kept as a record of the first evaluation until the new test results replace it.

## Setup

| | |
|---|---|
| Data | MSD Task01_BrainTumour, split by **case ID** 338 / 73 / 73 (train / val / test), seed 42 ([`splits/msd_task01.json`](../splits/msd_task01.json)). Not patient-level: 23 test and 23 validation cases have the same patient in training |
| Model | SegResNet, 4.7 M parameters, 4 MRI channels in, 3 sigmoid outputs (WT, TC, ET) |
| Training | 200 epochs, random 128³ patches, batch size 1, Dice + BCE, AdamW with cosine schedule, mixed precision. 10.3 h on an RTX 3070, peak 3.6 GB GPU memory |
| Checkpoint | `best.pt` = epoch 105, the epoch with the highest mean **validation** Dice (0.828) |
| Test inference | whole preprocessed volume (1 mm, cropped to the brain), sliding window 128³, overlap 0.5, Gaussian blending, threshold 0.5 per channel. No test-time augmentation, no post-processing |
| Test split | 73 cases, used only for this evaluation and not for choosing the checkpoint; 23 of them duplicate a training patient |

## Test results (n = 73, superseded)

| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |
|---|---|---|---|---|
| WT (whole tumor) | 0.905 ± 0.068 | 0.919 | 8.9 ± 12.8 | 3.5 |
| TC (tumor core) | 0.838 ± 0.139 | 0.880 | 8.3 ± 8.1 | 5.4 |
| ET (enhancing tumor) | 0.795 ± 0.224 | 0.881 | 14.2 ± 60.5 | 2.2 |

Mean over the three regions: Dice 0.846. Std is the population standard deviation over cases.
With 73 cases, the standard error of the mean Dice is about 0.008 (WT), 0.016 (TC) and
0.026 (ET), so differences of a point or two between runs or models are within noise.

The ET HD95 mean is dominated by two cases (see *Failure cases*) that each score the 373 mm
penalty. Without them, the mean ET HD95 over the other 71 cases is 4.0 mm. The median is the
more representative number for HD95.

### How empty regions are scored

Every test case has WT and TC, but **one test case, BRATS_176, has no enhancing tumor**. Empty
regions follow the BraTS convention:

| Ground truth | Prediction | Dice | HD95 |
|---|---|---|---|
| empty | empty | 1 | 0 mm |
| empty | not empty | 0 | 373.13 mm |
| not empty | empty | 0 | 373.13 mm |

373.13 mm is the diagonal of a 240 × 240 × 155 mm BraTS volume, the value BraTS has used since
2021. These cases stay in every mean, std and median above. For BRATS_176 the model predicted
no ET, so it scores ET Dice 1 and HD95 0 mm. Leaving it out changes little: ET Dice over the
72 cases that have ET is 0.792 ± 0.224 (median 0.880).

Because one case is 1/73 of the mean, a single false-positive ET blob on BRATS_176 would have
lowered the mean ET Dice by 1.4 points.

## Training curves

![Training loss and validation Dice per region over 200 epochs](figures/training_curves.png)

The loss drops quickly in the first 15 epochs and then keeps falling slowly. Validation Dice
levels off from about epoch 100: the mean is 0.812 at epoch 100, 0.828 at epoch 105 (best),
0.824 at 150 and 0.825 at 200. The remaining 100 epochs at a decaying learning rate lowered the
training loss from 0.16 to 0.14 without improving validation Dice, so a shorter schedule (about
100–120 epochs) would probably give the same model in half the time. The val curves for
TC and ET move by 2–3 points between consecutive checks, so picking the best of 40
validation checks also picks some noise.

## Dice vs tumor size

![Per-case test Dice against ground-truth region volume, one panel per region](figures/test_dice_vs_volume.png)

Dice depends strongly on region size (Spearman correlation with ground-truth volume: 0.53 WT,
0.50 TC, 0.65 ET):

| ET volume (ground truth) | Cases | ET Dice mean | ET Dice median |
|---|---|---|---|
| < 5 mL | 18 | 0.538 | 0.608 |
| 5–15 mL | 15 | 0.849 | 0.894 |
| ≥ 15 mL | 39 | 0.887 | 0.908 |

TC behaves the same way: mean Dice 0.699 for the 13 cases with TC < 10 mL against 0.868 for
the rest. Overall volumes are not biased: the median ratio of predicted to true volume is
0.97 (WT), 0.96 (TC) and 0.99 (ET).

## Qualitative examples

The best, median and worst test cases by mean Dice over WT, TC and ET. Each figure shows the
axial slice with the largest whole-tumor area in ground truth or prediction. Colors: green WT
(edema), yellow TC, red ET. The last panel marks voxels where the prediction assigns a lower
region than the ground truth (cyan, "missed") or a higher one (magenta, "extra").

**Best: BRATS_164** (Dice WT 0.957, TC 0.964, ET 0.962). A large, well-enhancing tumor.
Errors are mostly a thin band along the borders.

![Best test case](figures/test_case_best.png)

**Median: BRATS_171** (Dice WT 0.931, TC 0.868, ET 0.863). The outline is right; the errors lie
along the region borders, mostly voxels predicted as ET that the ground truth calls core.

![Median test case](figures/test_case_median.png)

**Worst: BRATS_381** (Dice WT 0.547, TC 0.285, ET 0.420). A small cortical tumor (WT 27 mL,
TC 7.5 mL, ET 0.4 mL). The model finds it in the right place but segments only about half the
whole tumor (14 mL) and a sixth of the core (1.3 mL).

![Worst test case](figures/test_case_worst.png)

The slices are from MSD Task01_BrainTumour, CC BY-SA 4.0. See the
[data card](DATA.md#license-and-attribution) for the credit and citations.

## Failure cases

The six cases with the lowest mean Dice all have a small core or small enhancing region:

| Case | Mean Dice | Dice WT / TC / ET | True TC / ET (mL) | Predicted TC / ET (mL) |
|---|---|---|---|---|
| BRATS_381 | 0.417 | 0.547 / 0.285 / 0.420 | 7.5 / 0.41 | 1.3 / 0.16 |
| BRATS_042 | 0.436 | 0.892 / 0.416 / 0.000 | 12.2 / 0.35 | 3.6 / 0 |
| BRATS_130 | 0.450 | 0.909 / 0.427 / 0.015 | 5.6 / 0.13 | 7.8 / 0.003 |
| BRATS_146 | 0.537 | 0.954 / 0.657 / 0.000 | 19.1 / 0.006 | 35.8 / 0 |
| BRATS_185 | 0.588 | 0.897 / 0.684 / 0.183 | 8.7 / 0.11 | 11.2 / 0.29 |
| BRATS_218 | 0.639 | 0.835 / 0.724 / 0.359 | 105.3 / 4.1 | 63.3 / 1.6 |

- **Tiny ET is missed or scored harshly.** BRATS_146 has 6 voxels of ET (0.006 mL), BRATS_042 has
  0.35 mL. The model predicts no ET for either, so each gets Dice 0 and HD95 373 mm. These two
  cases alone raise the ET HD95 mean from 4.0 to 14.2 mm. Six labeled voxels are close to the
  size of annotation noise, so the miss on BRATS_146 says more about the metric than the model.
- **Small tumors are under-segmented.** In BRATS_381 and BRATS_042 the predicted core is a
  fraction of the true one.
- **WT boundary outliers.** Some HD95 outliers come with good Dice (BRATS_402: WT Dice 0.91,
  HD95 41 mm; BRATS_101: 0.84 and 40 mm), which points to small false-positive or missed
  islands away from the main tumor. Removing small connected components could help.
- **Partial FLAIR coverage is not a failure here.** BRATS_022 (FLAIR covers 70% of the brain)
  is the only such case in test and scores mean Dice 0.81 (WT 0.95), close to the median.

## Limitations

- **Old, small dataset.** MSD Task01 is BraTS 2016/2017 data: 484 cases from older scanners and
  protocols. Results on BraTS 2023+ GLI (about 1250 cases, newer scanners and protocols) may
  differ, and these numbers are not comparable with BraTS challenge leaderboards, which use
  other data, a hidden test set and, since 2023, lesion-wise metrics.
- **One split, one run, one seed.** There is no cross-validation and no repeat with another seed,
  so run-to-run variance is unknown. Test Dice (mean 0.846) came out about 2 points higher than
  the best validation Dice (0.828). That fits sampling noise and the test split's slightly larger
  tumors (median ET 17.8 mL vs 14.9 mL in val, see the data card). It is not evidence of a
  better-than-expected model.
- **Empty-ET behavior is barely tested.** Only 1 of 73 test cases has no ET, so the test set says
  little about false-positive ET on non-enhancing tumors.
- **No site or scanner analysis.** MSD does not ship site or scanner metadata, so the planned
  site-effect analysis is not possible on this dataset. The training data is multi-institutional,
  but performance on an unseen site or protocol is untested.
- **Baseline only.** No test-time augmentation, no ensembling, no post-processing (small-component
  removal, enforcing ET ⊂ TC ⊂ WT, per-region thresholds), no tuning of the 0.5 threshold.
- **Metrics on the preprocessed grid.** Metrics are computed on the 1 mm, brain-cropped volume. MSD
  is already 1 mm isotropic and the crop removes only background, so this matches the native
  grid, but for other data with a different native spacing it would not.
- **One annotation per case.** Each case has a single reference segmentation, and human raters
  disagree too, most for TC and ET (Menze et al., 2015), so a Dice of 1 is not a realistic target.
  MSD's label 2 merges necrosis and non-enhancing tumor.
- **Not a medical device.** The model has not been validated clinically and must not be used for
  any decision about a patient.

## Reproduce

```bash
# needs the trained checkpoint (not in git) and the MSD data in data/raw/
uv run --no-sync python -m brats_seg.evaluate --checkpoint checkpoints/segresnet_baseline/best.pt \
    --figures docs/figures
```

This writes `outputs/eval/segresnet_baseline/test/per_case.csv`, `summary.json` and
`summary.md` (git-ignored) and, with `--figures`, the figures in `docs/figures/`. `--subset val` evaluates the validation split instead; the training split is refused.
