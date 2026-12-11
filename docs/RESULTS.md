# Results: brain tumor segmentation on MSD Task01

Test results on the patient-level split (2026-12-11). The final model is the SegResNet
baseline retrained on that split (run `segresnet_baseline_v2`); a region-weighted SegResNet
and a DynUNet were tested alongside it.
**Not for clinical use. Not medical advice.**

> [!NOTE]
> These numbers replace the first evaluation from 2026-12-09, which used a split by case ID
> that leaked 23 duplicated patients into the test set. That evaluation is kept at the end of
> this page, marked superseded: [first evaluation (leaky split)](#superseded-first-evaluation-on-the-leaky-split-2026-12-09).

## Setup

| | |
|---|---|
| Data | MSD Task01_BrainTumour, split **by patient** 338 / 73 / 73 cases (253 / 55 / 62 patients), seed 42 ([`splits/msd_task01_patients.json`](../splits/msd_task01_patients.json)). MSD repeats 114 patients under two case IDs; each pair is kept in one subset, so no test patient is in training. Duplicated pairs inside val or test count as two cases |
| Final model | SegResNet, 4.7 M parameters, 4 MRI channels in, 3 sigmoid outputs (WT, TC, ET) |
| Training | 200 epochs, random 128³ patches, batch size 1, Dice + BCE, AdamW with cosine schedule, mixed precision, preprocessed cases cached on disk. 3.1 h on an RTX 3070 |
| Checkpoint | `best.pt` = epoch 190, the epoch with the highest mean **validation** Dice (0.854) |
| Test inference | whole preprocessed volume (1 mm, cropped to the brain), sliding window 128³, overlap 0.5, Gaussian blending, threshold 0.5 per channel. No test-time augmentation, no post-processing |
| Model choice | made on validation and written down in [PLAN.md](PLAN.md) before the test run (see [Model selection](#model-selection-on-validation)); the test split was evaluated once, for all three models |

## Test results, final model (n = 73)

| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |
|---|---|---|---|---|
| WT (whole tumor) | 0.898 ± 0.068 | 0.924 | 8.6 ± 12.8 | 4.0 |
| TC (tumor core) | 0.813 ± 0.156 | 0.873 | 7.2 ± 6.0 | 5.9 |
| ET (enhancing tumor) | 0.758 ± 0.233 | 0.843 | 16.1 ± 60.7 | 2.2 |

Mean over the three regions: Dice 0.823. Std is the population standard deviation over cases.
With 73 cases, the standard error of the mean Dice is about 0.008 (WT), 0.018 (TC) and 0.027
(ET).

The first evaluation reported 0.846 on the leaky split. The drop to 0.823 is what the leak
analysis predicted: on that old test set, the 50 cases without a training twin averaged 0.817.

**Empty enhancing tumor.** Two test cases, BRATS_026 and BRATS_027, have no ET. The model
predicts a few small ET voxels in both (0.05 and 0.16 mL), so each scores ET Dice 0 and the
373 mm HD95 penalty (BraTS convention, see
[How empty regions are scored](#how-empty-regions-are-scored)). Together they lower mean ET
Dice by 2.7 points and raise the ET HD95 mean from 6.1 to 16.1 mm. Over the 71 cases that have
ET, ET Dice is 0.779 ± 0.199 (median 0.845).

The test set scores 3 points below validation (mean Dice 0.823 vs 0.854). Test tumors are
smaller (median ET 8.7 mL vs 13.1 mL in validation, median TC 22.8 vs 28.3 mL), it has two
empty-ET cases instead of one, and the checkpoint was picked as the best of 40 validation checks.

## Model comparison on the test set

All three models were trained on the same split with the same patches, optimizer and 200-epoch
schedule, then evaluated once on test with the same settings.

| Model | WT Dice | TC Dice | ET Dice | Mean Dice | HD95 median WT / TC / ET (mm) |
|---|---|---|---|---|---|
| **SegResNet (final)** | 0.898 ± 0.068 | 0.813 ± 0.156 | 0.758 ± 0.233 | **0.823** | 4.0 / 5.9 / 2.2 |
| SegResNet, ET weighted 2:1:1 in the loss | 0.896 ± 0.063 | 0.805 ± 0.165 | 0.759 ± 0.218 | 0.820 | 5.7 / 6.4 / 2.5 |
| DynUNet (nnU-Net-style 3D U-Net, 31.2 M) | 0.896 ± 0.065 | 0.801 ± 0.167 | 0.748 ± 0.232 | 0.815 | 4.2 / 5.8 / 2.5 |

Paired differences against the final SegResNet (same cases, mean and bootstrap 95% interval):

| Model | Mean Dice | ET Dice | ET Dice, 0 < ET < 5 mL (19 cases) |
|---|---|---|---|
| SegResNet, ET weighted | −0.003 [−0.011, +0.005] | +0.001 [−0.011, +0.015] | +0.033 [−0.004, +0.075] |
| DynUNet | −0.008 [−0.020, +0.003] | −0.010 [−0.035, +0.012] | −0.006 [−0.090, +0.066] |

No difference is clear of noise. The ET-weighted loss again leans towards better small ET on
test (+0.033), as it did on validation (+0.009), but neither interval excludes 0. DynUNet has 6.6
times the parameters and is not better. All three models find all 19 small enhancing regions
(any overlap) and all three put a little false ET into both empty-ET cases.

## Model selection on validation

The decision rule was fixed before any test run: a small-ET variant is adopted only if
validation ET Dice on 0 < ET < 5 mL rises (paired bootstrap 95% interval above 0) and the mean
Dice over all regions drops by at most 0.005. Between architectures, the higher validation mean
Dice is kept.

| Model (validation, 73 cases) | Best epoch | WT | TC | ET | Mean | ET Dice, 0 < ET < 5 mL (20 cases) |
|---|---|---|---|---|---|---|
| SegResNet | 190 | 0.905 | 0.842 | 0.813 | 0.854 | 0.667 |
| SegResNet, ET weighted | 80 | 0.896 | 0.840 | 0.798 | 0.845 | 0.676 |
| DynUNet | 180 | 0.905 | 0.829 | 0.810 | 0.848 | 0.642 |

- **ET-weighted loss: not adopted.** Small-ET Dice +0.009 [−0.014, +0.035] (interval includes
  0), mean Dice −0.009 [−0.022, +0.001] (more than 0.005 lost). On the first, leaky split the
  same change had passed (+0.050 [+0.015, +0.092]); with duplicated patients separated, the gain
  shrank to noise.
- **DynUNet: not chosen.** Mean Dice −0.006 [−0.015, +0.003] against SegResNet, small ET
  −0.026 [−0.078, +0.018].
- **Post-processing: not used.** Thresholds, small-component removal and ET relabelling were
  tuned on validation probabilities on the first split and failed the same rule
  ([PLAN.md](PLAN.md), M7 step 2).

## Training curves

![Training loss and validation Dice per region over 200 epochs](figures/v2/training_curves.png)

The loss drops quickly in the first 15 epochs and then falls slowly to 0.14. Validation mean Dice
is 0.837 at epoch 50 and 100, 0.851 at 150 and 0.854 at 190 (best), then 0.853 at 200: the last
100 epochs at a decaying learning rate added about 1.7 points, mostly in TC and ET. Consecutive
validation checks still move by up to 1.6 points for ET near the end, so the best of 40 checks also picks some noise.

## Dice vs tumor size

![Per-case test Dice against ground-truth region volume, one panel per region](figures/v2/test_dice_vs_volume.png)

Dice depends on region size (Spearman correlation with ground-truth volume: 0.52 WT, 0.43 TC,
0.54 ET):

| ET volume (ground truth) | Cases | ET Dice mean | ET Dice median |
|---|---|---|---|
| < 5 mL (not empty) | 19 | 0.632 | 0.733 |
| 5–15 mL | 29 | 0.823 | 0.855 |
| ≥ 15 mL | 23 | 0.846 | 0.866 |

TC behaves the same way: mean Dice 0.670 for the 12 cases with TC < 10 mL against 0.842 for the
rest. Volumes are not biased overall: the median ratio of predicted to true volume is 1.00 (WT),
1.02 (TC) and 1.05 (ET).

## Qualitative examples

The best, median and worst test cases by mean Dice over WT, TC and ET. Each figure shows the
axial slice with the largest whole-tumor area in ground truth or prediction. Colors: green WT
(edema), yellow TC, red ET. The last panel marks voxels where the prediction assigns a lower
region than the ground truth (cyan, "missed") or a higher one (magenta, "extra").

**Best: BRATS_463** (Dice WT 0.967, TC 0.971, ET 0.940). A large, well-enhancing tumor; the
errors are a thin band along the borders.

![Best test case](figures/v2/test_case_best.png)

**Median: BRATS_131** (Dice WT 0.940, TC 0.862, ET 0.798). The outline is right; the model
predicts more ET than the reference (22.7 vs 17.0 mL).

![Median test case](figures/v2/test_case_median.png)

**Worst: BRATS_459** (Dice WT 0.652, TC 0.381, ET 0.115). A small tumor (WT 13 mL, TC 1.2 mL,
ET 1.0 mL). The model finds it but adds a separate region of edema next to it (predicted WT
22.5 mL), and its core and ET overlap the reference poorly although the volumes are close
(TC 1.9 vs 1.2 mL, ET 0.9 vs 1.0 mL).

![Worst test case](figures/v2/test_case_worst.png)

The slices are from MSD Task01_BrainTumour, CC BY-SA 4.0. See the
[data card](DATA.md#license-and-attribution) for the credit and citations.

## Failure cases

The six cases with the lowest mean Dice:

| Case | Mean Dice | Dice WT / TC / ET | True TC / ET (mL) | Predicted TC / ET (mL) |
|---|---|---|---|---|
| BRATS_459 | 0.383 | 0.652 / 0.381 / 0.115 | 1.2 / 1.04 | 1.9 / 0.91 |
| BRATS_380 | 0.444 | 0.761 / 0.330 / 0.241 | 0.6 / 0.11 | 2.1 / 0.77 |
| BRATS_257 | 0.465 | 0.946 / 0.259 / 0.191 | 4.4 / 0.10 | 17.5 / 0.34 |
| BRATS_368 | 0.536 | 0.864 / 0.478 / 0.266 | 38.5 / 22.5 | 16.8 / 7.2 |
| BRATS_170 | 0.540 | 0.946 / 0.641 / 0.032 | 31.4 / 0.02 | 37.7 / 0.29 |
| BRATS_104 | 0.563 | 0.715 / 0.552 / 0.423 | 22.6 / 8.2 | 43.2 / 24.0 |

- **Small cores and tiny ET dominate.** Four of the six have less than 0.2 mL of true ET or
  less than 5 mL of TC. On these, a few voxels of disagreement decide the Dice.
- **Over-segmentation now outnumbers under-segmentation.** In the first evaluation the worst
  cases were mostly under-segmented. Here BRATS_257, BRATS_380 and BRATS_104 get 2–4 times the
  true core, and the false ET in both empty-ET cases is the same pattern.
- **One large tumor is under-segmented:** BRATS_368 (true ET 22.5 mL, predicted 7.2 mL).
- **WT boundary outliers.** Four cases have WT HD95 above 30 mm (BRATS_380: 87 mm, BRATS_078:
  54 mm) with WT Dice 0.72–0.78, from false-positive or missed islands away from the main tumor.


## Limitations

- **Old, small dataset.** MSD Task01 is BraTS 2016/2017 data: 484 cases (370 patients) from older
  scanners and protocols. Results on BraTS 2023+ GLI (about 1250 cases, newer scanners and
  protocols) may differ, and these numbers are not comparable with BraTS challenge leaderboards,
  which use other data, a hidden test set and, since 2023, lesion-wise metrics.
- **One split, one seed per model.** No cross-validation and no repeat with another seed, so
  run-to-run variance is unknown. The differences between the three models are within the
  paired intervals above, and the validation-to-test gap (0.854 vs 0.823) shows how much one
  73-case subset can move the numbers.
- **Duplicated patients still count twice inside val and test.** The split keeps each pair in
  one subset, so there is no leak into training, but a few test patients appear as two cases
  with nearly identical images and slightly different masks.
- **Empty-ET behavior is barely tested,** and it is a weak point: the model put a little false
  ET into both empty-ET test cases (and into the one in validation for the ET-weighted run).
- **No site or scanner analysis.** MSD does not ship site or scanner metadata. The training data is
  multi-institutional, but performance on an unseen site or protocol is untested.
- **No test-time augmentation, ensembling or post-processing.** Post-processing tuned on
  validation did not pass the decision rule (M7 step 2 in [PLAN.md](PLAN.md)); the others were
  not tried.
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
# needs the trained checkpoints (not in git) and the MSD data in data/raw/
uv run --no-sync python -m brats_seg.evaluate --subset val --checkpoint checkpoints/segresnet_baseline_v2/best.pt
uv run --no-sync python -m brats_seg.evaluate --checkpoint checkpoints/segresnet_baseline_v2/best.pt \
    --figures docs/figures/v2 --log outputs/runs/segresnet_baseline_v2/log.csv
# same for segresnet_et_weight_v2 and dynunet_baseline_v2 (without --figures), then:
uv run --no-sync python -m brats_seg.compare segresnet_baseline_v2 segresnet_et_weight_v2 \
    dynunet_baseline_v2 --subset test --out outputs/compare/test_v2.md
```

This writes `outputs/eval/<run>/<subset>/per_case.csv`, `summary.json` and `summary.md`
(git-ignored) and, with `--figures`, the figures in `docs/figures/v2/`. The training split is
refused.

---

## Superseded: first evaluation on the leaky split (2026-12-09)

> [!IMPORTANT]
> **Superseded: leaky split.** MSD Task01 contains 114 patients twice under different case IDs
> (same scan, rescaled intensities). My first split was by case ID, so 23 of the 73 test cases
> had the same patient in the training set (found 2026-12-10 with `brats_seg.duplicates`).
> Within this test set, those 23 cases averaged mean Dice 0.908 and the other 50 0.817, so the
> numbers below overstate performance on new patients. They are kept as a record; the results
> above replace them. Run `segresnet_baseline`, split
> [`splits/msd_task01.json`](../splits/msd_task01.json).

### Setup

| | |
|---|---|
| Data | MSD Task01_BrainTumour, split by **case ID** 338 / 73 / 73 (train / val / test), seed 42 ([`splits/msd_task01.json`](../splits/msd_task01.json)). Not patient-level: 23 test and 23 validation cases have the same patient in training |
| Model | SegResNet, 4.7 M parameters, 4 MRI channels in, 3 sigmoid outputs (WT, TC, ET) |
| Training | 200 epochs, random 128³ patches, batch size 1, Dice + BCE, AdamW with cosine schedule, mixed precision. 10.3 h on an RTX 3070, peak 3.6 GB GPU memory |
| Checkpoint | `best.pt` = epoch 105, the epoch with the highest mean **validation** Dice (0.828) |
| Test inference | whole preprocessed volume (1 mm, cropped to the brain), sliding window 128³, overlap 0.5, Gaussian blending, threshold 0.5 per channel. No test-time augmentation, no post-processing |
| Test split | 73 cases, used only for this evaluation and not for choosing the checkpoint; 23 of them duplicate a training patient |

### Test results (n = 73, superseded)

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

#### How empty regions are scored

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

### Training curves

![Training loss and validation Dice per region over 200 epochs](figures/training_curves.png)

The loss drops quickly in the first 15 epochs and then keeps falling slowly. Validation Dice
levels off from about epoch 100: the mean is 0.812 at epoch 100, 0.828 at epoch 105 (best),
0.824 at 150 and 0.825 at 200. The remaining 100 epochs at a decaying learning rate lowered the
training loss from 0.16 to 0.14 without improving validation Dice, so a shorter schedule (about
100–120 epochs) would probably give the same model in half the time. The val curves for
TC and ET move by 2–3 points between consecutive checks, so picking the best of 40
validation checks also picks some noise.

### Dice vs tumor size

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

### Qualitative examples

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

### Failure cases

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
