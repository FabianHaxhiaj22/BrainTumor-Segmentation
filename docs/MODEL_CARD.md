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
| Checkpoint | `best.pt` of run `segresnet_baseline_v2`: epoch 190 of 200, chosen by the highest mean validation Dice (0.854) |
| Version / date | v2 (patient-level split), trained and evaluated 11 December 2026, tested on external BraTS 2023 data 14 December 2026; v1 (leaky split, superseded) December 2026 |
| Code | [`configs/segresnet_baseline.yaml`](../configs/segresnet_baseline.yaml), [`src/brats_seg/`](../src/brats_seg/); MIT license |
| Weights | Hugging Face model repo [`FabianAimodel/brain-tumor-segresnet`](https://huggingface.co/FabianAimodel/brain-tumor-segresnet), public; CC BY-SA 4.0 with the data attribution (reasoning in [DEMO.md](DEMO.md#license-what-publishing-the-weights-and-an-example-case-means)). Not in the GitHub repository |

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
- **Split:** by patient, seed 42, 70 / 15 / 15 of the cases: **338 train / 73 validation / 73
  test** cases (253 / 55 / 62 patients),
  [`splits/msd_task01_patients.json`](../splits/msd_task01_patients.json), case IDs only. MSD
  Task01 contains 114 patients twice under different case IDs; each pair is kept in one subset.
  The v1 model used a split by case ID ([`splits/msd_task01.json`](../splits/msd_task01.json))
  that put 23 test and 23 validation cases in a different subset from their duplicate.
- **Labels:** MSD labels 1 edema, 2 non-enhancing tumor and necrosis, 3 enhancing tumor, mapped
  to WT = 1+2+3, TC = 2+3, ET = 3.
- **Known quirks:** 12 cases have no enhancing tumor (1 in validation, 2 in test); in 7 cases one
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
| Hardware | one RTX 3070 (8 GB): 3.1 h with preprocessed cases cached on disk, peak 3.5 GB GPU memory (during validation) |
| Seed | 42 for Python, NumPy, torch and data loading; one run |

Validation mean Dice: 0.837 at epochs 50 and 100, 0.851 at 150, 0.854 at 190 (best), 0.853 at 200.

## Evaluation

**Test split, 73 cases (62 patients, none in training)**, used once, after training, checkpoint
selection and the choice between models, all made on validation. Metrics per case, then mean ±
standard deviation and median over cases. HD95 is the 95th-percentile Hausdorff distance in mm.

| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |
|---|---|---|---|---|
| WT (whole tumor) | 0.898 ± 0.068 | 0.924 | 8.6 ± 12.8 | 4.0 |
| TC (tumor core) | 0.813 ± 0.156 | 0.873 | 7.2 ± 6.0 | 5.9 |
| ET (enhancing tumor) | 0.758 ± 0.233 | 0.843 | 16.1 ± 60.7 | 2.2 |

- **Empty regions** follow the BraTS convention: if both ground truth and prediction are empty,
  Dice 1 and HD95 0 mm; if only one is empty, Dice 0 and HD95 373 mm (the image diagonal). Two
  test cases (BRATS_026, BRATS_027) have no ET; the model predicts 0.05 and 0.16 mL of ET there,
  so both score ET Dice 0 and 373 mm. Without them, the ET HD95 mean is 6.1 mm and ET Dice over
  the 71 cases with ET is 0.779.
- **Uncertainty:** with 73 cases, the standard error of the mean Dice is about 0.008 (WT), 0.018
  (TC) and 0.027 (ET). Validation mean Dice was 0.854, test 0.823; the test tumors are smaller
  (median ET 8.7 vs 13.1 mL).
- **Alternatives tested once on the same cases:** SegResNet with ET weighted 2:1:1 in the loss
  (mean Dice 0.820) and DynUNet (0.815). Neither difference is clear of noise; neither passed
  the selection on validation. Details in [RESULTS.md](RESULTS.md#model-comparison-on-the-test-set).

**Performance by tumor size** (the main factor; Spearman correlation of ET Dice with ET volume
0.54):

| ET volume (ground truth) | Cases | ET Dice mean |
|---|---|---|
| < 5 mL (not empty) | 19 | 0.632 |
| 5–15 mL | 29 | 0.823 |
| ≥ 15 mL | 23 | 0.846 |

Volumes are not biased overall: the median ratio of predicted to true volume is 1.00 (WT), 1.02
(TC) and 1.05 (ET). Among the worst cases, small cores are more often over- than
under-segmented.

### External validation (BraTS 2023)

The frozen model was run once on 14 December 2026, with no retraining or tuning, on **966 BraTS
2023 GLI training cases (848 patients)** that are not part of its training data. BraTS 2023
contains the BraTS 2016/2017 patients that MSD Task01 is built from, so 285 of its 1251 cases were
excluded: every case the organizers' BraTS 2023 → 2017 mapping lists in BraTS 2017. Image
fingerprints against all 750 MSD images confirm it (all 285 match at r = 1.000, no kept case above
0.469). Preprocessing, inference and threshold are those of the MSD test run. Mean Dice with 95%
bootstrap intervals over patients:

| Region | BraTS 2023 (n = 966) | MSD test (n = 73) | Difference |
|---|---|---|---|
| WT (whole tumor) | 0.912 [0.904, 0.919] | 0.898 [0.879, 0.914] | +0.014 [−0.004, +0.034] |
| TC (tumor core) | 0.893 [0.880, 0.906] | 0.813 [0.774, 0.848] | +0.080 [+0.041, +0.121] |
| ET (enhancing tumor) | 0.849 [0.835, 0.861] | 0.758 [0.700, 0.810] | +0.091 [+0.037, +0.150] |
| **Mean** | **0.885 [0.875, 0.894]** | 0.823 [0.791, 0.852] | +0.061 [+0.031, +0.096] |

- **Small enhancing tumor is still the weak spot.** ET Dice is 0.646 [0.587, 0.703] on the 136
  cases with less than 5 mL of enhancing tumor, about the same as on MSD test (0.632), against
  0.897 at 15 mL or more. Of the 31 cases with a mean Dice below 0.5, half have less than 1 mL of
  enhancing tumor (diffuse, barely enhancing tumors), and four of the six cases without enhancing
  tumor get a little false ET.
- **Why the external score is higher than the internal one is unexplained.** Two causes are ruled
  out: leakage (no kept case matches an MSD image) and easier labels (on 47 MSD test scans that
  are also in BraTS 2023, the 2023 labels score −0.016 lower). Larger tumors explain only part of
  it, since BraTS 2023 also scores higher within every size bin. The newer scans (886 of the 966
  were first released in BraTS 2021) may simply be easier for the model, but without scanner or
  acquisition metadata this cannot be shown. Read the higher number as "no drop on newer data",
  not as better performance than the internal test.
- **Not a challenge result:** public training data, whole-volume Dice, not the hidden test set
  or the lesion-wise metrics BraTS uses since 2023.
- **Data:** BraTS 2023 GLI is under CC BY-NC 4.0 and is not redistributed; no BraTS 2023 image
  appears in this card, the repository or the website. Data used in this publication were
  obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse
  ID: [syn51156910](https://www.synapse.org/brats2023). Citations are in
  [Citation and acknowledgement](#citation-and-acknowledgement).

Details, size bins and subgroups: [RESULTS.md](RESULTS.md#external-validation-brats-2023).

### Superseded: first model on the leaky split

> [!IMPORTANT]
> **Superseded (leaky split).** The first model (epoch 105 of run `segresnet_baseline`, split
> by case ID) was tested on 73 cases of which 23 had a duplicate of the same patient in
> training. They averaged mean Dice 0.908, the other 50 cases 0.817, so this table overstates
> performance on new patients. Kept as a record; the table above replaces it.

| Region | Dice mean ± std | Dice median | HD95 mean ± std (mm) | HD95 median (mm) |
|---|---|---|---|---|
| WT (whole tumor) | 0.905 ± 0.068 | 0.919 | 8.9 ± 12.8 | 3.5 |
| TC (tumor core) | 0.838 ± 0.139 | 0.880 | 8.3 ± 8.1 | 5.4 |
| ET (enhancing tumor) | 0.795 ± 0.224 | 0.881 | 14.2 ± 60.5 | 2.2 |

ET Dice on that test set was 0.538 for the 18 cases below 5 mL of ET.

## Limitations and risks

- **Small regions are the weak spot.** ET Dice drops to 0.63 below 5 mL, and small cores are
  often over-segmented. Any use that depends on small lesions would be affected most.
- **Old, narrow training data.** Trained on BraTS 2016/2017 scans only (via MSD). Tested on one
  external data set, BraTS 2023 GLI (966 cases, newer collections), where it held up; other
  scanners, protocols, countries or post-treatment scans are untested. Neither data set has
  scanner metadata, so performance per scanner is unknown.
- **No demographic analysis.** MSD ships no age, sex or other patient metadata, so the model
  cannot be checked for performance differences between patient groups.
- **Strict input assumptions.** Skull-stripped, co-registered, all four sequences, about 1 mm.
  Other inputs give unreliable output without any warning beyond the demo's basic checks.
- **False enhancing tumor.** Both test cases without enhancing tumor got a small false ET
  region (0.05 and 0.16 mL). A use that needs to tell enhancing from non-enhancing tumors
  would be affected.
- **Duplicated patients inside val and test.** No test patient is in training, but a few test
  patients appear as two near-identical cases, which weights them twice.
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
and two example cases with `python -m brats_seg.hub download` (no Hugging Face account
needed). Retraining from scratch takes
the MSD Task01 download and about 3 h on an RTX 3070 (with the 27 GB disk cache).

## Citation and acknowledgement

Trained on MSD Task01_BrainTumour (CC BY-SA 4.0). Cite: M. Antonelli et al., *Nature
Communications* 13, 4128 (2022); A. L. Simpson et al., arXiv:1902.09063 (2019); B. H. Menze et
al., *IEEE TMI* 34(10), 2015; S. Bakas et al., *Scientific Data* 4, 170117 (2017).
External test data: BraTS 2023 GLI (CC BY-NC 4.0, used for evaluation only, not redistributed).
Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS)
Challenge project through Synapse ID: [syn51156910](https://www.synapse.org/brats2023). Cite: A.
Karargyris et al., *Nature Machine Intelligence* 5, 799–810 (2023); U. Baid et al.,
arXiv:2107.02314 (2021); B. H. Menze et al., *IEEE TMI* 34(10), 2015; S. Bakas et al.,
*Scientific Data* 4, 170117 (2017); and the data citations S. Bakas et al., "Segmentation Labels
and Radiomic Features for the Pre-operative Scans of the TCGA-GBM collection", The Cancer Imaging
Archive (2017), doi:10.7937/K9/TCIA.2017.KLXWJJ1Q, and "… of the TCGA-LGG collection", The Cancer
Imaging Archive (2017), doi:10.7937/K9/TCIA.2017.GJQ7R0EF. Full list:
[DATA.md](DATA.md#external-test-data-brats-2023-gli).
SegResNet: A. Myronenko, "3D MRI brain tumor segmentation using autoencoder regularization",
BrainLes 2018 (arXiv:1810.11654).
