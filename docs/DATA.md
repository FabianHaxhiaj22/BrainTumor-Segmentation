# Data card: MSD Task01_BrainTumour

The dataset used for development until BraTS GLI access is sorted out (see [PLAN.md](PLAN.md)).
All numbers below come from `python -m brats_seg.eda` on 2026-12-08 and can be regenerated
with that command.
**Not for clinical use.**

## Source and version

| | |
|---|---|
| Name | Medical Segmentation Decathlon (MSD), Task01_BrainTumour ("BRATS" in `dataset.json`) |
| Origin | Derived from the BraTS 2016 and 2017 challenge data (multi-institutional glioma MRI) |
| Version | `release: 2.0 04/05/2018` (from `dataset.json`) |
| Download | MONAI mirror, `Task01_BrainTumour.tar`, MD5 `240a19d752f0d9e9101544901065d872`, via `python -m brats_seg.download` |
| Cases | 484 labeled training cases (used here), 266 unlabeled test cases (not used) |
| Content | One 4D NIfTI per case: FLAIR, T1w, T1gd (T1c), T2w, co-registered, skull-stripped |

## License and attribution

**[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**: the `licence` field in
`dataset.json` reads `CC-BY-SA 4.0`.

- You may use, share and adapt the data, including commercially.
- **Attribution:** cite the Decathlon papers and the BraTS papers it derives from:
  - M. Antonelli et al., "The Medical Segmentation Decathlon", *Nature Communications* 13,
    4128 (2022).
  - A. L. Simpson et al., "A large annotated medical image dataset for the development and
    evaluation of segmentation algorithms", arXiv:1902.09063 (2019).
  - B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)",
    *IEEE TMI* 34(10), 2015.
  - S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert
    segmentation labels and radiomic features", *Scientific Data* 4, 170117 (2017).
- **ShareAlike:** redistributed data or adaptations of it (preprocessed volumes, slice images
  in the README or demo) must carry the same license and credit.
- This repository stores no imaging data (no volumes). `splits/` holds case IDs only. The
  data-card figures in `docs/figures/` show aggregate statistics. The three
  `test_case_*.png` figures in [RESULTS.md](RESULTS.md) each show one axial slice of an MSD
  case; they are adaptations of the data and so are shared under CC BY-SA 4.0 with the
  credit above, which is also printed on each image.

## Label convention

| Value | MSD meaning | Regions it belongs to |
|---|---|---|
| 0 | background | none |
| 1 | edema | WT |
| 2 | non-enhancing tumor (incl. necrosis) | WT, TC |
| 3 | enhancing tumor | WT, TC, ET |

Training and evaluation use three nested binary regions: **WT** (whole tumor) = 1+2+3,
**TC** (tumor core) = 2+3, **ET** (enhancing tumor) = 3. BraTS 2023+ numbers labels
differently (1 necrotic core, 2 edema, 3 enhancing). `brats_seg.labels` maps each source to
the same regions, and the preview overlays confirm the MSD mapping: ET sits on the
enhancing rim in T1c and WT covers the FLAIR hyperintensity.

## Geometry

All 484 cases: 240 × 240 × 155 voxels, 1 × 1 × 1 mm, RAS orientation, and image and label
shapes match. The median brain volume is 1438 mL. After cropping to the brain, volumes are
about 146 × 177 × 140, so a 128³ training patch covers most of the brain.

## Splits

**Duplicated patients.** MSD Task01 merges BraTS 2016 and 2017, which share patients: 114
pairs of cases are the same scan under two case IDs, with rescaled intensities and sometimes a
slightly different mask (228 of 484 cases, so 370 distinct patients). `brats_seg.duplicates`
finds them by correlating shrunken, z-scored images: duplicated pairs score r = 1.000, the
closest other pair 0.968. The groups are in
[`splits/msd_task01_duplicates.json`](../splits/msd_task01_duplicates.json).

**Current split:** by patient, seed 42, 70/15/15 of the cases, each duplicated pair kept in one
subset: [`splits/msd_task01_patients.json`](../splits/msd_task01_patients.json).

| Subset | Cases | Patients | Cases without ET | Median WT / TC / ET (mL) |
|---|---|---|---|---|
| train | 338 | 253 | 9 | 96.3 / 34.6 / 17.0 |
| val | 73 | 55 | 1 | 92.7 / 28.3 / 13.1 |
| test | 73 | 62 | 2 | 82.8 / 22.8 / 8.7 |
| total | 484 | 370 | 12 | 94.2 / 32.0 / 14.9 |

Duplicated pairs stay in val and test as two cases (their masks differ slightly), so a few
patients count twice in those metrics.

**First split (superseded):** by case ID, seed 42, 70/15/15,
[`splits/msd_task01.json`](../splits/msd_task01.json). It was meant to be patient-level, but
it put 23 val and 23 test cases in a different subset from their duplicate in train. The first
baseline results in [RESULTS.md](RESULTS.md) used it.

| Subset | Cases | Cases without ET | Median WT / TC / ET (mL) |
|---|---|---|---|
| train | 338 | 9 | 98.8 / 32.9 / 14.6 |
| val | 73 | 2 | 76.8 / 26.2 / 14.9 |
| test | 73 | 1 | 85.9 / 36.3 / 17.8 |

## Tumor-region volumes

| Region | mean ± std (mL) | median [IQR] (mL) | min | max |
|---|---|---|---|---|
| WT | 103.3 ± 59.2 | 94.2 [57.4, 147.5] | 7.3 | 318.3 |
| TC | 38.3 ± 30.1 | 32.0 [13.8, 56.6] | 0.1 | 133.8 |
| ET | 20.3 ± 19.7 | 14.9 [5.6, 29.4] | 0.0 | 116.7 |

![Histograms of WT, TC and ET volume per case](figures/region_volumes.png)

- Every case has WT and TC. **12 cases have no enhancing tumor** (BRATS_023–027, 029, 030,
  175–178, 226). For these, ET Dice is 1 if the model also predicts no ET and 0 otherwise
  (the BraTS convention, `ignore_empty=False`). In the patient-level split one such case is in
  val and two are in test (first split: two in val, one in test), so a single false-positive ET
  blob moves mean ET Dice by about 1.4 points.
- ET and TC are small and right-skewed: the median ET is about 1% of the brain. Small regions
  are where Dice is least stable, so expect ET < TC < WT.

## Intensities

Raw intensities over brain voxels (any channel non-zero). Per-case percentiles, summarized
as the median over cases [min, max]:

| Channel | p1 | p50 | p99 |
|---|---|---|---|
| FLAIR | 63 [0, 305] | 506 [0, 817] | 1080 [65, 1905] |
| T1 | 136 [0, 1620] | 719 [40, 3622] | 1027 [65, 4614] |
| T1c | 150 [0, 1261] | 668 [44, 3368] | 1113 [102, 6144] |
| T2 | 107 [0, 622] | 452 [56, 1428] | 1122 [129, 3925] |

![Per-case intensity ranges per channel](figures/intensity_ranges.png)

- MRI intensities have no absolute unit, and their scale varies about 4–5× between cases
  (5th to 95th percentile of the per-case p99). This is why preprocessing z-scores each
  channel per case over brain voxels instead of using fixed intensity windows.
- **Partial coverage:** in 7 cases one sequence covers less than 90% of the brain. For FLAIR
  this is BRATS_006 (66%), 021 (79%), 022 (70%), 025 (50%) and 283 (66%); for T1 it is
  BRATS_096 (81%) and 114 (67%). The rest of the brain is 0 in that channel. These cases stay
  in the data (they are real acquisitions) but are worth checking in error analysis (M4).

## Known limitations

- BraTS 2016/2017-era data: older scanners and protocols, and fewer cases than BraTS 2023+
  GLI (about 1250). The model is tested on BraTS 2023 GLI as external data (next section); it
  is not trained on it.
- MSD's label 2 merges necrosis and non-enhancing tumor, so TC is comparable to BraTS TC but
  the sub-labels are not.
- MSD has one timepoint per patient, but 114 patients appear twice under different case IDs
  (see [Splits](#splits)), so a split by case ID is not patient-level. The BraTS 2023+ loader
  groups timepoints by patient.

## External test data: BraTS 2023 GLI

Used **only for testing** the frozen model (milestone M8), never for training or model choice.
Results: [RESULTS.md, External validation (BraTS 2023)](RESULTS.md#external-validation-brats-2023).

| | |
|---|---|
| Name | ASNR-MICCAI BraTS 2023 adult glioma (GLI) training data, Synapse `syn51156910` (the same cases as BraTS 2021) |
| Cases | 1251 labeled cases from 1133 patients (118 with a second timepoint, `-001`), one NIfTI per sequence: `t2f`, `t1n`, `t1c`, `t2w`, `seg` |
| Geometry | 240 × 240 × 155 voxels, 1 mm, skull-stripped, SRI24 template; headers say LPS |
| Labels | 1 necrotic / non-enhancing tumor core, 2 edema, 3 enhancing tumor |
| Kept for testing | **966 cases** that do not overlap MSD Task01 ([`splits/brats2023_external.json`](../splits/brats2023_external.json), case IDs only) |

**License and terms.** The post-challenge terms on Synapse (read 2026-12-14): the data is under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only), the
attribution statement and citations below are required, and Sage Bionetworks may share download
activity with the organizers. This repository and the project website hold **no BraTS 2023 images,
labels or derived slices**: only case IDs, aggregate scores and figures of scores.

> Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS)
> Challenge project through Synapse ID: [syn51156910](https://www.synapse.org/brats2023).

Citations the organizers ask for (any BraTS 2023 dataset, then BraTS-GLI):

- A. Karargyris, R. Umeton, M. J. Sheller, A. Aristizabal, J. George, A. Wuest, S. Pati, et al.,
  "Federated benchmarking of medical artificial intelligence with MedPerf", *Nature Machine
  Intelligence* 5, 799–810 (2023). doi:10.1038/s42256-023-00652-2
- U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and
  Radiogenomic Classification", arXiv:2107.02314 (2021).
- B. H. Menze, A. Jakab, S. Bauer, J. Kalpathy-Cramer, K. Farahani, J. Kirby, et al., "The
  Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", *IEEE Transactions on Medical
  Imaging* 34(10), 1993–2024 (2015). doi:10.1109/TMI.2014.2377694
- S. Bakas, H. Akbari, A. Sotiras, M. Bilello, M. Rozycki, J. S. Kirby, et al., "Advancing The
  Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic
  features", *Scientific Data* 4, 170117 (2017). doi:10.1038/sdata.2017.117
- Data citations: S. Bakas et al., "Segmentation Labels and Radiomic Features for the
  Pre-operative Scans of the TCGA-GBM collection", The Cancer Imaging Archive (2017),
  doi:10.7937/K9/TCIA.2017.KLXWJJ1Q; and "… of the TCGA-LGG collection", The Cancer Imaging
  Archive (2017), doi:10.7937/K9/TCIA.2017.GJQ7R0EF.

The organizers also ask for the challenge's flagship manuscript once it is published; the
Synapse page named none when it was read.

**Conversion to the MSD conventions** (`python -m brats_seg.external`; checked by a unit test
and by eye):

- Channels: the files are listed as `t2f, t1n, t1c, t2w`, which is the MSD order FLAIR, T1,
  T1gd, T2.
- Labels: BraTS 2023 1 (necrotic core) → MSD 2, 2 (edema) → MSD 1, 3 (enhancing) → 3. Both give
  WT = all tumor labels, TC = core + enhancing, ET = enhancing.
- Orientation: the raw voxel arrays of BraTS 2023 and MSD are mirrored in x and y, and the headers
  record it (LPS vs identity / RAS). The pipeline reorients to RAS, after which a BraTS 2023 case
  and its MSD copy are the same array: on case BraTS-GLI-00102-000 and its MSD copy BRATS_459,
  the preprocessed images match and the regions have identical voxel counts.

**Overlap with MSD Task01, and how it was removed.** MSD Task01 is built from BraTS 2016/2017,
and BraTS 2021/2023 reuses those patients. The organizers' mapping file
(`BraTS2023_2017_GLI_Mapping.xlsx`, one row per 2023 case with its ID in BraTS 2021, 2020, 2019,
2018 and 2017, or N/A) gives each case's first edition: 285 cases go back to BraTS 2017 (the
whole BraTS 2017 training set), 50 first appear in 2019, 30 in 2020 and 886 in 2021.

- **Rule:** drop every case listed in BraTS 2017 or earlier (285), and any other timepoint of a
  dropped patient (none).
- **Cross-check on the images**, because MSD draws on BraTS 2016 and 2017, not only on the
  BraTS 2017 training set that the mapping lists, so a scan could be in MSD without a 2017 ID:
  each case was reduced to a fingerprint
  (8× downsampled, z-scored per channel, reoriented to RAS; the method that found the MSD
  duplicates) and correlated with all 750 MSD images (484 labeled, 266 unlabeled test). All 285
  mapped cases match an MSD image at r = 1.000: 262 a labeled case (114 of them twice, which are
  exactly MSD's 114 duplicated patients) and 23 only an unlabeled test image. None of the other
  966 cases comes close: the highest correlation is 0.469.
- **Result: 966 cases kept** (899 from private collections, 33 CPTAC-GBM, 30 IvyGAP, 4
  ACRIN-FMISO), 285 excluded.
- **Label drift:** for the 262 scans that are in both MSD (labeled) and BraTS 2023, the BraTS 2023
  mask is identical to the closest MSD mask in 205 cases; over all 262 the mean Dice is WT 0.980,
  TC 0.933, ET 0.901. Some references were revised for BraTS 2021, so the external labels are
  not exactly the labels the model learned from, even for the same scans.
