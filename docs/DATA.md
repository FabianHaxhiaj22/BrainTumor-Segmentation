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

Patient-level, seed 42, 70/15/15, stored in [`splits/msd_task01.json`](../splits/msd_task01.json).
MSD has one scan per patient.

| Subset | Cases | Cases without ET | Median WT / TC / ET (mL) |
|---|---|---|---|
| train | 338 | 9 | 98.8 / 32.9 / 14.6 |
| val | 73 | 2 | 76.8 / 26.2 / 14.9 |
| test | 73 | 1 | 85.9 / 36.3 / 17.8 |
| total | 484 | 12 | 94.2 / 32.0 / 14.9 |

## Tumor-region volumes

| Region | mean ± std (mL) | median [IQR] (mL) | min | max |
|---|---|---|---|---|
| WT | 103.3 ± 59.2 | 94.2 [57.4, 147.5] | 7.3 | 318.3 |
| TC | 38.3 ± 30.1 | 32.0 [13.8, 56.6] | 0.1 | 133.8 |
| ET | 20.3 ± 19.7 | 14.9 [5.6, 29.4] | 0.0 | 116.7 |

![Histograms of WT, TC and ET volume per case](figures/region_volumes.png)

- Every case has WT and TC. **12 cases have no enhancing tumor** (BRATS_023–027, 029, 030,
  175–178, 226). For these, ET Dice is 1 if the model also predicts no ET and 0 otherwise
  (the BraTS convention, `ignore_empty=False`). Two such cases are in val and one is in test,
  so a single false-positive ET blob moves mean ET Dice by about 1.4 points.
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
  GLI (about 1250). Final results should come from BraTS GLI if access works out.
- MSD's label 2 merges necrosis and non-enhancing tumor, so TC is comparable to BraTS TC but
  the sub-labels are not.
- MSD scans are one timepoint per patient, so patient-level and case-level splits are the same
  here. The BraTS 2023+ loader groups timepoints by patient.
