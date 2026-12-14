# Project plan

Brain tumor segmentation on multi-modal MRI (BraTS), built as a portfolio project.
**Not for clinical use. Not medical advice.**

Last reviewed: 2026-12-14.

## Milestones

Each milestone ends with green CI and a short README update.

### M0: Repository setup (done)
- uv project, Ruff, pytest, pre-commit, GitHub Actions CI, MIT license.
- Guardrails against committing data, checkpoints and credentials: `.gitignore`, a pre-commit
  hook and `tests/test_repo_hygiene.py`.

### M1: Data access and exploration (done on MSD Task01)
Development uses MSD Task01_BrainTumour until BraTS access is sorted out; the code takes a
`source` name (`msd` or `brats2023`), so BraTS swaps in without other changes.

- [x] Download MSD Task01 into `data/raw/` (git-ignored): `python -m brats_seg.download`.
- [x] **License checked (2026-12-08): CC BY-SA 4.0**, per the `licence` field of the
  downloaded `dataset.json`. Attribution and ShareAlike apply (see README, "Data
  acknowledgement"). The medicaldecathlon.com site could not be read that day (TLS
  certificate error), so the license was confirmed from the dataset file only.
- [x] Datalists per source (`brats_seg.sources`): the BraTS 2023+ loader checks that all 4
  sequences exist and orders channels like MSD (FLAIR, T1, T1c, T2).
- [x] Label mapping to WT/TC/ET for MSD, BraTS 2023+ and BraTS 2017-21 (`brats_seg.labels`),
  unit-tested on synthetic arrays.
- [x] Train/val/test split (70/15/15, seed 42) in `splits/msd_task01.json` (by case ID; found
  in M7 to leak duplicated patients, replaced by `splits/msd_task01_patients.json`),
  case IDs only.
- [x] PNG previews with the mask overlaid: `python -m brats_seg.preview`.
- [x] Exploratory analysis (`python -m brats_seg.eda`): geometry, region volumes, intensity
  ranges, sequence coverage. Data card in [`docs/DATA.md`](DATA.md) with two figures. Findings:
  12 cases have no ET, 7 cases have a sequence covering < 90% of the brain, and intensity
  scales vary about 4–5× between cases.
- [ ] Disk cleanup (manual): delete `data/raw/Task01_BrainTumour.tar` (7.6 GB). Only the
  extracted `data/raw/Task01_BrainTumour/` is needed.

### M2: Preprocessing pipeline (mostly done in M1)
- [x] MONAI dictionary transforms (`brats_seg.transforms`): load 4 channels, map labels to
  WT/TC/ET channels, RAS orientation, 1 mm resampling, foreground crop, channel-wise
  normalization over non-zero voxels.
- [x] Training augmentation: random 3D patches (128³), flips, intensity scale/shift.
- [x] Label mapping per source, unit-tested on synthetic arrays.
- [x] Optional on-disk cache (`monai.data.PersistentDataset`) via `build_datasets(cache_dir=...)`.
- [x] Timed on the real data (RTX 3070, 8 workers): 0.63 s per training step at batch size 1,
  1.2 s per validation case. A disk cache would need about 28 GB for all cases, so loading
  stays uncached by default.

### M3: Baseline 3D U-Net (done)
- [x] **SegResNet first** (4.7 M params), with MONAI `UNet` selectable as a comparison. Reasons
  are in the README: designed for BraTS, GroupNorm works at batch size 1, small memory use.
- [x] Dice + BCE loss per channel, AdamW, cosine LR schedule, mixed precision, gradient
  clipping. MONAI's `DiceCELoss` turned out to apply softmax cross-entropy to multi-channel
  input even with `sigmoid=True`, which is wrong for overlapping regions, so the loss is
  built from `DiceLoss` + `BCEWithLogitsLoss` (covered by a test).
- [x] YAML config (`configs/segresnet_baseline.yaml`) with `--set` overrides. Logs go to a
  local CSV (`outputs/runs/<run>/log.csv`), never to a public service.
- [x] Checkpoints `last.pt` / `best.pt` in `checkpoints/<run>/` (git-ignored), `--resume`,
  seed 42 and the config saved with each run.
- [x] Fits 8 GB: batch size 1, 128³ patches, AMP, peak 3.6 GB. Sliding-window validation
  reports Dice for WT/TC/ET.
- [x] Smoke test: 2 epochs on 16 train / 4 val cases ran end to end in about 1.5 min.
- [x] **Full run:** 200 epochs in 10.3 h on the RTX 3070 (estimate was ~13 h), peak 3.6 GB.
  Best mean validation Dice 0.828 at epoch 105; validation Dice is flat after about epoch 100,
  so 100–120 epochs would likely be enough next time.
- [ ] Optionally compare against `UNet`, or try batch size 2. Batch size 1 peaks at 3.6 GB,
  so 2 may fit in 8 GB, but the desktop already uses about 1.9 GB. Check the log's
  `peak_gpu_gb` on a short run first.

### M4: Evaluation (done)
- [x] `python -m brats_seg.evaluate`: sliding-window inference with `best.pt` on the 73 test
  cases only; Dice and HD95 per region (WT, TC, ET) per case, plus mean ± std and median.
  Empty regions follow the BraTS convention (Dice 1 / HD95 0 if both empty, Dice 0 /
  HD95 373.13 mm if only one is). Unit-tested on synthetic masks.
- [x] Test Dice WT 0.905, TC 0.838, ET 0.795 (medians 0.919 / 0.880 / 0.881). Full table,
  training curves and best / median / worst overlays in [`docs/RESULTS.md`](RESULTS.md);
  short summary in the README.
- [x] Error analysis: small ET / TC is the main failure mode (ET Dice 0.54 below 5 mL);
  missing enhancement handled correctly on the one test case without ET; the one partial-FLAIR
  test case is not an outlier. Scanner and site effects can't be analyzed: MSD has no site
  metadata.
- [ ] Optional follow-ups: small-component removal, test-time flips, a second seed to
  measure run-to-run variance.

### M5: Web demo (Gradio) (done, local only)
- [x] **Gradio over Streamlit:** ready-made image and slider components, little code, and made
  for Hugging Face Spaces (which no longer host Gradio apps for free, see below).
- [x] `brats_seg.app`: upload four NIfTI sequences or pick a held-out test example, run
  `best.pt`, slice viewer (slider, plane, sequence, overlay toggle) with WT/TC/ET colors and
  volumes in mL. Disclaimer at the top of the page.
- [x] CPU: about 22 s per case on 2 threads (8 sliding windows of 128³); the app reports the
  time of each run. A whole-volume pass was 4× faster but lost Dice on val cases, so inputs are
  limited (BraTS-sized, skull-stripped, same grid) instead of downscaled.
- [x] License check (CC BY-SA 4.0): weights and example cases published under CC BY-SA 4.0
  with attribution; code stays MIT. Details in [`docs/DEMO.md`](DEMO.md).
- [x] `python -m brats_seg.space` builds the Space folder locally (git-ignored); tested in a clean
  environment with only the Space's requirements.
- [x] HF account and token set up. Creating the Space failed (402): Gradio Spaces on CPU basic
  now need a paid plan ([`docs/DEMO.md`](DEMO.md#hosting-on-hugging-face-needs-a-paid-plan)).
- [x] Local only for now: README shows a GIF of the app on test case BRATS_131 (re-recorded with
  the v2 model; first GIF: BRATS_171) and the steps to run it locally.

### M6: Polish (done)
- [x] [Model card](MODEL_CARD.md): model details, intended use, data, training, test metrics,
  limitations, not for clinical use.
- [x] README top: summary, test results table, demo GIF, badges; "What I'd do next" section.
- [x] GitHub repo description, topics and website set.
- [x] Architecture figure (`python -m brats_seg.architecture`, drawn from the config and model).
- [x] Weights and two example cases in a Hugging Face model repo
  (`FabianAimodel/brain-tumor-segresnet`); `python -m brats_seg.hub download` runs the demo
  without training.
- [x] Security check: history scanned for secrets, `.cache/` ignored, Dependabot alerts on.
- [x] Model repo made public (2026-12-11), after its history was removed: the repo was deleted
  and recreated with only the v2 weights, the two v2 examples and the card, so the v1 weights
  and old examples are not reachable by an old commit ID.
- [x] Static project website in `site/` (landing page, v2 results, the leak story, viewer for four
  held-out test cases with slice slider, sequence switch and prediction / reference overlays),
  built by `python -m brats_seg.site`, 3.9 MB, deployed by `.github/workflows/pages.yml`.
- [x] GitHub Pages enabled (Source: GitHub Actions); the site is live at
  https://fabianhaxhiaj22.github.io/BrainTumor-Segmentation/ and is the repo's website.
- [x] Site redesign: dark theme with one accent, stat cards, the leak as a callout, a live slice
  preview in the hero, viewer controls in a side panel (stacked on mobile), checked for contrast,
  focus states and alt text.

### M7: Model improvements (in progress)
Goal: a second architecture on the same split, and a fix for small enhancing tumor
(ET < 5 mL, Dice 0.54 on test). Every choice is made on **validation** (73 cases, 20 with
0 < ET < 5 mL); the test split is evaluated **once**, at the end, for all frozen candidates.

Measured on the RTX 3070 (batch 1, 128³, AMP, model step only): SegResNet 4.7 M params,
2.6 GiB, 0.13 s; DynUNet 32–320 31.2 M, 2.6 GiB, 0.19 s; UNETR 102.5 M, 3.5 GiB, 0.18 s.
The baseline's full step took 0.63 s, so training was limited by data loading, not the GPU.

- [x] **Second architecture: DynUNet**, the nnU-Net 3d_fullres-style 3D U-Net
  ([`configs/dynunet_baseline.yaml`](../configs/dynunet_baseline.yaml)). Same split, patches,
  loss, optimizer and 200-epoch schedule as the baseline, so only the network changes. Not
  UNETR: it fits, but a ViT encoder needs far more than 338 cases (or pretraining) and its
  16³ patch tokens are coarse for small ET. MONAI's `UNet` is not used either: its first
  layer is strided, so it has no full-resolution features.
- [x] Disk cache (`data.cache_dir`) keyed by the transform pipeline; training labels stored
  as uint8 (~70 MB per case).
- [x] Small-ET options, cheapest first: (A) post-processing tuned on validation
  (`brats_seg.postprocess`: per-region thresholds, minimum component size, ET ⊂ TC ⊂ WT
  nesting), no training; (B) region-weighted loss (`optim.region_weights`) and an optional
  ET Tversky term (`optim.lambda_tversky_et`); (C) ET-centred patch sampling
  (`data.sampling=labels`, `data.label_ratios`).
- [x] `brats_seg.compare`: overall table, ET / TC size bins, small-ET detection, paired
  bootstrap 95% intervals.
- [x] Step 0: cache + timing test: 0.18 s/step (0.63 uncached). The first cache was 69 GB
  because cropped tensors kept their uncropped storage; fixed (27 GB). Training RAM: 8 + 8
  persistent loader workers (each ~0.75 GB on Windows) left < 4 GB free on 32 GB and the run
  was stopped; validation now uses 2 non-persistent workers (7 GB for training in total).
- [x] Step 1: DynUNet, 200 epochs in 4.1 h. Best validation mean Dice 0.817 at epoch 135
  (WT 0.884, TC 0.804, ET 0.763) vs SegResNet 0.828 (0.889, 0.812, 0.782).
- [x] Step 2: post-processing searched on validation for both models (thresholds, minimum
  component size, ET → NCR relabelling below N voxels, nesting). **Not adopted for either
  model.** Removing small ET only helps the 2 validation cases without ET and always costs
  small true ET (SegResNet, ET → NCR below 200 voxels: ET Dice on 0 < ET < 5 mL 0.619 →
  0.542); a lower threshold adds at most +0.006 there. Tuned settings fail the decision rule
  even in-sample (small-ET change +0.006, 95% CI [−0.000, +0.012] for SegResNet; +0.000 for
  DynUNet), and 5-fold cross-validation inside validation shows them lowering ET Dice
  (−0.020 / −0.017). Small ET needs a training-side change (steps 3–4).
- [x] Step 3: SegResNet with ET weighted 2:1:1 in the loss
  ([`configs/segresnet_et_weight.yaml`](../configs/segresnet_et_weight.yaml)), 200 epochs in
  2.9 h. Best validation mean Dice 0.830 at epoch 140 (baseline 0.828). Validation, paired
  against the baseline: ET Dice on 0 < ET < 5 mL 0.619 → 0.669, **+0.050 [+0.015, +0.092]**;
  mean Dice +0.003; WT −0.005 [−0.009, −0.000], TC +0.009. **Meets the decision rule**, also
  on validation without duplicated patients (+0.038 [+0.003, +0.082], 47 cases). One seed
  per model, so run-to-run variance is not measured.
- [ ] Step 4 (optional): ET-centred sampling run.
- [x] **Duplicated patients in MSD Task01 (found in step 3).** 114 pairs of cases are the same
  patient (images identical after normalization, r = 1.000; next-closest pair 0.968), often
  with slightly different masks: 228 of 484 cases, 370 patients. The first split was by case,
  so 23 of 73 test and 23 of 73 validation cases had a twin in training; on the old test set
  those 23 averaged mean Dice 0.908 vs 0.817 for the other 50. Fixed: `brats_seg.duplicates`
  and `splits/msd_task01_patients.json` (338 / 73 / 73 cases, 253 / 55 / 62 patients, every
  pair in one subset). Old test numbers in README, RESULTS and the model card are marked
  superseded.
- [x] Retrain on the patient split (`*_v2` runs): SegResNet baseline, SegResNet ET-weighted,
  DynUNet. Best validation mean Dice 0.854 (epoch 190), 0.845 (epoch 80), 0.848 (epoch 180).
  Validation, paired against the SegResNet baseline: ET-weighted ET Dice on 0 < ET < 5 mL
  0.667 → 0.676, +0.009 [−0.014, +0.035], mean Dice −0.009 [−0.022, +0.001]: **fails the
  decision rule** (interval includes 0, and mean Dice drops by more than 0.005), so the step-3
  gain did not hold on the patient split. DynUNet: mean −0.006 [−0.015, +0.003], small ET
  −0.026 [−0.078, +0.018].
- [x] **Frozen before the test run (2026-12-11):** the final model is the **SegResNet
  baseline v2** (`checkpoints/segresnet_baseline_v2/best.pt`, epoch 190): no small-ET variant
  passed the rule, and among architectures the one with the higher validation mean Dice is
  kept. All three v2 models are tested once, with no change afterwards.
- [x] Step 5: one test evaluation of the frozen candidates (2026-12-11); comparison and size
  tables in [RESULTS.md](RESULTS.md). Final SegResNet: Dice WT 0.898 / TC 0.813 / ET 0.758,
  mean 0.823 (leaky first split: 0.846). ET-weighted 0.820, DynUNet 0.815; paired differences
  all within noise. ET < 5 mL: 0.632 (19 cases); both empty-ET test cases get a little false ET.
- [x] Demo and Hugging Face model repo updated to the v2 model (2026-12-11): new weights,
  examples BRATS_131 (median test Dice) and BRATS_459 (worst) from the patient-split test set,
  GIF re-recorded. The old examples were not held out any more (BRATS_171 is in val, BRATS_381
  in train).

Decision rule, fixed before any test run: a small-ET variant is adopted only if validation ET
Dice on 0 < ET < 5 mL rises (paired bootstrap 95% interval above 0) and the mean Dice over
all regions drops by at most 0.005.

### M8: External validation on BraTS 2023 GLI (done, no retraining)
Goal: test the frozen final model (SegResNet baseline v2) once on data it was not trained on.

- [x] Data: BraTS 2023 GLI training data (1251 cases, 1133 patients) and the organizers'
  BraTS 2023 → 2017 mapping, from Synapse (`syn51156910`), unzipped outside the repository
  (`C:\brats2023\`). Terms read 2026-12-14: CC BY-NC 4.0, attribution statement and citations
  required (in DATA.md, README, model card, site). No images are redistributed.
- [x] Converter (`brats_seg.external convert`): channels `t2f, t1n, t1c, t2w` → FLAIR, T1, T1gd,
  T2; labels NCR 1 → MSD 2, edema 2 → MSD 1, ET 3 → 3; reoriented to RAS. Found: the raw arrays
  are mirrored in x and y against MSD, and the headers (LPS vs identity) record it, so the
  existing RAS reorientation lines them up. Checked by a unit test, on a scan in both datasets
  (BraTS-GLI-00102-000 = MSD BRATS_459: identical preprocessed input and region voxel counts)
  and by eye on five converted cases.
- [x] Overlap removed (`exclude` → `splits/brats2023_external.json`): 285 cases the mapping lists
  in BraTS 2017 (MSD Task01 = BraTS 2016/2017) dropped. Cross-check with image fingerprints
  against all 750 MSD images: all 285 match at r = 1.000 (262 labeled MSD cases, 114 of them
  twice = MSD's 114 duplicated patients; 23 only in MSD's unlabeled test images), no other case
  above 0.469. No second timepoint of a dropped patient remained. **966 cases kept (848
  patients).**
- [x] One evaluation (`evaluate`, `report`), same preprocessing and inference as the MSD test:
  **mean Dice 0.885 [0.875, 0.894]**, WT 0.912, TC 0.893, ET 0.849 (95% bootstrap over
  patients), against 0.823 [0.791, 0.852] on MSD test (+0.061 [+0.031, +0.096]). Size bins
  and subgroups in RESULTS.md. ET < 5 mL: 0.646 (136 cases).
- [x] Why higher (`relabel`): not leakage, not easier labels (47 MSD test scans that are also in
  BraTS 2023 score −0.016 [−0.036, −0.002] against the 2023 labels); higher in every size bin, so
  most likely the newer cases themselves.
- [x] RESULTS, README, model card, data card and site updated (scores only).

## Manual steps

These need you; they can't be automated from this repo.

### 1. Get the data

#### What I checked, and what I couldn't confirm

I read the official BraTS pages on Synapse on 2026-12-08:

- **BraTS 2026** (`syn74274097`) has **no adult glioma segmentation task**. Its tasks are
  metastases, pediatric, GoAT, inpainting and pathology. It is finished, and its data
  pages say access is "temporarily not available to non-registered participants".
- **BraTS 2025 Lighthouse** (`syn64153130`) is closed. Its *Data Access/Download* page
  (updated 2026-04-28) says: *"The BraTS 2025 post-challenge dataset, which includes the
  training data (with GT labels) and validation data (without GT labels), will be hosted
  on The Cancer Imaging Archive (TCIA)."* The old Synapse steps on that page are
  commented out.
- **Unconfirmed:** whether the BraTS 2025 glioma data is **already live on TCIA**, and
  under which license. I couldn't find a TCIA listing for it.
- **Unconfirmed:** whether the Synapse data-access form below still grants access. I
  couldn't read the posts in the official "[Mega-thread] Data Access" thread (last active
  2026-11-12) without logging in.

#### Steps, in order of preference

**A. Check TCIA first**
1. Search [cancerimagingarchive.net](https://www.cancerimagingarchive.net/) for "BraTS"
   and look for a 2025 glioma (BraTS-GLI) collection.
2. If it's there, read the license and data usage policy. Some TCIA collections need a
   signed data use agreement.
3. Download with the method the collection page names (often the NBIA Data Retriever or
   Aspera). Then put the case folders in `data/raw/`.

**B. Synapse route (worked for BraTS 2023 to 2025; may no longer work)**
1. Create a free account on [synapse.org](https://www.synapse.org/) and verify your email.
2. Open the BraTS 2025 project (`syn64153130`) → *Data Access/Download*, or the
   [discussion board](https://www.synapse.org/Synapse:syn64153130/discussion/default), and
   read the latest organizer post about access.
3. If the form is still open: submit the BraTS Data Access Google Form **once** (link on
   that page), wait for the email invitation to the BraTS Data Access Team, and click
   **Join**.
4. Go to the *Files* tab and download the adult glioma training data. The 2025 page listed
   "BraTS-GLI Pre-treatment" (`syn65773245`) and "BraTS-GLI (2023)" (`syn51514105`).
   Prefer **pre-treatment GLI**: it has 3 tumor labels and matches the plan. Post-treatment
   data adds a 4th label, resection cavity.
5. For scripted downloads: create a Personal Access Token (Synapse → Account Settings),
   set it as the environment variable `SYNAPSE_AUTH_TOKEN` in your shell (you can keep a
   copy in the git-ignored `.env`, but never commit it), then run
   `uv run --with synapseclient synapse get -r <synID> --downloadLocation data/raw/`.
6. If something fails, ask on the discussion board. Organizers answer there.

**C. Start now without waiting: MSD Task01_BrainTumour (in use)**
- 484 labeled training cases derived from BraTS 2016/2017, CC BY-SA 4.0 (confirmed in its
  `dataset.json`), no registration needed. Download with
  `uv run --no-sync python -m brats_seg.download` (7.6 GB archive from MONAI's mirror,
  MD5-checked, about 15 GB on disk with the archive; delete the `.tar` afterwards to save
  space). Use it to build M2–M3 while BraTS access is pending.
- It is older and smaller, so final results should come from BraTS GLI if you get access.

**All routes:**
- Keep data under `data/` (git-ignored). Set `BRATS_DATA_DIR` in `.env`.
- Read and follow the dataset's terms. Cite the papers it asks you to cite.
- Disk: plan for roughly 50 GB free (raw data plus cached preprocessing). This is an
  estimate; check the size on the download page.

### 2. GPU setup

Already checked on this machine: an **NVIDIA RTX 3070 (8 GB)** with driver 621.14, and
PyTorch `2.15.0+cu134` reporting `torch.cuda.is_available() == True`.

On a fresh machine:
1. Install a recent NVIDIA driver (it must support CUDA 13.4; check with `nvidia-smi`).
   You don't need a separate CUDA toolkit, because the PyTorch wheels bring their own
   runtime.
2. Run `uv sync --extra cu134` (the NVIDIA GPU / CUDA build of PyTorch).
3. Verify with `uv run --no-sync python -c "import torch; print(torch.cuda.is_available())"`.

What to expect on 8 GB VRAM: a 3D U-Net fits with 128³ patches, batch size 1–2 and mixed
precision. A full BraTS training run will probably take many hours to a few days. Plan to
train overnight, start with a short smoke run on a subset, and lower the patch size to 96³
if you run out of memory. If local training is too slow, a cloud notebook GPU (Kaggle,
Colab) or a rented GPU is an option. Check the dataset terms before uploading BraTS data
to a third-party service.

### 3. Publish the demo (M5, optional, paid)
- Hosting the Gradio app on Hugging Face needs a paid plan (PRO). With one, create the Space:
  see [`docs/DEMO.md`](DEMO.md#manual-steps-create-and-publish-the-space).
- Weights and example cases go out under CC BY-SA 4.0 with attribution (reasoning in DEMO.md).
