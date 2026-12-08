# Project plan

Brain tumor segmentation on multi-modal MRI (BraTS), built as a portfolio project.
**Not for clinical use. Not medical advice.**

Last reviewed: 2026-12-08.

## Milestones

Each milestone ends with green CI and a short README update.

### M0: Repository setup (done)
- uv project, Ruff, pytest, pre-commit, GitHub Actions CI, MIT license.
- Guardrails against committing data, checkpoints and credentials: `.gitignore`, a pre-commit
  hook and `tests/test_repo_hygiene.py`.

### M1: Data access and exploration (pipeline done on MSD Task01)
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
- [x] Patient-level train/val/test split (70/15/15, seed 42) in `splits/msd_task01.json`,
  case IDs only.
- [x] PNG previews with the mask overlaid: `python -m brats_seg.preview`.
- [ ] Exploratory analysis: label distribution per region, intensity ranges. Data card in
  `docs/DATA.md` (source, version, license, case counts, label convention).

### M2: Preprocessing pipeline (mostly done in M1)
- [x] MONAI dictionary transforms (`brats_seg.transforms`): load 4 channels, map labels to
  WT/TC/ET channels, RAS orientation, 1 mm resampling, foreground crop, channel-wise
  normalization over non-zero voxels.
- [x] Training augmentation: random 3D patches (128³), flips, intensity scale/shift.
- [x] Label mapping per source, unit-tested on synthetic arrays.
- [x] Optional on-disk cache (`monai.data.PersistentDataset`) via `build_datasets(cache_dir=...)`.
- [ ] Time a full epoch of data loading on the real data and tune workers/caching.

### M3: Baseline 3D U-Net
- MONAI 3D U-Net (try SegResNet as a second baseline), Dice + cross-entropy loss, AdamW,
  cosine LR schedule, mixed precision.
- Use a config file (YAML) for hyperparameters and log runs locally (TensorBoard), never to
  a public service with data.
- Save checkpoints to `checkpoints/` (git-ignored). Make it reproducible with seeds and the
  logged config.
- Fit on 8 GB VRAM: batch size 1–2 with 128³ patches, AMP, sliding-window validation.

### M4: Evaluation
- Dice per region (ET, TC, WT) and HD95 on the held-out test split, per case and as
  mean ± std.
- Results table and qualitative overlays (best, median and worst cases) in the README.
- Error analysis: small lesions, missing enhancement, scanner and site effects.

### M5: Web demo (Gradio)
- **Recommendation: Gradio over Streamlit.** It hosts for free on Hugging Face Spaces (a
  clickable link for recruiters), has ready-made image and slider components for a slice
  viewer, and needs little code. Streamlit is better suited to multi-page dashboards, which
  this project does not need.
- Upload or pick an example case, run inference, show axial/coronal/sagittal slices with
  colored ET/TC/WT overlays and a slice slider.
- Show the disclaimer in the app itself.
- Before publishing: confirm that the dataset terms allow sharing the trained weights and
  any example case. Use an openly licensed example (e.g. MSD, CC BY-SA 4.0) if BraTS cases
  can't be redistributed.

### M6: Polish
- Model card (intended use, limitations, data, metrics), architecture figure, results
  section, "what I'd do next".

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
  `uv run --extra cu134 python -m brats_seg.download` (7.6 GB archive from MONAI's mirror,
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
2. Run `uv sync --extra cu134`.
3. Verify with `uv run python -c "import torch; print(torch.cuda.is_available())"`.

What to expect on 8 GB VRAM: a 3D U-Net fits with 128³ patches, batch size 1–2 and mixed
precision. A full BraTS training run will probably take many hours to a few days. Plan to
train overnight, start with a short smoke run on a subset, and lower the patch size to 96³
if you run out of memory. If local training is too slow, a cloud notebook GPU (Kaggle,
Colab) or a rented GPU is an option. Check the dataset terms before uploading BraTS data
to a third-party service.

### 3. Later (M5)
- Create a Hugging Face account to host the Gradio demo on Spaces.
- Decide whether the trained weights can be published under the dataset terms (see M5).
