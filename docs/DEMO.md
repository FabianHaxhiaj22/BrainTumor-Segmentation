# Demo: Gradio app

A small web app that runs the SegResNet baseline on one case and shows the result.
**Not for clinical use. Not medical advice.** The disclaimer is shown at the top of the page.

Status (2026-12-09): built and tested locally. **Local only, not hosted.** Hugging Face now
requires a paid plan (PRO) to host a Gradio Space on its basic CPU hardware (details
[below](#hosting-on-hugging-face-needs-a-paid-plan)). The Space folder is assembled locally in
`outputs/space/` (git-ignored), ready to upload if that changes. The GIF at the top of the
[README](../README.md) shows the app running locally.

## What it does

- **Input:** four NIfTI files (FLAIR, T1, T1c, T2), co-registered and skull-stripped, about
  1 mm (BraTS-style), or one of two bundled example cases from the held-out test split.
- **Model:** `best.pt` of run `segresnet_baseline_v2` (epoch 190, split by patient) exported
  without the optimizer state (19 MB). Same preprocessing and the same sliding-window inference
  as the test evaluation, so the demo reproduces it: on CPU it reports WT 180.8, TC 45.8 and ET
  22.7 mL for BRATS_131 and 22.5 / 1.9 / 0.9 mL for BRATS_459, within 0.01 mL of the GPU
  evaluation in `outputs/eval/segresnet_baseline_v2/test/per_case.csv`.
- **Examples:** BRATS_131 (median test Dice) and BRATS_459 (worst test Dice, a small tumor),
  both from the test split of the patient-level split.
- **Output:** a slice viewer (slider; axial, coronal or sagittal; background sequence; overlay on
  or off) with WT / TC / ET colored as in [RESULTS.md](RESULTS.md), the WT / TC / ET volumes in
  mL, and the time the segmentation took.

| Module | Role |
|---|---|
| `brats_seg.inference` | Weight export, input checks, `Segmenter` (preprocess + sliding window). No Gradio. |
| `brats_seg.overlay` | NumPy-only slice rendering with the colored regions. |
| `brats_seg.app` | The Gradio UI. |
| `brats_seg.space` | Builds the Space folder (`app.py`, `requirements.txt`, README with license, package copy, weights, examples). |

## Run it locally

Without training, from the Hugging Face model repo
[`FabianAimodel/brain-tumor-segresnet`](https://huggingface.co/FabianAimodel/brain-tumor-segresnet)
(private for now, so the download needs a Hugging Face login with access to it):

```bash
uv run --no-sync python -m brats_seg.hub download    # weights + 2 example cases -> outputs/hub/
uv run --no-sync python -m brats_seg.app --weights outputs/hub/model.pt --examples outputs/hub/examples
```

From your own checkpoint:

```bash
# 1. Build the Space folder (needs best.pt and the MSD data; writes outputs/space/, git-ignored)
uv run --no-sync python -m brats_seg.space --checkpoint checkpoints/segresnet_baseline_v2/best.pt

# 2. Start the app on http://127.0.0.1:7860 (the model runs on the CPU, as on a Space)
uv run --no-sync python -m brats_seg.app --weights outputs/space/model/model.pt \
    --examples outputs/space/examples
```

The full setup from a fresh clone is in the README:
[Run the demo locally](../README.md#run-the-demo-locally). With all threads of my desktop CPU,
the upload of BRATS_131 in the README GIF took 13.7 s (model 13.1 s).

## CPU time on a "CPU basic" Space

A "CPU basic" Space has 2 vCPUs and 16 GB RAM. I measured with torch limited to 2
threads (`OMP_NUM_THREADS=2`), in a clean virtual environment installed only from the Space's
`requirements.txt` plus Gradio 6.33.0, running the Space's own `app.py`:

| Step | Time |
|---|---|
| Preprocessing (load, RAS, 1 mm, crop, normalize) | 0.6–0.7 s |
| Model (8 sliding windows of 128³) | 21–22 s |
| Whole request, including upload, as seen by the client | 23–25 s |
| An example case shown a second time (results are cached) | < 1 s |

That was on my desktop CPU, so a Space will probably be slower; the app prints the
measured time after every run. Expect roughly 20–60 s per case.

**Why not make it faster?** A single whole-volume pass instead of sliding windows took 4–5 s,
but on validation cases it lowered Dice (WT on BRATS_241 0.89 → 0.83, on BRATS_077 0.70 →
0.53), so the demo keeps the evaluated setting. Downsampling the input would change the
physical scale the model was trained on. Instead, inputs are **limited**:

- at most 256³ voxels per file and 60 MB per upload,
- after resampling to 1 mm and cropping, at most 240 mm per axis (more means it isn't a
  skull-stripped head scan); that keeps a case at 8–12 windows,
- all four files on the same grid (same shape and affine), one 3D volume each,
- a warning if FLAIR has little zero background (probably not skull-stripped),
- one request at a time (`queue(default_concurrency_limit=1)`), and uploaded files deleted from
  the server within about two hours (Gradio's `delete_cache`, checked hourly).

## License: what publishing the weights and an example case means

*This is my reading of the license and of Creative Commons' guidance, not legal advice.*

MSD Task01_BrainTumour is licensed **CC BY-SA 4.0** (the `licence` field of its
`dataset.json`). Two things would be published:

**1. An example case (the bundled NIfTI files).** This redistributes the data itself, so the
license conditions clearly apply:

- **Attribution (Section 3(a)):** name the source (MSD, and BraTS which it derives from, with
  the papers they ask to be cited), state that it is licensed CC BY-SA 4.0 with a link to the
  license, keep any notices that come with the data, and link to the source where practical.
- **Indicate changes:** the 4-channel file is split into four files. That is a format change,
  which the license allows without creating an adaptation (Section 2(a)(4)), but noting it costs
  nothing, so the Space README and each example's `info.json` say so.
- **ShareAlike:** the files stay under CC BY-SA 4.0; they can't be relicensed.
- **No added restrictions (Section 2(a)(5)(C)):** I may not add terms that restrict what others
  can do with the data. So "not for clinical use" is worded as a **warning and disclaimer, not a
  license term**.

**2. The trained weights.** Whether trained weights count as "Adapted Material" of the training
data is legally unsettled. Creative Commons' own guidance: the license conditions apply "only
when copyright permission is required", and "AI training is often permitted by copyright"; if
the conditions do apply, "attribution could be a simple link to the source of the dataset used
to train the model", and for models based on ShareAlike content shared publicly, following
ShareAlike "would require AI developers to use the same CC license as the original works". CC
also notes that following its guidance "is likely to lead to overcompliance".

**Recommendation: publish the weights under CC BY-SA 4.0 with the same attribution.** It is the
safe choice and costs nothing for a portfolio demo. The consequence: anyone may reuse the weights,
also commercially, but must credit the source and share their own adaptations (e.g. a fine-tuned
model) under CC BY-SA 4.0. The weights can't be put under MIT or a non-commercial license.

**What the Space must carry (all generated by `brats_seg.space`):**

| Part | License | Where it is stated |
|---|---|---|
| Code (`app.py`, `brats_seg/`) | MIT | `LICENSE-CODE`, README table |
| Weights (`model/model.pt`) | CC BY-SA 4.0 | README; Space metadata `license: cc-by-sa-4.0` |
| Example cases (`examples/`) | CC BY-SA 4.0 | README, `info.json` per case, credit line in the app |

The attribution text (Space README and app footer): *"Model weights trained on, and example cases
from, the Medical Segmentation Decathlon Task01_BrainTumour (derived from BraTS 2016/2017),
licensed CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Cite Antonelli et al.,
Nature Communications 2022; Simpson et al., arXiv:1902.09063; Menze et al., IEEE TMI 2015;
Bakas et al., Scientific Data 2017."* The README also states that neither the dataset creators
nor the BraTS organizers endorse the demo, and that there is no warranty.

Also keep in mind:

- The example cases are de-identified, skull-stripped public data. Uploaded data is the
  uploader's responsibility; the app asks users not to upload identifiable patient data.
- If you later switch to BraTS 2023+ data, check its own terms before publishing weights or
  cases: BraTS data access has its own data-use conditions, separate from MSD.

Sources: [CC BY-SA 4.0 legal code](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en),
[CC: Using CC-licensed works for AI training](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/),
[CC: Understanding CC licenses and AI training, a legal primer (2025)](https://creativecommons.org/2025/05/15/understanding-cc-licenses-and-ai-training-a-legal-primer/).

## Hosting on Hugging Face needs a paid plan

On 2026-12-09, creating the Space (step 5 below) with a free account failed with
`402 Payment Required`: *"Static Spaces are free for everyone, but hosting Gradio and Docker
Spaces on free cpu-basic requires a PRO subscription."* The `huggingface_hub` docs now describe
the same rule: free accounts have no cpu-basic quota
([huggingface_hub PR #5037](https://github.com/huggingface/huggingface_hub/pull/5037)). Nothing
was created on Hugging Face. Options:

- **PRO** (about $9/month at the time of writing): the steps below work unchanged.
- **A static Space** (free) would need the model to run in the visitor's browser, for example
  exported to ONNX and run with ONNX Runtime Web, with the preprocessing rewritten in
  JavaScript.
- **Local only** (the current choice): run it as described above; the README shows a recording.

## Manual steps: create and publish the Space

These need a Hugging Face account with a paid plan (see above); nothing has been uploaded. Commands use `python -m huggingface_hub.cli.hf`
because Windows Application Control blocks the `hf.exe` launcher on this machine (elsewhere,
plain `hf` works). `<user>` is your Hugging Face username.

1. **Account.** Sign up at <https://huggingface.co/join> and confirm your email address.
2. **Access token.** Go to <https://huggingface.co/settings/tokens> → *Create new token*. Pick
   **Write** (or *Fine-grained* with write access to your own repos). Copy it once; don't paste
   it into the repo or `.env` files that get committed.
3. **Log in on this machine:**
   ```bash
   uv run --no-sync python -m huggingface_hub.cli.hf auth login
   # paste the token. If asked about a git credential, either answer works: the upload below
   # doesn't use git.
   uv run --no-sync python -m huggingface_hub.cli.hf auth whoami
   ```
4. **Build and review the folder:**
   ```bash
   uv run --no-sync python -m brats_seg.space --checkpoint checkpoints/segresnet_baseline_v2/best.pt
   ```
   Read `outputs/space/README.md` (license, attribution, disclaimer) and check that
   `outputs/space/` holds only `app.py`, `requirements.txt`, `README.md`, `LICENSE-CODE`,
   `brats_seg/`, `model/model.pt` and `examples/` (45 MB in total).
5. **Create the Space, private first:**
   ```bash
   uv run --no-sync python -m huggingface_hub.cli.hf repos create <user>/brain-tumor-segmentation \
       --repo-type space --space-sdk gradio --private
   ```
   Or in the browser: <https://huggingface.co/new-space> → name `brain-tumor-segmentation`,
   license **cc-by-sa-4.0**, SDK **Gradio**, hardware **CPU basic**, visibility
   **Private**.
6. **Upload** (files over 10 MB, here the weights, are handled automatically):
   ```bash
   uv run --no-sync python -m huggingface_hub.cli.hf upload <user>/brain-tumor-segmentation \
       outputs/space . --repo-type space --commit-message "Add brain tumor segmentation demo"
   ```
7. **Check the build.** Open `https://huggingface.co/spaces/<user>/brain-tumor-segmentation` →
   *Logs*. The first build installs the CPU build of torch and takes a few minutes. Then run both
   examples and one upload, and note the time the app reports.
8. **Make it public** when you're happy: Space → *Settings* → *Change visibility*. Then add the
   link to the README.
9. **Sleep:** a Space on CPU basic goes to sleep after some time without visitors and needs
   a short while to wake up on the next visit. To update it later, re-run steps 4 and 6.
