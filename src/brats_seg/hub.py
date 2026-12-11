"""Share the trained weights through a Hugging Face model repo, and download them again.

Download (enough to run the demo without training)::

    uv run --no-sync python -m brats_seg.hub download
    uv run --no-sync python -m brats_seg.app --weights outputs/hub/model.pt \\
        --examples outputs/hub/examples

The model repo is public, so ``download`` needs no Hugging Face login.

Publish (maintainer)::

    uv run --no-sync python -m brats_seg.hub prepare   # builds outputs/hub_upload/, review it
    uv run --no-sync python -m brats_seg.hub upload    # creates the repo PRIVATE if new, uploads

The model repo holds ``model.pt`` (weights only, see :func:`brats_seg.inference.export_weights`),
two example cases from the test split and a ``README.md`` model card built from
``docs/MODEL_CARD.md``. Weights and examples are CC BY-SA 4.0, like the training data.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import shutil
from pathlib import Path

import torch

from brats_seg.inference import export_weights
from brats_seg.sources import get_source
from brats_seg.space import DEFAULT_CASES, export_example

DEFAULT_REPO_ID = "FabianAimodel/brain-tumor-segresnet"
DEFAULT_DOWNLOAD_DIR = Path("outputs/hub")
DEFAULT_UPLOAD_DIR = Path("outputs/hub_upload")
GITHUB_URL = "https://github.com/FabianHaxhiaj22/BrainTumor-Segmentation"
REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_SOURCE = REPO_ROOT / "docs" / "MODEL_CARD.md"
DOWNLOAD_PATTERNS = ["model.pt", "README.md", "examples/*/*"]

FRONT_MATTER = """---
license: cc-by-sa-4.0
pipeline_tag: image-segmentation
tags:
  - medical-imaging
  - image-segmentation
  - 3d
  - mri
  - brain-tumor
  - brats
  - monai
  - segresnet
  - pytorch
metrics:
  - dice
---

"""

USAGE = """## Files and how to use them

| File | What it is | License |
|---|---|---|
| `model.pt` | SegResNet weights (float32) plus the preprocessing settings, 19 MB | CC BY-SA 4.0 |
| `examples/<case>/*.nii.gz` | {cases}: held-out test cases, one file per sequence | CC BY-SA 4.0 |
| `README.md` | this model card | CC BY-SA 4.0 |

Run the demo with these weights (code: [{github}]({github}), MIT):

```bash
git clone {github}.git
cd BrainTumor-Segmentation
uv sync --extra cpu   # CPU build; for an NVIDIA GPU (CUDA): uv sync --extra cu134
uv run --no-sync python -m brats_seg.hub download
uv run --no-sync python -m brats_seg.app --weights outputs/hub/model.pt \\
    --examples outputs/hub/examples
```

Or segment one case in Python. `model.pt` holds only tensors and plain settings, so it loads
with `torch.load(..., weights_only=True)`; `Segmenter` rebuilds the network from those
settings and applies the same preprocessing as the evaluation:

```python
from brats_seg.inference import Segmenter

seg = Segmenter("outputs/hub/model.pt")  # CPU by default
case = "outputs/hub/examples/BRATS_131"
result = seg([f"{{case}}/{{name}}.nii.gz" for name in ("flair", "t1", "t1c", "t2")])
print(result.volumes_ml())  # {{'WT': ..., 'TC': ..., 'ET': ...}} in mL; result.masks: 3 x D x H x W
```

## License and attribution

- **Weights** (`model.pt`): trained by FabianHaxhiaj22 on the Medical Segmentation Decathlon
  Task01_BrainTumour training data (CC BY-SA 4.0) and shared under the same license,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). If you fine-tune or adapt
  them and share the result, keep the attribution and the license.
- **Example cases** (`examples/`): from [MSD Task01_BrainTumour](http://medicaldecathlon.com/),
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: each case's
  4-channel NIfTI file was split into one file per sequence; voxel values and geometry are
  unchanged.
- MSD Task01 is derived from BraTS 2016/2017; the citations are at the end of this card.
- No warranty: provided as-is, as stated in the license. Neither the dataset creators nor the
  BraTS organizers endorse this model. "Not for clinical use" is a warning, not an extra
  license term.

"""

_LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)\s]+)\)")


def _absolute_links(markdown: str, base: str = "docs") -> str:
    """Point relative links of a file in ``docs/`` at the GitHub repo."""

    def repl(match: re.Match[str]) -> str:
        target, _, anchor = match.group(1).partition("#")
        path = posixpath.normpath(posixpath.join(base, target))
        url = f"{GITHUB_URL}/blob/main/{path}" + (f"#{anchor}" if anchor else "")
        return f"]({url})"

    return _LINK.sub(repl, markdown)


def model_card(cases: list[str], source: Path = CARD_SOURCE) -> str:
    """The Hub ``README.md``: metadata, then ``docs/MODEL_CARD.md`` with usage and license."""
    text = Path(source).read_text(encoding="utf-8")
    # GitHub alert markers ("> [!WARNING]") render as plain text on the Hub: drop them.
    text = re.sub(r"^> \[!(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\n", "", _absolute_links(text),
                  flags=re.MULTILINE)  # fmt: skip
    title, _, rest = text.partition("\n")
    usage = USAGE.format(cases=", ".join(cases) or "none", github=GITHUB_URL)
    first_section = rest.index("\n## ")
    intro, sections = rest[:first_section], rest[first_section + 1 :]
    return FRONT_MATTER + title + "\n" + intro + "\n" + usage + sections


def prepare_model_repo(
    checkpoint: Path,
    out: Path = DEFAULT_UPLOAD_DIR,
    *,
    source: str = "msd",
    data_root: Path = Path("data/raw"),
    cases: dict[str, str] | None = None,
    card_source: Path = CARD_SOURCE,
) -> Path:
    """Write ``model.pt``, ``examples/`` and ``README.md`` to ``out`` for review and upload."""
    cases = DEFAULT_CASES if cases is None else cases
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    export_weights(checkpoint, out / "model.pt")
    by_id = {str(i["id"]): i for i in get_source(source).build_datalist(Path(data_root))}
    missing = sorted(set(cases) - set(by_id))
    if missing:
        raise KeyError(f"Cases not found under {data_root}: {missing}")
    for case_id, title in cases.items():
        export_example(by_id[case_id], out / "examples", title)
    card = model_card(list(cases), card_source)
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    return out


def upload(folder: Path, repo_id: str = DEFAULT_REPO_ID, *, private: bool = True) -> str:
    """Create the model repo if needed (private unless asked otherwise) and upload ``folder``.

    An existing repo keeps its visibility: ``private`` only applies when the repo is created.
    """
    from huggingface_hub import HfApi

    folder = Path(folder)
    for name in ("model.pt", "README.md"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder / name} is missing; run `prepare` first")
    api = HfApi()
    url = api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        commit_message="Upload SegResNet weights, example cases and model card",
        # Examples from an earlier upload that are not in the folder would stay on the Hub
        # and be downloaded next to the new ones: remove them in the same commit.
        delete_patterns=["examples/**"],
    )
    return str(url)


def check_weights(path: Path) -> dict:
    """Load ``model.pt`` safely and check that it is an exported SegResNet payload."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"model", "config", "meta"} <= payload.keys():
        raise ValueError(f"{path} is not a weights file exported by brats_seg")
    if payload["meta"].get("regions") != ["WT", "TC", "ET"]:
        raise ValueError(f"{path} does not predict WT / TC / ET")
    return payload["meta"]


def download(
    repo_id: str = DEFAULT_REPO_ID,
    out: Path = DEFAULT_DOWNLOAD_DIR,
    *,
    revision: str | None = None,
) -> Path:
    """Download weights, examples and card to ``out`` and check the weights load."""
    from huggingface_hub import snapshot_download

    out = Path(out)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        revision=revision,
        local_dir=str(out),
        allow_patterns=DOWNLOAD_PATTERNS,
    )
    check_weights(out / "model.pt")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    down = sub.add_parser("download", help="download weights and examples (no training needed)")
    down.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    down.add_argument("--out", type=Path, default=DEFAULT_DOWNLOAD_DIR)
    down.add_argument("--revision", default=None, help="branch, tag or commit to pin")

    prep = sub.add_parser("prepare", help="build the model repo folder locally")
    prep.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/segresnet_baseline_v2/best.pt")
    )
    prep.add_argument("--out", type=Path, default=DEFAULT_UPLOAD_DIR)
    prep.add_argument("--source", default="msd")
    prep.add_argument("--root", type=Path, default=Path("data/raw"))
    prep.add_argument("--cases", nargs="*", default=list(DEFAULT_CASES))

    up = sub.add_parser("upload", help="create the repo (private) and upload the folder")
    up.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    up.add_argument("--folder", type=Path, default=DEFAULT_UPLOAD_DIR)
    up.add_argument("--public", action="store_true", help="create the repo public")

    args = parser.parse_args(argv)
    if args.command == "download":
        out = download(args.repo_id, args.out, revision=args.revision)
        print(f"Downloaded to {out}. Start the demo with:")
        weights, examples = out / "model.pt", out / "examples"
        print(f"  python -m brats_seg.app --weights {weights} --examples {examples}")
    elif args.command == "prepare":
        cases = {c: DEFAULT_CASES.get(c, f"Test case {c}") for c in args.cases}
        out = prepare_model_repo(args.checkpoint, args.out, source=args.source,
                                 data_root=args.root, cases=cases)  # fmt: skip
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
        print(f"Wrote {out} ({size:.0f} MB). Review README.md, then run `upload`.")
    else:
        url = upload(args.folder, args.repo_id, private=not args.public)
        new = "public" if args.public else "private"
        print(f"Uploaded to {url}.")
        print(f"A new repo is created {new}; an existing repo keeps its visibility.")


if __name__ == "__main__":
    main()
