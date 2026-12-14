"""Guardrail: data, checkpoints and credentials must stay ignored by git."""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MUST_BE_IGNORED = [
    "data/raw/BraTS-GLI-00000-000/BraTS-GLI-00000-000-t1c.nii.gz",
    "datasets/anything.txt",
    "scan.nii",
    "checkpoints/best.pt",
    "model.pth",
    "epoch=1.ckpt",
    "outputs/run1/metrics.json",
    "outputs/previews/BRATS_001.png",
    "data/raw/Task01_BrainTumour.tar",
    "data/raw/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz",
    "data/cache/msd/abc.pt",
    # loose credential files (no secret was ever committed; keep it that way)
    ".netrc",
    "hf_token",
    "token.txt",
    "synapse_token.txt",
    "secrets.json",
    "credentials.json",
    "checkpoints/segresnet_baseline/best.pt",
    "outputs/runs/smoke/log.csv",
    "outputs/eda/case_stats.csv",
    "outputs/eval/segresnet_baseline/per_case.csv",
    "outputs/eval/segresnet_baseline/val/probs/BRATS_001.npz",
    "data/cache/msd/0a1b2c.pt",
    "checkpoints/segresnet_baseline/last.pt",
    "outputs/space/model/model.pt",
    "outputs/space/examples/BRATS_171/flair.nii.gz",
    "outputs/space/README.md",
    ".env",
    ".env.local",
    ".synapseConfig",
    ".cache/huggingface/token",
    ".huggingface/token",
    "data/cache/BRATS_001.npy",
    "features.npz",
    "outputs/hub/model.pt",
    "outputs/hub_upload/examples/BRATS_171/t1c.nii.gz",
    # BraTS 2023 external test: organizer files, converted copies and per-case scores stay local
    "BraTS2023_2017_GLI_Mapping.xlsx",
    "data/raw/brats2023/BraTS2023_2017_GLI_Mapping.xlsx",
    "outputs/brats2023_msd/imagesTr/BraTS-GLI-00000-000.nii.gz",
    "outputs/brats2023_msd/dataset.json",
    "outputs/previews/brats2023/BraTS-GLI-00000-000.png",
    "outputs/eval/segresnet_baseline_v2/brats2023/per_case.csv",
]

MUST_BE_TRACKED = [
    ".env.example",
    "README.md",
    "src/brats_seg/__init__.py",
    "src/brats_seg/datasets.py",
    "splits/msd_task01.json",
    "splits/msd_task01_patients.json",
    "splits/msd_task01_duplicates.json",
    "configs/segresnet_baseline.yaml",
    "docs/DATA.md",
    "docs/figures/region_volumes.png",
    "docs/RESULTS.md",
    "docs/DEMO.md",
    "src/brats_seg/app.py",
    "docs/figures/training_curves.png",
    "docs/figures/test_case_worst.png",
    "docs/figures/demo.gif",
    "docs/MODEL_CARD.md",
    "docs/figures/architecture.png",
    "docs/figures/v2/test_case_worst.png",
    "site/index.html",
    "site/cases/cases.json",
    "site/cases/BRATS_131/flair.webp",
    "site/cases/BRATS_131/pred.png",
    "src/brats_seg/hub.py",
    "src/brats_seg/external.py",
    "splits/brats2023_external.json",
]


def _is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", path],
        cwd=REPO_ROOT,
        check=False,
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_sensitive_paths_are_ignored(path: str) -> None:
    assert _is_ignored(path), f"{path} is not git-ignored"


@pytest.mark.parametrize("path", MUST_BE_TRACKED)
def test_project_files_are_not_ignored(path: str) -> None:
    assert not _is_ignored(path), f"{path} is git-ignored but should be tracked"


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/MODEL_CARD.md",
        "docs/RESULTS.md",
        "docs/DEMO.md",
        "site/index.html",
        "site/viewer.html",
    ],
)
def test_docs_keep_the_disclaimer(path: str) -> None:
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    assert "Not for clinical use" in text and "Not medical advice" in text, path


def test_site_shows_msd_cases_only() -> None:
    """BraTS 2023 images must not be redistributed (its terms): the viewer holds MSD cases only."""
    import re

    cases = [p.name for p in (REPO_ROOT / "site" / "cases").iterdir() if p.is_dir()]
    assert cases and all(re.fullmatch(r"BRATS_\d{3}", c) for c in cases), cases
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    images = (".png", ".webp", ".gif", ".jpg", ".jpeg", ".nii", ".gz")
    leaked = [f for f in tracked if "brats-gli" in f.lower() and f.lower().endswith(images)]
    assert not leaked, leaked
