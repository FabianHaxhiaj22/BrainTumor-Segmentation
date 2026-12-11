"""Model repo helpers on synthetic data; the Hugging Face API is replaced by fakes."""

import shutil
from pathlib import Path

import huggingface_hub
import pytest
import torch

from brats_seg import hub
from brats_seg.config import load_config
from brats_seg.train import build_model


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    cfg = load_config(None, ["model.init_filters=8", "data.patch_size=[16, 16, 16]"])
    path = tmp_path / "best.pt"
    torch.save({"model": build_model(cfg.model).state_dict(), "config": cfg.to_dict(),
                "epoch": 3, "best_dice": 0.5}, path)  # fmt: skip
    return path


def test_model_card_has_metadata_license_and_disclaimer() -> None:
    card = hub.model_card(["BRATS_131"])
    assert card.startswith("---\nlicense: cc-by-sa-4.0\n")
    assert "pipeline_tag: image-segmentation" in card
    assert "Not for clinical use. Not medical advice." in card
    assert "[!WARNING]" not in card  # GitHub-only syntax
    assert "[!IMPORTANT]" not in card and "Superseded (leaky split)" in card
    for cite in ("Antonelli", "Simpson", "Menze", "Bakas"):
        assert cite in card
    assert "BRATS_131" in card and "python -m brats_seg.hub download" in card
    # Relative links from docs/ now point at GitHub.
    assert "](RESULTS.md" not in card and "](../" not in card
    assert f"{hub.GITHUB_URL}/blob/main/docs/RESULTS.md" in card
    assert f"{hub.GITHUB_URL}/blob/main/configs/segresnet_baseline.yaml" in card
    # The usage section comes before the first section of the docs card.
    assert card.index("## Files and how to use them") < card.index("## Model details")


def test_absolute_links_keep_anchors_and_external_urls() -> None:
    text = "[a](DEMO.md#license) [b](../README.md) [c](https://x.org/y) [d](#local)"
    out = hub._absolute_links(text)
    assert f"]({hub.GITHUB_URL}/blob/main/docs/DEMO.md#license)" in out
    assert f"]({hub.GITHUB_URL}/blob/main/README.md)" in out
    assert "](https://x.org/y)" in out and "](#local)" in out


def test_prepare_model_repo(checkpoint: Path, msd_root: Path, tmp_path: Path) -> None:
    out = hub.prepare_model_repo(checkpoint, tmp_path / "repo", data_root=msd_root,
                                 cases={"BRATS_001": "Example one"})  # fmt: skip
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == [
        "README.md",
        "examples/BRATS_001/flair.nii.gz",
        "examples/BRATS_001/info.json",
        "examples/BRATS_001/t1.nii.gz",
        "examples/BRATS_001/t1c.nii.gz",
        "examples/BRATS_001/t2.nii.gz",
        "model.pt",
    ]
    assert hub.check_weights(out / "model.pt")["epoch"] == 3
    with pytest.raises(KeyError, match="BRATS_999"):
        hub.prepare_model_repo(checkpoint, tmp_path / "x", data_root=msd_root,
                               cases={"BRATS_999": "nope"})  # fmt: skip


def test_upload_creates_a_private_repo(checkpoint: Path, msd_root: Path, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    calls: dict = {}

    class FakeApi:
        def create_repo(self, repo_id, **kwargs):
            calls["create"] = (repo_id, kwargs)
            return f"https://huggingface.co/{repo_id}"

        def upload_folder(self, **kwargs):
            calls["upload"] = kwargs

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    with pytest.raises(FileNotFoundError, match="prepare"):
        hub.upload(tmp_path / "empty", "me/model")
    folder = hub.prepare_model_repo(checkpoint, tmp_path / "repo", data_root=msd_root,
                                    cases={"BRATS_001": "Example one"})  # fmt: skip
    hub.upload(folder, "me/model")
    repo_id, kwargs = calls["create"]
    assert repo_id == "me/model" and kwargs["private"] is True and kwargs["repo_type"] == "model"
    assert calls["upload"]["folder_path"] == str(folder)
    # examples of an earlier upload are removed, so a download never mixes old and new cases
    assert calls["upload"]["delete_patterns"] == ["examples/**"]


def test_download_checks_the_weights(checkpoint: Path, msd_root: Path, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    remote = hub.prepare_model_repo(checkpoint, tmp_path / "remote", data_root=msd_root,
                                    cases={"BRATS_001": "Example one"})  # fmt: skip
    seen: dict = {}

    def fake_snapshot_download(*, repo_id, repo_type, revision, local_dir, allow_patterns):
        seen.update(repo_id=repo_id, revision=revision, patterns=allow_patterns)
        shutil.copytree(remote, local_dir, dirs_exist_ok=True)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    out = hub.download("me/model", tmp_path / "local", revision="v1")
    assert seen == {"repo_id": "me/model", "revision": "v1", "patterns": hub.DOWNLOAD_PATTERNS}
    assert (out / "examples" / "BRATS_001" / "t1c.nii.gz").is_file()

    torch.save({"model": {}}, remote / "model.pt")  # not an exported payload
    with pytest.raises(ValueError, match="not a weights file"):
        hub.download("me/model", tmp_path / "bad")
