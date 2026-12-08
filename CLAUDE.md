# CLAUDE.md

Brain tumor segmentation on multi-modal MRI (BraTS) with PyTorch + MONAI. Portfolio project.
Not for clinical use. See `README.md` for the overview and `docs/PLAN.md` for milestones.

## Commands

```bash
uv sync --extra cu134            # install with CUDA torch (local RTX 3070)
uv sync --extra cpu              # install with CPU torch (CI uses this)
uv run ruff check .              # lint
uv run ruff format .             # format
uv run python -m pytest          # tests (the pytest.exe launcher is blocked by Windows Application Control here)
uv run pre-commit run --all-files
```

The `cpu` and `cu134` extras conflict; always pass exactly one to `uv sync`.
If uv is not on PATH, use `python -m uv`.

## Structure

- `src/brats_seg/`: package (src layout, built with uv_build).
- `tests/`: pytest. Tests must run without any real patient data; use small synthetic arrays.
- `docs/PLAN.md`: milestones and the user's manual steps (data access, GPU).
- `data/`, `checkpoints/`, `outputs/`: local only, git-ignored.
- CI: `.github/workflows/ci.yml` runs `uv sync --locked --extra cpu`, then ruff check, ruff
  format --check and `python -m pytest`. Keep `uv.lock` committed and current.

## Rules

- Never commit imaging data (`*.nii*`, DICOM, etc.), labels, checkpoints (`*.pt`, `*.pth`,
  `*.ckpt`) or credentials (`.env`, Synapse tokens). `tests/test_repo_hygiene.py` and the
  pre-commit hook enforce this; extend them rather than weakening them.
- Keep the "Not for clinical use / not medical advice" disclaimer in the README and in the demo.
- Never add Claude or any AI as co-author, collaborator or contributor. No `Co-Authored-By` lines.
- Never write "made with AI", "Generated with Claude Code" or similar in commits, PRs, READMEs or
  code comments.
- Commit messages are plain and descriptive, written as if by the user.
- Work on `dev` or feature branches; `main` is protected and changes land via pull request.
