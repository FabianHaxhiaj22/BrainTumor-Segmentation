"""External validation on BraTS 2023 GLI: the frozen model, no retraining, evaluated once.

The model was trained on MSD Task01_BrainTumour, which is built from BraTS 2016/2017. BraTS 2023
GLI contains those patients again, so they are excluded before anything is scored.

Usage (``ROOT`` is the extracted ``ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData`` folder)::

    # 1. which cases may be used -> splits/brats2023_external.json (case IDs and numbers only)
    uv run --no-sync python -m brats_seg.external exclude --root ROOT \\
        --mapping C:/brats2023/BraTS2023_2017_GLI_Mapping.xlsx --msd-root data/raw
    # 2. a few cases in the MSD layout, to check them by eye with the MSD tools
    uv run --no-sync python -m brats_seg.external convert --root ROOT --out outputs/brats2023_msd \\
        --ids BraTS-GLI-00000-000 BraTS-GLI-00002-000
    uv run --no-sync python -m brats_seg.preview --source msd --root outputs/brats2023_msd \\
        --split none --n 2 --out outputs/previews/brats2023
    # 3. inference with the frozen model and the preprocessing of the MSD test run
    uv run --no-sync python -m brats_seg.external evaluate --root ROOT
    # 4. bootstrap intervals, size bins and the comparison with the MSD test split
    uv run --no-sync python -m brats_seg.external report \\
        --figure docs/figures/v2/brats2023_dice_vs_volume.png \\
        --site-figure site/img/brats2023_dice_vs_volume.png
    # 5. MSD test scans that are also in BraTS 2023, scored against both label versions
    uv run --no-sync python -m brats_seg.external relabel --root ROOT

Conventions. BraTS 2023 files are ``t2f, t1n, t1c, t2w``; MSD channels are FLAIR, T1, T1gd, T2,
so the order is the same once the files are listed as ``brats_seg.sources`` does. BraTS 2023
labels are 1 necrosis / non-enhancing core, 2 edema, 3 enhancing; MSD labels are 1 edema,
2 non-enhancing, 3 enhancing. Both become the same WT / TC / ET regions. The raw voxel arrays of
the two releases are mirrored in x and y, and their headers say so (BraTS 2023: LPS, MSD:
identity / RAS): reorienting to RAS, as the preprocessing does, lines them up exactly.

Overlap. A case is excluded if the BraTS 2023 to 2017 mapping lists it in BraTS 2017 or earlier,
if its images match any of the 750 MSD images, labelled or not (the fingerprint of
:mod:`brats_seg.duplicates`, r above 0.99 after reorientation), or if another timepoint of the
same patient is excluded.

The data stays outside the repository; only case IDs and scores are written to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from brats_seg.duplicates import fingerprint, group_patient_id, load_groups
from brats_seg.evaluate import dice_score
from brats_seg.labels import BRATS_2023, MSD_TASK01, REGIONS, labels_to_regions
from brats_seg.sources import CHANNELS, brats2023_datalist, brats_patient_id, msd_datalist

DEFAULT_SPLIT = Path("splits/brats2023_external.json")
DEFAULT_RUN = "segresnet_baseline_v2"
LAST_MSD_EDITION = 2017  # MSD Task01 is built from BraTS 2016 and 2017
IMAGE_MATCH_R = 0.99  # same threshold as the MSD duplicate search
N_BOOT = 10_000

# BraTS 2023 label value -> MSD Task01 label value (index = BraTS 2023 value).
# 1 necrotic / non-enhancing core -> 2 non-enhancing, 2 edema -> 1 edema, 3 enhancing -> 3.
BRATS_2023_TO_MSD = np.array([0, 2, 1, 3], dtype=np.uint8)

# Size bins for the breakdown (mL of the reference region), fixed before the evaluation.
WT_BINS = (
    (0.0, 50.0, "WT < 50 mL"),
    (50.0, 100.0, "50 ≤ WT < 100 mL"),
    (100.0, float("inf"), "WT ≥ 100 mL"),
)
ET_BINS = (
    (0.0, 5.0, "0 < ET < 5 mL"),
    (5.0, 15.0, "5 ≤ ET < 15 mL"),
    (15.0, float("inf"), "ET ≥ 15 mL"),
)
TC_SMALL_ML = 10.0

# --- conversion ----------------------------------------------------------------------------


def brats2023_to_msd_labels(label: np.ndarray) -> np.ndarray:
    """Renumber a BraTS 2023 label map to MSD Task01 values (uint8); unknown values raise."""
    label = np.rint(np.asarray(label)).astype(np.int64)
    unknown = sorted(set(np.unique(label).tolist()) - {0, 1, 2, 3})
    if unknown:
        raise ValueError(f"Label values {unknown} are not BraTS 2023 GLI labels (0-3)")
    return BRATS_2023_TO_MSD[label]


def load_canonical(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """A NIfTI reoriented to RAS: ``(float32 array, affine)``."""
    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj, dtype=np.float32), img.affine


def load_canonical_image(image: str | Sequence[str]) -> np.ndarray:
    """(x, y, z, C) RAS image from one 4D NIfTI or one 3D NIfTI per channel."""
    if isinstance(image, str | Path):
        array = load_canonical(image)[0]
        return array if array.ndim == 4 else array[..., None]
    return np.stack([load_canonical(p)[0] for p in image], axis=-1)


def convert_case(item: dict, out_root: Path) -> dict[str, str]:
    """Write one BraTS 2023 datalist entry in the MSD Task01 layout.

    The image becomes one 4D float32 NIfTI with channels FLAIR, T1, T1gd, T2 and the label is
    renumbered to MSD values, both reoriented to RAS. Returns the ``dataset.json`` entry.
    """
    out_root = Path(out_root)
    paths = list(item["image"])
    _, affine = load_canonical(paths[0])
    image = load_canonical_image(paths)
    label = brats2023_to_msd_labels(load_canonical(item["label"])[0])
    name = f"{item['id']}.nii.gz"
    for folder, array in (("imagesTr", image), ("labelsTr", label)):
        (out_root / folder).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(array, affine), out_root / folder / name)
    return {"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"}


def convert(items: Sequence[dict], out_root: Path) -> Path:
    """Convert cases and write a ``dataset.json``, so ``msd_datalist(out_root)`` reads them."""
    out_root = Path(out_root)
    meta = {
        "name": "BraTS 2023 GLI in the MSD Task01 layout (local copy, do not redistribute)",
        "modality": dict(enumerate(CHANNELS)),
        "labels": {
            "0": "background",
            "1": "edema",
            "2": "non-enhancing tumor",
            "3": "enhancing tumour",
        },
        "training": [convert_case(item, out_root) for item in items],
    }
    (out_root / "dataset.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out_root


# --- overlap with MSD Task01 ---------------------------------------------------------------

_YEAR_COLUMN = re.compile(r"^brats\s*(\d{4})$", re.IGNORECASE)
_MISSING = {"", "n/a", "na", "none", "-"}


def _present(value: object) -> bool:
    return value is not None and str(value).strip().lower() not in _MISSING


def parse_mapping(rows: Iterable[Sequence[object]]) -> dict[str, dict[str, object]]:
    """``{BraTS 2023 ID: {"first_edition": year, "cohort": name}}`` from the mapping sheet.

    The sheet has one column per edition (``BraTS2023``, ``BraTS2021`` ... ``BraTS2017``) holding
    the case's ID in that edition or ``N/A``. The first edition is the earliest year with an ID.
    """
    rows = iter(rows)
    header = [str(h or "").strip() for h in next(rows)]
    years = {i: int(m.group(1)) for i, h in enumerate(header) if (m := _YEAR_COLUMN.match(h))}
    if 2023 not in years.values():
        raise ValueError(f"No BraTS2023 column in the mapping header: {header}")
    id_col = next(i for i, y in years.items() if y == 2023)
    cohort_col = next((i for i, h in enumerate(header) if h.lower().startswith("cohort")), None)
    out: dict[str, dict[str, object]] = {}
    for row in rows:
        if id_col >= len(row) or not _present(row[id_col]):
            continue
        case_id = str(row[id_col]).strip()
        present = [y for i, y in years.items() if i < len(row) and _present(row[i])]
        cohort = row[cohort_col] if cohort_col is not None and cohort_col < len(row) else None
        out[case_id] = {
            "first_edition": min(present),
            "cohort": str(cohort).strip() if _present(cohort) else "unknown",
        }
    return out


def read_mapping(path: Path) -> dict[str, dict[str, object]]:
    """Read the BraTS 2023 to 2017 GLI mapping spreadsheet (first sheet)."""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return parse_mapping(workbook.worksheets[0].iter_rows(values_only=True))
    finally:
        workbook.close()


def select_cases(
    case_ids: Iterable[str],
    first_edition: dict[str, int],
    *,
    image_matches: Iterable[str] = (),
    last_edition: int = LAST_MSD_EDITION,
    patient_id: Callable[[str], str] = brats_patient_id,
) -> dict[str, list[str]]:
    """Split case IDs into ``kept`` and the three exclusion reasons (each case in one list).

    - ``mapping``: first edition <= ``last_edition``
    - ``image_match``: not caught by the mapping, but the images match an MSD case
    - ``same_patient``: another timepoint of a patient excluded for one of the reasons above
    """
    case_ids = sorted(set(case_ids))
    unmapped = [c for c in case_ids if c not in first_edition]
    if unmapped:
        raise KeyError(f"{len(unmapped)} case(s) are not in the mapping, e.g. {unmapped[0]}")
    by_mapping = [c for c in case_ids if first_edition[c] <= last_edition]
    by_image = sorted(set(image_matches) & set(case_ids) - set(by_mapping))
    dropped = {*by_mapping, *by_image}
    dropped_patients = {patient_id(c) for c in dropped}
    same_patient = [c for c in case_ids if c not in dropped and patient_id(c) in dropped_patients]
    kept = [c for c in case_ids if c not in dropped and c not in same_patient]
    return {
        "kept": kept,
        "mapping": by_mapping,
        "image_match": by_image,
        "same_patient": same_patient,
    }


def correlations(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Pearson r of every query fingerprint with every reference one (both standardized)."""
    return np.asarray(query, np.float64) @ np.asarray(reference, np.float64).T / query.shape[1]


def nearest(query: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query fingerprint: index of the most correlated reference and that r."""
    r = correlations(query, reference)
    best = r.argmax(axis=1)
    return best, r[np.arange(len(best)), best]


def _fingerprint_item(item: dict) -> np.ndarray:
    return fingerprint(load_canonical_image(item["image"])).astype(np.float32)


def _twin_dice(pair: tuple[str, str]) -> list[float]:
    """Dice per region between the MSD label and the BraTS 2023 label of the same scan."""
    msd_label, brats_label = pair
    a = labels_to_regions(load_canonical(msd_label)[0], MSD_TASK01) > 0.5
    b = labels_to_regions(load_canonical(brats_label)[0], BRATS_2023) > 0.5
    return [dice_score(x, y) for x, y in zip(a, b, strict=True)]


def _summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "min": round(float(values.min()), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(float(values.max()), 4),
    }


def msd_unlabelled_images(msd_root: Path) -> list[dict[str, str]]:
    """MSD Task01's unlabelled test images (``imagesTs``), skipping macOS ``._`` files."""
    root = Path(msd_root)
    if not (root / "imagesTs").is_dir() and (root / "Task01_BrainTumour").is_dir():
        root = root / "Task01_BrainTumour"
    paths = sorted((root / "imagesTs").glob("BRATS_*.nii*"))
    return [{"id": p.name.split(".")[0], "image": str(p)} for p in paths]


def build_exclusions(
    root: Path, mapping: Path, msd_root: Path, *, workers: int = 8, threshold: float = IMAGE_MATCH_R
) -> dict:
    """Apply the mapping rule, cross-check it with image fingerprints, return the split JSON."""
    b23 = brats2023_datalist(root)
    msd = msd_datalist(msd_root)
    # All 750 MSD images: the labelled cases and the unlabelled test images (never trained on).
    reference = [*msd, *msd_unlabelled_images(msd_root)]
    labelled = {str(i["id"]) for i in msd}
    table = read_mapping(mapping)
    first = {c: int(v["first_edition"]) for c, v in table.items()}  # type: ignore[call-overload]
    by_mapping = {c for c in (str(i["id"]) for i in b23) if first.get(c, 9999) <= LAST_MSD_EDITION}

    print(
        f"Fingerprinting {len(reference)} MSD and {len(b23)} BraTS 2023 images ({workers} workers)"
    )
    with ProcessPoolExecutor(workers) as pool:
        msd_fp = np.stack(list(pool.map(_fingerprint_item, reference, chunksize=4)))
        b23_fp = np.stack(list(pool.map(_fingerprint_item, b23, chunksize=4)))
    ids = [str(i["id"]) for i in b23]
    corr = correlations(b23_fp, msd_fp)
    best_r = corr.max(axis=1)
    image_matches = [c for c, v in zip(ids, best_r, strict=True) if v > threshold]
    # MSD holds some scans twice (its duplicated patients), so a case can have several copies.
    copies = {
        c: [str(reference[j]["id"]) for j in np.flatnonzero(corr[k] > threshold)]
        for k, c in enumerate(ids)
    }
    labelled_copies = {c: [m for m in v if m in labelled] for c, v in copies.items()}

    groups = select_cases(ids, first, image_matches=image_matches)
    r_of = dict(zip(ids, best_r.tolist(), strict=True))
    mapped_r = np.array([r_of[c] for c in groups["mapping"]])
    other = [c for c in ids if c not in by_mapping]
    other_r = np.array([r_of[c] for c in other]) if other else np.zeros(1)
    closest_other = max(other, key=lambda c: r_of[c]) if other else None

    # How much the reference changed between MSD and BraTS 2023: Dice of the 2023 label against
    # every labelled MSD copy of the scan, keeping the closest copy per case.
    msd_by_id = {str(i["id"]): str(i["label"]) for i in msd}
    b23_by_id = {str(i["id"]): str(i["label"]) for i in b23}
    owners = [(c, m) for c in groups["mapping"] for m in labelled_copies[c]]
    with ProcessPoolExecutor(workers) as pool:
        pair_dice = list(
            pool.map(_twin_dice, [(msd_by_id[m], b23_by_id[c]) for c, m in owners], chunksize=4)
        )
    closest: dict[str, list[float]] = {}
    for (c, _), d in zip(owners, pair_dice, strict=True):
        if c not in closest or np.mean(d) > np.mean(closest[c]):
            closest[c] = d
    twin_dice = np.array(list(closest.values()))
    n_copies = Counter(len(labelled_copies[c]) for c in groups["mapping"])

    kept = groups["kept"]
    return {
        "source": "brats2023",
        "purpose": "External test set for the MSD-trained model: BraTS 2023 GLI training cases "
        "that do not overlap MSD Task01 (BraTS 2016/2017)",
        "rule": (
            f"Drop cases the mapping lists in BraTS {LAST_MSD_EDITION} or earlier, cases "
            f"whose images match an MSD Task01 case (fingerprint r > {threshold}), and other "
            "timepoints of a dropped patient"
        ),
        "mapping_file": Path(mapping).name,
        "n_cases": len(ids),
        "n_kept": len(kept),
        "n_excluded": {k: len(groups[k]) for k in ("mapping", "image_match", "same_patient")},
        "first_edition": {
            "all": _count(first[c] for c in ids),
            "kept": _count(first[c] for c in kept),
        },
        "kept_cohorts": _count(str(table[c]["cohort"]) for c in kept),
        "fingerprint": {
            "method": "8x shrink, per-channel brain z-score, Pearson r, after reorienting to RAS",
            "threshold": threshold,
            "msd_images": {"labelled": len(msd), "unlabelled_test": len(reference) - len(msd)},
            "excluded_by_mapping_best_r": _summary(mapped_r),
            "excluded_by_mapping_above_threshold": int((mapped_r > threshold).sum()),
            "excluded_by_mapping_labelled_copies": {str(k): v for k, v in sorted(n_copies.items())},
            "not_in_mapping_best_r": _summary(other_r),
            "not_in_mapping_closest": (
                {
                    "case": closest_other,
                    "msd": str(reference[int(corr[ids.index(closest_other)].argmax())]["id"]),
                    "r": round(r_of[closest_other], 4),
                }
                if closest_other
                else None
            ),
        },
        "twin_label_dice": {
            "note": "Dice of the BraTS 2023 label against the closest labelled MSD copy of the "
            "same scan",
            "n": len(twin_dice),
            "identical": int((twin_dice == 1).all(axis=1).sum()),
            **{
                r: {
                    "mean": round(float(twin_dice[:, k].mean()), 4),
                    "median": round(float(np.median(twin_dice[:, k])), 4),
                }
                for k, r in enumerate(REGIONS)
            },
        }
        if len(twin_dice)
        else None,
        "excluded": {k: groups[k] for k in ("mapping", "image_match", "same_patient")},
        "train": [],
        "val": [],
        "test": kept,
    }


def _count(values: Iterable[object]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(values).items(), key=lambda kv: str(kv[0]))}


# --- evaluation ----------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate_external(
    checkpoint: Path,
    root: Path,
    split: Path = DEFAULT_SPLIT,
    *,
    out_dir: Path | None = None,
    workers: int = 4,
    limit: int | None = None,
) -> dict:
    """Score the kept cases once with the frozen checkpoint; resumable if interrupted.

    Same preprocessing, sliding window and threshold as ``brats_seg.evaluate`` on MSD test, no
    post-processing. Writes ``per_case.csv``, ``summary.json`` and ``summary.md``.
    """
    import torch
    from monai.data import Dataset
    from torch.utils.data import DataLoader

    from brats_seg.evaluate import (
        HD95_EMPTY_MM,
        case_metrics,
        load_checkpoint,
        predict_probs,
        summarize,
        summary_markdown,
        to_masks,
        write_csv,
    )
    from brats_seg.split import apply_split, load_split
    from brats_seg.transforms import get_eval_transforms

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, info = load_checkpoint(Path(checkpoint), device)
    spacing = tuple(float(s) for s in cfg.data.spacing)
    items = apply_split(brats2023_datalist(root), load_split(split))["test"]
    if limit:
        items = items[:limit]
    out_dir = Path(out_dir) if out_dir else Path("outputs/eval") / cfg.run_name / "brats2023"
    partial = out_dir / "per_case.partial.csv"
    done = {r["id"]: r for r in _read_csv(partial)}
    todo = [i for i in items if str(i["id"]) not in done]
    print(
        f"{cfg.run_name} epoch {info['epoch']} | BraTS 2023: {len(items)} cases, "
        f"{len(done)} already scored | {device}"
    )

    loader = DataLoader(
        Dataset(todo, transform=get_eval_transforms(BRATS_2023, spacing)),
        batch_size=None,
        num_workers=workers,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, data in enumerate(loader, len(done) + 1):
        gt = data["label"].numpy() > 0.5
        pred = to_masks(predict_probs(model, data["image"], cfg, device), cfg)
        row = {"id": str(data["id"]), **case_metrics(pred, gt, spacing)}
        new_file = not partial.is_file()
        with partial.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        done[row["id"]] = row
        dice = " ".join(f"{r} {row[f'dice_{r.lower()}']:.3f}" for r in REGIONS)
        print(f"[{n}/{len(items)}] {row['id']}  Dice {dice}", flush=True)

    rows = [
        {k: (v if k == "id" else float(v)) for k, v in done[str(i["id"])].items()} for i in items
    ]
    summary = summarize(rows)
    write_csv(rows, out_dir / "per_case.csv")
    table = summary_markdown(summary, rows)
    (out_dir / "summary.md").write_text(table, encoding="utf-8", newline="\n")
    result = {
        "checkpoint": Path(checkpoint).as_posix(),
        "epoch": info["epoch"],
        "dataset": "BraTS 2023 GLI training data, cases not in MSD Task01",
        "split": Path(split).as_posix(),
        "n_cases": len(rows),
        "summary": summary,
        "hd95_empty_mm": HD95_EMPTY_MM,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if len(rows) == len(items):
        partial.unlink(missing_ok=True)
    print(table)
    return result


# --- same scans, other labels ----------------------------------------------------------


def paired_relabel(
    msd: dict[str, dict[str, float]],
    brats: dict[str, dict[str, float]],
    pairs: dict[str, str],
) -> str:
    """Markdown: Dice of the same predictions scored against MSD labels and BraTS 2023 labels.

    ``pairs`` maps an MSD test case to its BraTS 2023 copy. The model input is the same for
    both copies, so any difference comes from the reference labels.
    """
    from brats_seg.compare import bootstrap_ci

    ids = sorted(pairs)
    out = [
        f"{len(ids)} MSD test cases are also in BraTS 2023 (as excluded overlap cases). Same scans "
        "and predictions, scored against both references; difference = 2023 labels minus MSD "
        "labels, paired bootstrap 95% interval.",
        "",
        "| Region | MSD labels | BraTS 2023 labels | Difference | Cases with the same Dice |",
        "|---|---|---|---|---|",
    ]
    for label, key in zip([*REGIONS, "Mean"], [*(f"dice_{r.lower()}" for r in REGIONS),
                                               "dice_mean"], strict=True):  # fmt: skip
        a = np.array([msd[i][key] for i in ids])
        b = np.array([brats[pairs[i]][key] for i in ids])
        m, lo, hi = bootstrap_ci(b - a)
        same = int((np.abs(b - a) < 1e-4).sum())
        out.append(
            f"| {label} | {a.mean():.3f} | {b.mean():.3f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
            f"{same} / {len(ids)} |"
        )
    return "\n".join(out) + "\n"


def relabel_check(
    checkpoint: Path,
    root: Path,
    msd_root: Path,
    *,
    split: Path = DEFAULT_SPLIT,
    msd_split: Path = Path("splits/msd_task01_patients.json"),
    msd_per_case: Path = Path("outputs/eval") / DEFAULT_RUN / "test" / "per_case.csv",
    out_dir: Path = Path("outputs/eval") / DEFAULT_RUN / "msd_test_2023_labels",
    workers: int = 8,
) -> str:
    """Find MSD test cases among the excluded BraTS 2023 cases, score their 2023 copies and
    compare with the MSD-label scores. Separates label changes from case mix."""
    from brats_seg.split import load_split, save_split

    test = {str(c) for c in load_split(msd_split)["test"]}  # type: ignore[union-attr]
    mapped = set(json.loads(Path(split).read_text(encoding="utf-8"))["excluded"]["mapping"])
    msd = [i for i in msd_datalist(msd_root) if str(i["id"]) in test]
    b23 = [i for i in brats2023_datalist(root) if str(i["id"]) in mapped]
    with ProcessPoolExecutor(workers) as pool:
        msd_fp = np.stack(list(pool.map(_fingerprint_item, msd, chunksize=4)))
        b23_fp = np.stack(list(pool.map(_fingerprint_item, b23, chunksize=4)))
    corr = correlations(msd_fp, b23_fp)
    pairs = {
        str(msd[k]["id"]): str(b23[int(corr[k].argmax())]["id"])
        for k in range(len(msd))
        if corr[k].max() > IMAGE_MATCH_R
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pairs.json").write_text(json.dumps(pairs, indent=1) + "\n", encoding="utf-8")
    save_split({"train": [], "val": [], "test": sorted(pairs.values())}, out_dir / "split.json")
    evaluate_external(checkpoint, root, out_dir / "split.json", out_dir=out_dir, workers=workers)
    text = paired_relabel(_rows(msd_per_case), _rows(out_dir / "per_case.csv"), pairs)
    (out_dir / "paired.md").write_text(text, encoding="utf-8", newline="\n")
    return text


# --- report --------------------------------------------------------------------------------


def cluster_bootstrap(
    values: Sequence[float], groups: Sequence[str], n_boot: int = N_BOOT, seed: int = 0
) -> np.ndarray:
    """Bootstrap means of ``values``, resampling whole groups (patients) with replacement.

    Cases of one patient are not independent (BraTS 2023 has second timepoints, MSD repeats
    scans), so patients, not cases, are the sampling unit.
    """
    values = np.asarray(values, dtype=float)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def _ci(boot: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _bin(rows: dict[str, dict[str, float]], key: str, lo: float, hi: float) -> list[str]:
    if lo == 0:
        return [c for c, r in rows.items() if 0 < r[key] < hi]
    return [c for c, r in rows.items() if lo <= r[key] < hi]


def external_report(
    ext: dict[str, dict[str, float]],
    msd: dict[str, dict[str, float]],
    msd_patient: Callable[[str], str] = lambda case_id: case_id,
    ext_patient: Callable[[str], str] = brats_patient_id,
    groups: dict[str, dict[str, str]] | None = None,
) -> str:
    """Markdown: overall Dice with 95% CIs next to MSD test, Dice by tumor size and subgroup.

    ``groups`` adds subgroup rows, e.g. ``{"Cohort": {case_id: cohort}}``; the timepoint
    (``-000`` / ``-001``) is always included.
    """
    keys = [*(f"dice_{r.lower()}" for r in REGIONS), "dice_mean"]
    labels = [*REGIONS, "Mean"]

    def boot(rows: dict, ids: list[str], key: str, patient: Callable, seed: int) -> np.ndarray:
        return cluster_bootstrap([rows[i][key] for i in ids], [patient(i) for i in ids], seed=seed)

    def cell(rows: dict, ids: list[str], key: str, patient: Callable, seed: int = 0) -> str:
        if not ids:
            return "n/a"
        mean = float(np.mean([rows[i][key] for i in ids]))
        if len(ids) < 2:
            return f"{mean:.3f}"
        lo, hi = _ci(boot(rows, ids, key, patient, seed))
        return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"

    e_ids, m_ids = sorted(ext), sorted(msd)
    n_ep = len({ext_patient(i) for i in e_ids})
    n_mp = len({msd_patient(i) for i in m_ids})
    out = [
        f"BraTS 2023: {len(e_ids)} cases ({n_ep} patients). MSD test: {len(m_ids)} cases "
        f"({n_mp} patients). Mean Dice with a 95% bootstrap interval (10,000 resamples of "
        "patients); difference = BraTS 2023 minus MSD test, the two sets resampled independently.",
        "",
        "| Region | BraTS 2023 Dice | Median | MSD test Dice | Median | Difference |",
        "|---|---|---|---|---|---|",
    ]
    for label, key in zip(labels, keys, strict=True):
        eb = boot(ext, e_ids, key, ext_patient, 0)
        mb = boot(msd, m_ids, key, msd_patient, 1)
        d = float(np.mean([ext[i][key] for i in e_ids]) - np.mean([msd[i][key] for i in m_ids]))
        dlo, dhi = _ci(eb - mb)
        out.append(
            f"| {label} | {cell(ext, e_ids, key, ext_patient)} | "
            f"{np.median([ext[i][key] for i in e_ids]):.3f} | "
            f"{cell(msd, m_ids, key, msd_patient, 1)} | "
            f"{np.median([msd[i][key] for i in m_ids]):.3f} | {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}] |"
        )
    hd = [
        " / ".join(f"{np.median([rows[i][f'hd95_{r.lower()}'] for i in ids]):.1f}" for r in REGIONS)
        for rows, ids in ((ext, e_ids), (msd, m_ids))
    ]
    out += ["", f"HD95 median WT / TC / ET (mm): BraTS 2023 {hd[0]}, MSD test {hd[1]}."]

    out += [
        "",
        "Mean Dice over the three regions, by whole-tumor volume (reference):",
        "",
        "| Whole tumor | BraTS 2023 cases | BraTS 2023 mean Dice | MSD test cases | "
        "MSD test mean Dice |",
        "|---|---|---|---|---|",
    ]
    for lo, hi, label in WT_BINS:
        e, m = _bin(ext, "gt_ml_wt", lo, hi), _bin(msd, "gt_ml_wt", lo, hi)
        out.append(
            f"| {label} | {len(e)} | {cell(ext, e, 'dice_mean', ext_patient)} | "
            f"{len(m)} | {cell(msd, m, 'dice_mean', msd_patient, 1)} |"
        )

    out += [
        "",
        "Region Dice by the size of that region (reference volume):",
        "",
        "| Region size | BraTS 2023 cases | BraTS 2023 Dice | MSD test cases | MSD test Dice |",
        "|---|---|---|---|---|",
    ]
    size_rows = [(label, "gt_ml_et", "dice_et", lo, hi) for lo, hi, label in ET_BINS]
    size_rows += [
        (f"TC < {TC_SMALL_ML:g} mL", "gt_ml_tc", "dice_tc", 0.0, TC_SMALL_ML),
        (f"TC ≥ {TC_SMALL_ML:g} mL", "gt_ml_tc", "dice_tc", TC_SMALL_ML, float("inf")),
    ]
    for label, vol, key, lo, hi in size_rows:
        e, m = _bin(ext, vol, lo, hi), _bin(msd, vol, lo, hi)
        out.append(
            f"| {label}: {key[5:].upper()} Dice | {len(e)} | {cell(ext, e, key, ext_patient)} | "
            f"{len(m)} | {cell(msd, m, key, msd_patient, 1)} |"
        )

    families = {"Timepoint": {c: "second (-001)" if c.endswith("-001") else "first (-000)"
                              for c in e_ids}}  # fmt: skip
    families.update(groups or {})
    out += ["", "Mean Dice by subgroup (BraTS 2023):", "", "| Subgroup | Cases | Mean Dice |",
            "|---|---|---|"]  # fmt: skip
    for family, labels in families.items():
        for value in sorted({labels[c] for c in e_ids if c in labels}):
            sel = [c for c in e_ids if labels.get(c) == value]
            out.append(f"| {family}: {value} | {len(sel)} | "
                       f"{cell(ext, sel, 'dice_mean', ext_patient)} |")  # fmt: skip

    for name, rows in (("BraTS 2023", ext), ("MSD test", msd)):
        low = [c for c, r in rows.items() if r["dice_mean"] < 0.5]
        faint = [c for c, r in rows.items() if r["gt_ml_et"] < 1]
        missed = sum(rows[c]["pred_ml_wt"] < 0.5 * rows[c]["gt_ml_wt"] for c in low)
        out.append("")
        out.append(f"{name}: {len(low)} cases with mean Dice < 0.5; {sum(c in faint for c in low)} "
                   f"of them have < 1 mL of ET in the reference ({len(faint)} of all "
                   f"{len(rows)} cases), and in {missed} the predicted whole tumor is under half "
                   "the reference volume.")  # fmt: skip

    for name, rows in (("BraTS 2023", ext), ("MSD test", msd)):
        empty = [c for c, r in rows.items() if r["gt_ml_et"] == 0]
        clean = sum(rows[c]["pred_ml_et"] == 0 for c in empty)
        out.append("")
        out.append(
            f"{name}: {len(empty)} cases without ET in the reference; the model predicts "
            f"no ET in {clean} of them (ET Dice 1, otherwise 0)."
        )
        with_et = [c for c in rows if rows[c]["gt_ml_et"] > 0]
        if empty and with_et:
            out.append(
                f"ET Dice over the {len(with_et)} cases with ET: "
                f"{np.mean([rows[c]['dice_et'] for c in with_et]):.3f}."
            )
    return "\n".join(out) + "\n"


def plot_external(per_case: Path, path: Path, theme: str = "LIGHT") -> Path:
    """Per-case Dice against reference volume on BraTS 2023 (scores only, no images)."""
    from brats_seg import report  # matplotlib is only needed here

    rows = _read_csv(per_case)
    title = f"BraTS 2023 GLI, external (n = {len(rows)}): Dice vs tumor-region size"
    return report.plot_dice_vs_volume(rows, path, theme=getattr(report, theme), title=title)


def _rows(path: Path) -> dict[str, dict[str, float]]:
    return {r["id"]: {k: float(v) for k, v in r.items() if k != "id"} for r in _read_csv(path)}


# --- command line --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="External validation on BraTS 2023 GLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("exclude", help="write the list of cases that do not overlap MSD")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--msd-root", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--workers", type=int, default=8)

    p = sub.add_parser("convert", help="write cases in the MSD Task01 layout")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", nargs="+", required=True)

    p = sub.add_parser("evaluate", help="score the kept cases with the frozen model")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints") / DEFAULT_RUN / "best.pt")
    p.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="first N cases only (smoke test)")

    p = sub.add_parser("relabel", help="MSD test scans scored against BraTS 2023 labels")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--msd-root", type=Path, default=Path("data/raw"))
    p.add_argument("--checkpoint", type=Path,
                   default=Path("checkpoints") / DEFAULT_RUN / "best.pt")  # fmt: skip
    p.add_argument("--workers", type=int, default=8)

    p = sub.add_parser("report", help="bootstrap intervals, size bins, MSD comparison")
    p.add_argument(
        "--external",
        type=Path,
        default=Path("outputs/eval") / DEFAULT_RUN / "brats2023" / "per_case.csv",
    )
    p.add_argument(
        "--msd", type=Path, default=Path("outputs/eval") / DEFAULT_RUN / "test" / "per_case.csv"
    )
    p.add_argument("--duplicates", type=Path, default=Path("splits/msd_task01_duplicates.json"))
    p.add_argument("--out", type=Path, default=None, help="default: next to --external")
    p.add_argument("--mapping", type=Path, default=None, help="mapping xlsx: rows by cohort")
    p.add_argument("--figure", type=Path, default=None, help="Dice vs volume figure (light)")
    p.add_argument("--site-figure", type=Path, default=None, help="same figure, site theme")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252: no ≤
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.command == "exclude":
        result = build_exclusions(args.root, args.mapping, args.msd_root, workers=args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        shown = {k: v for k, v in result.items() if k not in ("excluded", "train", "val", "test")}
        print(json.dumps(shown, indent=1))
        print(f"Wrote {args.out}: {result['n_kept']} of {result['n_cases']} cases kept")
    elif args.command == "convert":
        by_id = {str(i["id"]): i for i in brats2023_datalist(args.root)}
        convert([by_id[i] for i in args.ids], args.out)
        print(f"Wrote {len(args.ids)} case(s) in the MSD layout to {args.out}")
    elif args.command == "relabel":
        print(relabel_check(args.checkpoint, args.root, args.msd_root, workers=args.workers))
    elif args.command == "evaluate":
        evaluate_external(
            args.checkpoint,
            args.root,
            args.split,
            out_dir=args.out,
            workers=args.workers,
            limit=args.limit,
        )
    else:
        msd_patient = group_patient_id(load_groups(args.duplicates))
        groups = None
        if args.mapping:
            table = read_mapping(args.mapping)
            groups = {
                "Cohort": {c: str(v["cohort"]) for c, v in table.items()},
                "First BraTS edition": {c: str(v["first_edition"]) for c, v in table.items()},
            }
        text = external_report(_rows(args.external), _rows(args.msd), msd_patient, groups=groups)
        out = args.out or args.external.parent / "report.md"
        out.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        print(f"Wrote {out}")
        for path, theme in ((args.figure, "LIGHT"), (args.site_figure, "DARK")):
            if path is not None:
                print(f"Wrote {plot_external(args.external, path, theme)}")


if __name__ == "__main__":
    main()
