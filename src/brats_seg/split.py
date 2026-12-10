"""Fixed, seeded, patient-level train/val/test split, saved as JSON (case IDs only).

Usage::

    # MSD Task01 repeats patients under different case IDs: group them first
    uv run --no-sync python -m brats_seg.duplicates --out splits/msd_task01_duplicates.json
    uv run --no-sync python -m brats_seg.split --source msd --root data/raw \\
        --duplicates splits/msd_task01_duplicates.json --out splits/msd_task01_patients.json

``splits/msd_task01.json`` is the earlier split by case ID, kept to reproduce the first
results. It leaks duplicated patients across subsets; use ``msd_task01_patients.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path

from brats_seg.duplicates import group_patient_id, load_groups
from brats_seg.sources import Datalist, get_source

SUBSETS: tuple[str, ...] = ("train", "val", "test")


def make_split(
    case_ids: Iterable[str],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    patient_id: Callable[[str], str] = lambda case_id: case_id,
) -> dict[str, object]:
    """Shuffle patients with ``seed`` and cut them into train/val/test.

    All cases of one patient land in the same subset. Patients are taken in shuffled order
    into test, then val, until each holds its fraction of the *cases*, so subset sizes stay
    close to the fractions when patients have several cases (at most one patient over). The
    result only depends on the set of case IDs and the seed, not on their input order.
    """
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be below 1")

    by_patient: dict[str, list[str]] = {}
    for case_id in sorted(set(case_ids)):
        by_patient.setdefault(patient_id(case_id), []).append(case_id)
    patients = sorted(by_patient)
    random.Random(seed).shuffle(patients)

    n_cases = sum(len(cases) for cases in by_patient.values())
    targets = {"test": round(n_cases * test_fraction), "val": round(n_cases * val_fraction)}
    groups: dict[str, list[str]] = {s: [] for s in SUBSETS}
    counts = dict.fromkeys(SUBSETS, 0)
    for patient in patients:
        subset = next((s for s in ("test", "val") if counts[s] < targets[s]), "train")
        groups[subset].append(patient)
        counts[subset] += len(by_patient[patient])
    split: dict[str, object] = {"seed": seed}
    for subset in SUBSETS:
        split[subset] = sorted(c for p in groups[subset] for c in by_patient[p])
    return split


def save_split(split: dict[str, object], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8", newline="\n")


def load_split(path: Path) -> dict[str, object]:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [s for s in SUBSETS if s not in split]
    if missing:
        raise ValueError(f"{path} has no {missing} subset(s)")
    return split


def apply_split(datalist: Datalist, split: dict[str, object]) -> dict[str, Datalist]:
    """Select the datalist entries of each subset; fail if the split names unknown cases."""
    by_id = {str(item["id"]): item for item in datalist}
    result = {}
    for subset in SUBSETS:
        ids = list(split[subset])  # type: ignore[call-overload]
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise KeyError(f"{len(unknown)} {subset} case(s) not found on disk, e.g. {unknown[0]}")
        result[subset] = [by_id[i] for i in ids]
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a fixed train/val/test split as JSON.")
    parser.add_argument("--source", default="msd")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("splits/msd_task01.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument(
        "--duplicates", type=Path, default=None, help="groups from brats_seg.duplicates"
    )
    args = parser.parse_args(argv)

    source = get_source(args.source)
    datalist = source.build_datalist(args.root)
    patient_id = source.patient_id
    if args.duplicates:
        same_patient = group_patient_id(load_groups(args.duplicates))
        patient_id = lambda case_id: same_patient(source.patient_id(case_id))  # noqa: E731
    split = make_split(
        (str(item["id"]) for item in datalist),
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        patient_id=patient_id,
    )
    split = {"source": source.name, **split}
    if args.duplicates:
        split["duplicates"] = Path(args.duplicates).as_posix()
    save_split(split, args.out)
    sizes = ", ".join(f"{s} {len(split[s])}" for s in SUBSETS)  # type: ignore[arg-type]
    print(f"Wrote {args.out}: {sizes}")


if __name__ == "__main__":
    main()
