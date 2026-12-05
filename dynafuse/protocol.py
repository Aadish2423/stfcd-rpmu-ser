"""Leak-resistant dataset indexing and nested actor-disjoint folds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


RAVDESS_FINE_TO_INDEX = {
    "01": 0,  # neutral
    "02": 1,  # calm
    "03": 2,  # happy
    "04": 3,  # sad
    "05": 4,  # angry
    "06": 5,  # fearful
    "07": 6,  # disgust
    "08": 7,  # surprised
}
FINE_TO_COARSE = np.asarray((0, 0, 1, 2, 3, 2, 3, 1), dtype=np.int64)


@dataclass(frozen=True)
class Record:
    path: Path
    fine: int
    coarse: int
    speaker: int


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def index_ravdess(root: str | Path) -> list[Record]:
    """Index speech-only RAVDESS and reject duplicate resolved paths."""
    root = Path(root)
    records: list[Record] = []
    seen: set[Path] = set()
    for path in sorted(root.rglob("*.wav")):
        fields = path.stem.split("-")
        if len(fields) != 7 or fields[0] != "03" or fields[1] != "01":
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        emotion = RAVDESS_FINE_TO_INDEX.get(fields[2])
        if emotion is None:
            continue
        speaker = int(fields[6]) - 1
        records.append(Record(resolved, emotion, int(FINE_TO_COARSE[emotion]), speaker))
        seen.add(resolved)
    if not records:
        raise FileNotFoundError(f"No RAVDESS speech files found under {root}")
    return records


def nested_actor_folds(
    records: list[Record],
    outer_splits: int = 6,
    inner_splits: int = 5,
    seed: int = 42,
) -> list[Fold]:
    """Build outer test and inner validation folds, both actor-disjoint.

    Hyperparameters, early stopping, calibration, and ensemble weights may use
    only `validation`.  `test` is evaluated once after all choices are frozen.
    """
    labels = np.asarray([record.fine for record in records])
    speakers = np.asarray([record.speaker for record in records])
    indices = np.arange(len(records))
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    folds: list[Fold] = []
    for fold_id, (development, test) in enumerate(outer.split(indices, labels, speakers)):
        inner = StratifiedGroupKFold(
            n_splits=inner_splits, shuffle=True, random_state=seed + fold_id + 1
        )
        inner_train, inner_validation = next(
            inner.split(development, labels[development], speakers[development])
        )
        train = development[inner_train]
        validation = development[inner_validation]
        fold = Fold(train=train, validation=validation, test=test)
        _assert_disjoint(fold, speakers)
        folds.append(fold)
    return folds


def _assert_disjoint(fold: Fold, speakers: np.ndarray) -> None:
    train_speakers = set(speakers[fold.train].tolist())
    validation_speakers = set(speakers[fold.validation].tolist())
    test_speakers = set(speakers[fold.test].tolist())
    if train_speakers & validation_speakers:
        raise AssertionError("Speaker leakage between train and validation")
    if train_speakers & test_speakers:
        raise AssertionError("Speaker leakage between train and test")
    if validation_speakers & test_speakers:
        raise AssertionError("Speaker leakage between validation and test")


def fold_summary(fold: Fold, records: list[Record]) -> dict[str, object]:
    def describe(indices: np.ndarray) -> dict[str, object]:
        return {
            "utterances": int(len(indices)),
            "speakers": sorted({records[i].speaker + 1 for i in indices}),
            "class_counts": np.bincount(
                [records[i].fine for i in indices], minlength=8
            ).tolist(),
        }
    return {
        "train": describe(fold.train),
        "validation": describe(fold.validation),
        "test": describe(fold.test),
    }
