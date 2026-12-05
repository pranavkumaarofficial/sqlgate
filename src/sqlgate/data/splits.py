"""Leave-one-database-out folds.

BIRD dev has 11 databases, so we make 11 folds: fold k tests on database k and trains on the other 10.
The classifier is therefore always scored on a database it has never seen, which is the setting of
Experiment 3. Every experiment uses the same folds, so their numbers are comparable.

Fold numbers follow the alphabetical order of database names, so they never change between runs.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from sqlgate.data.bird import Question


def make_folds(questions: Iterable[Question]) -> dict[int, int]:
    """question_id -> fold number (0-10), one fold per database, databases in alphabetical order."""
    questions = list(questions)
    fold_of_db = {db: k for k, db in enumerate(sorted({q.db_id for q in questions}))}
    return {q.question_id: fold_of_db[q.db_id] for q in questions}


def save_folds(questions: Iterable[Question], folds: dict[int, int], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "db_id", "fold"])
        for q in sorted(questions, key=lambda q: q.question_id):
            w.writerow([q.question_id, q.db_id, folds[q.question_id]])


def load_folds(path: Path) -> dict[int, int]:
    """question_id -> fold number, as saved by save_folds."""
    with open(path, encoding="utf-8") as f:
        return {int(r["question_id"]): int(r["fold"]) for r in csv.DictReader(f)}


def leave_one_database_out(db_ids: Sequence[str]) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """For rows labelled with their database, yield (test_db, train_indices, test_indices) per fold.

    `db_ids[i]` is the database of row i (e.g. the db_id column of the feature table).
    Folds come out in alphabetical order of database, matching make_folds().
    """
    db_ids = np.asarray(db_ids)
    for db in sorted(set(db_ids.tolist())):
        test = np.flatnonzero(db_ids == db)
        train = np.flatnonzero(db_ids != db)
        yield db, train, test
