"""Assign every question to a leave-one-database-out fold and save the table.

Output: data/splits/folds.csv with columns question_id, db_id, fold (0-10).

    python scripts/03_make_folds.py
"""

from __future__ import annotations

import argparse
import collections

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.data.splits import make_folds, save_folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = BirdDataset.from_config(cfg).questions(cfg["data"]["max_questions"])
    folds = make_folds(questions)
    out = cfg["paths"]["splits"] / "folds.csv"
    save_folds(questions, folds, out)

    per_fold = collections.defaultdict(collections.Counter)
    db_of_fold = {}
    for q in questions:
        k = folds[q.question_id]
        db_of_fold[k] = q.db_id
        per_fold[k][q.difficulty] += 1

    total = len(questions)
    print(f"{'fold':>4}  {'test database':<26}{'test':>6}{'train':>7}   simple/moderate/challenging")
    for k in sorted(per_fold):
        c = per_fold[k]
        n = sum(c.values())
        print(f"{k:>4}  {db_of_fold[k]:<26}{n:>6}{total - n:>7}   {c['simple']}/{c['moderate']}/{c['challenging']}")
    print(f"\nSaved {total} rows to {out}")


if __name__ == "__main__":
    main()
