"""Build the per-candidate feature table, one row per sampled query with a result (Step 7b).

    python scripts/06b_candidate_features.py              # run full_v2 (default)

Reads   data/generations/<run>/candidates.jsonl, data/executions/<run>/executions.jsonl,
        data/splits/folds.csv, data/reference/gold_results.jsonl (labels only)
Writes  data/features/<run>/
          candidate_features.csv   question_id, db_id, fold, candidate + every feature (no labels)
          candidate_labels.csv     question_id, candidate, label (1 = this query's result matches gold)
          candidate_summary.txt    the report printed at the end

Labels are written to their own file, as in Step 3, so feature code never reads them.
"""

from __future__ import annotations

import argparse
import io
import sys

import pandas as pd

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.data.splits import load_folds
from sqlgate.execution.runner import read_executions
from sqlgate.features.build import feature_groups
from sqlgate.features.candidate import CANDIDATE_ID_COLUMNS, build_candidate_table
from sqlgate.generation.generator import read_generations
from sqlgate.labeling.labeler import label_hash, load_reference_results

LEAK_AUC = 0.95


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = BirdDataset.from_config(cfg)
    gens = read_generations(cfg["paths"]["generations"] / args.run / "candidates.jsonl")
    execs = read_executions(cfg["paths"]["executions"] / args.run / "executions.jsonl")
    missing = set(gens) - set(execs)
    if missing:
        sys.exit(f"{len(missing)} questions have no execution record: run scripts/05_execute_and_label.py first")
    folds = load_folds(cfg["paths"]["splits"] / "folds.csv")

    df = build_candidate_table({q.question_id: q for q in ds.questions()}, gens, execs, folds,
                               tie_break=cfg["selection"]["tie_break"])
    feats = [c for c in df.columns if c not in CANDIDATE_ID_COLUMNS]
    groups = feature_groups(feats)

    refs = load_reference_results(cfg["paths"]["reference"] / "gold_results.jsonl")
    labels = pd.DataFrame({
        "question_id": df["question_id"],
        "candidate": df["candidate"],
        "label": [label_hash(execs[q]["candidates"][c]["result_hash"], refs[q])
                  for q, c in zip(df["question_id"], df["candidate"])],
    })

    out_dir = cfg["paths"]["features"] / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "candidate_features.csv", index=False)
    labels.to_csv(out_dir / "candidate_labels.csv", index=False)

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    n_q = df["question_id"].nunique()
    p(f"Run {args.run}: {len(df)} candidates from {n_q} questions x {len(feats)} features "
      f"-> {out_dir / 'candidate_features.csv'}")
    p(f"Questions with no candidate that ran: {len(gens) - n_q} (never served)")
    for g, cols in groups.items():
        p(f"  {g:12s} {len(cols):3d}")
    p(f"Missing values: {int(df[feats].isna().sum().sum())}")

    y = labels["label"].to_numpy(dtype=int)
    per_q = labels.groupby("question_id")["label"].max()
    p(f"\nCandidates correct: {int(y.sum())} / {len(y)}. Questions with at least one correct candidate: "
      f"{int(per_q.sum())} / {len(gens)} ({per_q.sum() / len(gens):.1%}, the ceiling for any selection)")

    if len(set(y)) == 2:  # a small run (e.g. a repair round) can have only one class
        from sklearn.metrics import roc_auc_score

        aucs = {c: roc_auc_score(y, df[c]) for c in feats if df[c].nunique() > 1}
        strength = sorted(aucs, key=lambda c: abs(aucs[c] - 0.5), reverse=True)
        p("\nLeakage check (single-feature ROC-AUC over all candidates; not for feature selection):")
        for c in strength[:10]:
            p(f"  {c:28s} {aucs[c]:.3f}")
        leaks = [c for c in aucs if max(aucs[c], 1 - aucs[c]) > LEAK_AUC]
        p(f"Features above {LEAK_AUC}: {leaks or 'none'}")

    report = out.getvalue()
    (out_dir / "candidate_summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
