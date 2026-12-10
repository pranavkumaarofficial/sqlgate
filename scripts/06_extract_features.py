"""Build the feature table, one row per question (Step 4).

    python scripts/06_extract_features.py                 # run full_v2 (default)

Reads   data/generations/<run>/candidates.jsonl, data/executions/<run>/executions.jsonl, data/splits/folds.csv
Writes  data/features/<run>/
          features.csv         question_id, db_id, fold + every feature (no labels)
          feature_groups.json  group name -> feature columns (for the ablation, Experiment 2)
          summary.txt          the report printed at the end

The report ends with a leakage check: each feature's ROC-AUC alone against the label, over all
questions. It is there to catch a feature that is suspiciously good (> 0.95 would mean it leaks the
answer). It must not be used to choose features: that would tune on the test folds.
"""

from __future__ import annotations

import argparse
import io
import json
import sys

import pandas as pd

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.data.splits import load_folds
from sqlgate.execution.runner import read_executions
from sqlgate.features.build import ID_COLUMNS, build_feature_table, feature_groups
from sqlgate.generation.generator import read_generations

LEAK_AUC = 0.95


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds = BirdDataset.from_config(cfg)
    gens = read_generations(cfg["paths"]["generations"] / args.run / "candidates.jsonl")
    exec_dir = cfg["paths"]["executions"] / args.run
    execs = read_executions(exec_dir / "executions.jsonl")
    missing = set(gens) - set(execs)
    if missing:
        sys.exit(f"{len(missing)} questions have no execution record: run scripts/05_execute_and_label.py first")
    folds = load_folds(cfg["paths"]["splits"] / "folds.csv")

    df = build_feature_table({q.question_id: q for q in ds.questions()}, gens, execs, folds,
                             tie_break=cfg["selection"]["tie_break"])
    groups = feature_groups(list(df.columns))
    out_dir = cfg["paths"]["features"] / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "features.csv", index=False)
    (out_dir / "feature_groups.json").write_text(json.dumps(groups, indent=2))

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    feats = [c for c in df.columns if c not in ID_COLUMNS]
    p(f"Run {args.run}: {len(df)} questions x {len(feats)} features -> {out_dir / 'features.csv'}")
    for g, cols in groups.items():
        p(f"  {g:12s} {len(cols):3d}  {', '.join(cols)}")
    n_nan = int(df[feats].isna().sum().sum())
    constant = [c for c in feats if df[c].nunique() <= 1]
    p(f"\nMissing values: {n_nan}   Constant columns: {constant or 'none'}")

    # Consistency with Step 3: the re-selected served answer must match selection.csv.
    sel_path = exec_dir / "selection.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path).set_index("question_id")
        diff = (df.set_index("question_id")["agree_top"] != sel["agreement"]).sum()
        p(f"Agreement matches selection.csv: {'yes' if diff == 0 else f'NO ({diff} questions differ)'}")

    labels_path = exec_dir / "labels.csv"
    if labels_path.exists():
        from sklearn.metrics import roc_auc_score

        y = pd.read_csv(labels_path).set_index("question_id").loc[df["question_id"], "label"].to_numpy()
        aucs = {c: roc_auc_score(y, df[c]) for c in feats if df[c].nunique() > 1}
        strength = sorted(aucs, key=lambda c: abs(aucs[c] - 0.5), reverse=True)
        p(f"\nLeakage check (single-feature ROC-AUC on all questions; not for feature selection). "
          f"Positive rate {y.mean():.1%}.")
        for c in strength[:12]:
            p(f"  {c:28s} {aucs[c]:.3f}")
        leaks = [c for c in aucs if max(aucs[c], 1 - aucs[c]) > LEAK_AUC]
        p(f"Features above {LEAK_AUC}: {leaks or 'none'}")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
