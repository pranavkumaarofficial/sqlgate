"""Re-check repaired answers with the gate and compare serving with and without repair (Step 7).

    python scripts/07d_recheck_repairs.py --run repair_r1             # after 05 and 06 on the repair run

Reads   results/gate/<source>/decisions.csv          first-pass decisions (Step 6, per fold)
        data/features/<source>/features.csv + data/executions/<source>/labels.csv   gate training data
        data/features/<run>/features.csv + data/executions/<run>/labels.csv         the repaired answers
Writes  results/repair/<run>/
          decisions.csv   per repaired question: label of the repaired answer, P(correct), threshold,
                          decision (serve = accepted; repair = still not trusted, input to a next round)
          summary.txt     the report

The repaired answer is re-checked by the same gate as in Step 6: for each test database, the model,
calibration and threshold come from the other 10 databases' first-pass answers. It is the
"re-sample around the repair" option (CLAUDE.md §8): each repair is 5 samples + 1 greedy query, so
all features exist. The gate was trained on first-pass answers; how well it judges repaired ones
is measured here (served error among accepted repairs), not assumed.
"""

from __future__ import annotations

import argparse
import io
import json
import sys

import numpy as np
import pandas as pd

from sqlgate.config import load_config
from sqlgate.data.splits import leave_one_database_out
from sqlgate.features.build import ID_COLUMNS
from sqlgate.models.classifiers import CLASSIFIERS
from sqlgate.models.train import fit_gate


def policy_row(name: str, served_label: pd.Series, n_total: int) -> dict:
    n = len(served_label)
    return {"policy": name, "served": n, "coverage": n / n_total,
            "served_error": float(1 - served_label.mean()) if n else float("nan"),
            "correct": int(served_label.sum()), "accuracy_all": served_label.sum() / n_total}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="repair_r1", help="the repair run (generation run name)")
    parser.add_argument("--source", default="full_v2", help="first-pass run: gate training data and decisions")
    parser.add_argument("--decisions", default=None, help="default: results/gate/<source>/decisions.csv")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths, g = cfg["paths"], cfg["gate"]
    first = pd.read_csv(args.decisions or paths["results"] / "gate" / args.source / "decisions.csv")
    train = pd.read_csv(paths["features"] / args.source / "features.csv").merge(
        pd.read_csv(paths["executions"] / args.source / "labels.csv")[["question_id", "label"]], on="question_id")
    feature_cols = [c for c in train.columns if c not in ID_COLUMNS + ["label"]]
    rep = pd.read_csv(paths["features"] / args.run / "features.csv").merge(
        pd.read_csv(paths["executions"] / args.run / "labels.csv")[["question_id", "label", "any_label"]],
        on="question_id", validate="one_to_one")
    missing = set(feature_cols) - set(rep.columns)
    if missing:
        sys.exit(f"repair features lack {sorted(missing)}")
    sent = set(first.loc[first.decision == "repair", "question_id"])
    rep = rep[rep.question_id.isin(sent)].reset_index(drop=True)
    if rep.empty:
        sys.exit("no repaired question was sent to repair by the first-pass decisions")

    # Gate per fold: same procedure and data as Step 6 (deterministic), threshold from decisions.csv.
    thr = first.groupby("db_id")["threshold"].first()
    rep["p_cal"], rep["threshold"] = np.nan, rep["db_id"].map(thr)
    candidates = list(cfg.get("classifiers", CLASSIFIERS))
    for db, tr, _ in leave_one_database_out(train["db_id"].to_numpy()):
        mask = rep.db_id == db
        if not mask.any():
            continue
        fit = fit_gate(g.get("model", "auto"), train.loc[tr, feature_cols], train.loc[tr, "label"].to_numpy(),
                       train.loc[tr, "db_id"].to_numpy(), cfg["seed"], cfg.get("calibration", "platt"),
                       args.n_jobs, candidates=candidates)
        rep.loc[mask, "p_cal"] = fit.predict(rep.loc[mask, feature_cols])[1]
        print(f"  {db}: {int(mask.sum())} repaired questions scored", flush=True)
    rep["accepted"] = rep.p_cal >= rep.threshold
    rep["decision"] = np.where(rep.accepted, "serve", "repair")

    out_dir = paths["results"] / "repair" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    rep[ID_COLUMNS + ["label", "any_label", "p_cal", "threshold", "decision"]].to_csv(out_dir / "decisions.csv",
                                                                                    index=False)

    # Outcomes over all first-pass questions.
    n = len(first)
    before = first.set_index("question_id")["label"]
    r = rep.set_index("question_id")
    first_served = first.loc[first.decision == "serve", "label"]
    policies = pd.DataFrame([
        policy_row("serve everything (no gate)", first["label"], n),
        policy_row("gate, no repair", first_served, n),
        policy_row("gate + repair, re-checked by the gate", pd.concat([first_served, r.loc[r.accepted, "label"]]), n),
        policy_row("gate + repair, repaired answers always served",
                   pd.concat([first_served, r.loc[r.has_served == 1, "label"]]), n),
    ])
    policies.to_csv(out_dir / "policies.csv", index=False)

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f"Repair run {args.run}: {len(rep)} of {len(sent)} questions sent to repair have a repaired answer "
      f"(first pass: {args.source}, {n} questions)\n")
    p(f"  {'policy':46s} {'served':>6s} {'coverage':>8s} {'error':>6s} {'correct':>7s} {'of all':>6s}")
    for _, x in policies.iterrows():
        p(f"  {x.policy:46s} {x.served:6d} {x.coverage:8.1%} {x.served_error:6.1%} {x.correct:7d} {x.accuracy_all:6.1%}")

    b = before.loc[r.index]
    p(f"\nRepair effect on the {len(r)} repaired questions (served answer before -> after):")
    p(f"  accuracy {b.mean():.1%} -> {r.label.mean():.1%};  any of 5 correct {first.set_index('question_id').loc[r.index, 'any_label'].mean():.1%} -> {r.any_label.mean():.1%}")
    p(f"  wrong -> right {int(((b == 0) & (r.label == 1)).sum()):4d}   right -> wrong {int(((b == 1) & (r.label == 0)).sum()):4d}   "
      f"right -> right {int(((b == 1) & (r.label == 1)).sum()):4d}   wrong -> wrong {int(((b == 0) & (r.label == 0)).sum()):4d}")
    acc = r[r.accepted]
    p(f"\nAccepted by the gate: {len(acc)} ({len(acc) / len(r):.0%} of repaired); error among them "
      f"{1 - acc.label.mean() if len(acc) else float('nan'):.1%} (target {g['target_risk']:.0%})")
    p(f"Still not trusted (input to a next round): {int((~r.accepted).sum())}")

    meta_path = paths["generations"] / args.run / "batches.jsonl"
    if meta_path.exists():
        b_ = [json.loads(l) for l in meta_path.read_text().splitlines() if l.strip()]
        secs, qs = sum(x["seconds"] for x in b_), sum(x["questions"] for x in b_)
        p(f"Generation time: {secs / 60:.1f} GPU min for {qs} questions ({secs / max(qs, 1):.2f} s per question)")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
