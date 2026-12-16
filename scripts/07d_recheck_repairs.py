"""Re-check repaired answers with the gate and compare serving with and without repair (Step 7).

    python scripts/07d_recheck_repairs.py --run repair_r1                     # after 05 and 06 on the repair run
    python scripts/07d_recheck_repairs.py --run repair_r1 --design candidate  # after 05 and 06b (Step 7b gate)

Reads   results/gate/<source>/decisions.csv          first-pass decisions (Step 6, per fold)
        data/features/<source>/features.csv + data/executions/<source>/labels.csv   gate training data
        data/features/<run>/features.csv + data/executions/<run>/labels.csv         the repaired answers
        With --design candidate: results/candidate_selection/<source>/decisions.csv (07e) and the
        candidate_features.csv / candidate_labels.csv of both runs (06b) instead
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
from sqlgate.decision.candidate import pick_best
from sqlgate.features.build import ID_COLUMNS
from sqlgate.features.candidate import CANDIDATE_ID_COLUMNS
from sqlgate.models.classifiers import CLASSIFIERS
from sqlgate.models.train import fit_gate


def policy_row(name: str, served_label: pd.Series, n_total: int) -> dict:
    n = len(served_label)
    return {"policy": name, "served": n, "coverage": n / n_total,
            "served_error": float(1 - served_label.mean()) if n else float("nan"),
            "correct": int(served_label.sum()), "accuracy_all": served_label.sum() / n_total}


def score_questions(cfg, args, sent: set, run_labels: pd.DataFrame) -> pd.DataFrame:
    """Majority-vote design (Step 6 gate): one row per repaired question, P(correct) of its majority answer.
    Each fold's gate is refitted exactly as in Step 6 (deterministic)."""
    paths, g = cfg["paths"], cfg["gate"]
    train = pd.read_csv(paths["features"] / args.source / "features.csv").merge(
        pd.read_csv(paths["executions"] / args.source / "labels.csv")[["question_id", "label"]], on="question_id")
    feature_cols = [c for c in train.columns if c not in ID_COLUMNS + ["label"]]
    rep = pd.read_csv(paths["features"] / args.run / "features.csv").merge(run_labels, on="question_id",
                                                                          validate="one_to_one")
    missing = set(feature_cols) - set(rep.columns)
    if missing:
        sys.exit(f"repair features lack {sorted(missing)}")
    rep = rep[rep.question_id.isin(sent)].reset_index(drop=True)
    if rep.empty:
        sys.exit("no repaired question was sent to repair by the first-pass decisions")
    rep["p_cal"] = np.nan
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
    return rep


def score_candidates(cfg, args, first: pd.DataFrame, sent: set, run_labels: pd.DataFrame) -> pd.DataFrame:
    """Per-candidate design (Step 7b gate): score every repaired candidate, keep each question's best.
    Each fold's model is refitted on the other 10 databases' first-pass candidates, as in 07e; the
    model is the one named in the first-pass decisions. Questions whose repair produced no runnable
    candidate get no row (nothing to serve)."""
    paths = cfg["paths"]
    model = first["model"].iloc[0]

    def load(run):
        d = pd.read_csv(paths["features"] / run / "candidate_features.csv")
        return d.merge(pd.read_csv(paths["features"] / run / "candidate_labels.csv"),
                       on=["question_id", "candidate"], validate="one_to_one")

    train, rep_c = load(args.source), load(args.run)
    rep_c = rep_c[rep_c.question_id.isin(sent)].reset_index(drop=True)
    out_cols = ["question_id", "db_id", "fold", "candidate", "label", "p_cal", "any_label", "has_served"]
    if rep_c.empty:
        print("No repaired candidate ran: nothing to re-check, every repaired question stays unserved", flush=True)
        return pd.DataFrame(columns=out_cols)
    feature_cols = [c for c in train.columns if c not in CANDIDATE_ID_COLUMNS + ["label"]]
    missing = set(feature_cols) - set(rep_c.columns)
    if missing:
        sys.exit(f"repair candidate features lack {sorted(missing)}: run 06b_candidate_features.py --run {args.run}")
    rep_c["p_cal"] = np.nan
    for db, tr, _ in leave_one_database_out(train["db_id"].to_numpy()):
        mask = rep_c.db_id == db
        if not mask.any():
            continue
        fit = fit_gate(model, train.loc[tr, feature_cols], train.loc[tr, "label"].to_numpy(),
                       train.loc[tr, "db_id"].to_numpy(), cfg["seed"], cfg.get("calibration", "platt"), args.n_jobs)
        rep_c.loc[mask, "p_cal"] = fit.predict(rep_c.loc[mask, feature_cols])[1]
        print(f"  {db}: {rep_c.loc[mask, 'question_id'].nunique()} repaired questions scored ({model})", flush=True)
    best = rep_c.iloc[pick_best(rep_c["question_id"].to_numpy(), rep_c["p_cal"].to_numpy())]
    rep = best[["question_id", "db_id", "fold", "candidate", "label", "p_cal"]].merge(
        run_labels[["question_id", "any_label"]], on="question_id", validate="one_to_one")
    rep["has_served"] = 1
    return rep.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="repair_r1", help="the repair run (generation run name)")
    parser.add_argument("--source", default="full_v2", help="first-pass run: gate training data and decisions")
    parser.add_argument("--design", choices=["question", "candidate"], default="question",
                        help="question: majority-vote gate (Step 6); candidate: per-candidate gate (Step 7b)")
    parser.add_argument("--decisions", default=None,
                        help="default: results/gate/<source>/decisions.csv (question) or "
                             "results/candidate_selection/<source>/decisions.csv (candidate)")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths, g = cfg["paths"], cfg["gate"]
    default_dec = (paths["results"] / "candidate_selection" / args.source if args.design == "candidate"
                   else paths["results"] / "gate" / args.source) / "decisions.csv"
    first = pd.read_csv(args.decisions or default_dec)
    sent = set(first.loc[first.decision == "repair", "question_id"])
    run_labels = pd.read_csv(paths["executions"] / args.run / "labels.csv")[["question_id", "label", "any_label"]]
    if args.design == "candidate":
        rep = score_candidates(cfg, args, first, sent, run_labels)
    else:
        rep = score_questions(cfg, args, sent, run_labels)
    rep["threshold"] = rep["db_id"].map(first.groupby("db_id")["threshold"].first())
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
    r["label"] = r["label"].astype(int)
    r["accepted"] = r["accepted"].astype(bool)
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
    p(f"\nAccepted by the gate: {len(acc)} ({len(acc) / max(len(r), 1):.0%} of repaired); error among them "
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
