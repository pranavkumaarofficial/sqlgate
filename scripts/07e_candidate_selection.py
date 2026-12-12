"""Score every candidate with a classifier, serve the best one or abstain (Step 7b).

    python scripts/07e_candidate_selection.py                          # LR and RF, Platt
    python scripts/07e_candidate_selection.py --models random_forest

The question-level gate (Steps 5-6) scores only the majority-vote answer. Here the classifier gives
P(correct) for each sampled query; the question's served query is the one with the highest P, and it
is served if that P clears the fold's threshold, else the question goes to repair / abstain.

Same protocol as Step 5, per leave-one-database-out fold, using the 10 training databases only:
  1. tune, get out-of-fold candidate scores and calibrate (models/train.fit_gate; rows = candidates,
     grouped by database, so all candidates of a question stay on the same side);
  2. pick the best candidate per training question from those out-of-fold scores, and choose the
     serving threshold whose served error over training questions is <= gate.target_risk;
  3. score the test database's candidates once and pick / serve the same way.

Reads   data/features/<run>/candidate_features.csv, candidate_labels.csv (Step 7b),
        data/executions/<run>/labels.csv (majority / greedy / any-of-5 labels, for comparison),
        results/classifiers/<run>/platt/predictions.csv if present (the question-level gate)
Writes  results/candidate_selection/<run>/
          predictions.csv   per model and candidate: label, P(correct)
          questions.csv     per model and question: chosen candidate, its P and label, threshold, served
          metrics.csv       per model: selection accuracy, coverage and served error at the target
          summary.txt       the report printed at the end
"""

from __future__ import annotations

import argparse
import io
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sqlgate.config import load_config
from sqlgate.data.splits import leave_one_database_out
from sqlgate.features.candidate import CANDIDATE_ID_COLUMNS
from sqlgate.models.evaluate import aurc, threshold_for_risk
from sqlgate.models.train import fit_gate


def pick_best(q_ids: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Row positions of the highest-P candidate per question (first row on ties)."""
    d = pd.DataFrame({"q": q_ids, "p": p, "pos": np.arange(len(p))})
    return d.sort_values(["q", "p", "pos"], ascending=[True, False, True]).groupby("q")["pos"].first().to_numpy()


def run_model(name, X, y, q_ids, db_ids, cand, seed, calibration, target_risk):
    cand_out, q_out = [], []
    for db, tr, te in leave_one_database_out(db_ids):
        gate = fit_gate(name, X.iloc[tr], y[tr], db_ids[tr], seed, calibration)
        # threshold from the training questions' out-of-fold scores, at question level
        best_tr = pick_best(q_ids[tr], gate.oof_cal)
        thr = threshold_for_risk(y[tr][best_tr], gate.oof_cal[best_tr], target_risk)
        _, p_te = gate.predict(X.iloc[te])
        cand_out.append(pd.DataFrame({"question_id": q_ids[te], "candidate": cand[te], "db_id": db,
                                      "label": y[te], "p_cal": p_te}))
        best = pick_best(q_ids[te], p_te)
        q_out.append(pd.DataFrame({"question_id": q_ids[te][best], "db_id": db, "candidate": cand[te][best],
                                   "p_cal": p_te[best], "label": y[te][best], "threshold": thr}))
    cands = pd.concat(cand_out, ignore_index=True)
    qs = pd.concat(q_out, ignore_index=True)
    qs["served"] = (qs["p_cal"] >= qs["threshold"]).astype(int)
    return cands, qs


def serve_stats(served: np.ndarray, label: np.ndarray, n_total: int) -> tuple[float, float]:
    n = int(served.sum())
    return n / n_total, (float(1 - label[served == 1].mean()) if n else float("nan"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--models", nargs="+", default=["logistic_regression", "random_forest"])
    parser.add_argument("--calibration", default="platt", choices=["platt", "isotonic"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed, target = cfg["seed"], cfg["gate"]["target_risk"]
    feat_dir = cfg["paths"]["features"] / args.run
    df = pd.read_csv(feat_dir / "candidate_features.csv")
    lab = pd.read_csv(feat_dir / "candidate_labels.csv")
    df = df.merge(lab, on=["question_id", "candidate"], validate="one_to_one")
    X = df.drop(columns=CANDIDATE_ID_COLUMNS + ["label"])
    y = df["label"].to_numpy()
    q_ids, db_ids, cand = df["question_id"].to_numpy(), df["db_id"].to_numpy(), df["candidate"].to_numpy()

    q_labels = pd.read_csv(cfg["paths"]["executions"] / args.run / "labels.csv").set_index("question_id")
    n_total = len(q_labels)

    out_dir = cfg["paths"]["results"] / "candidate_selection" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    all_c, all_q, rows = [], [], []
    for name in args.models:
        t0 = time.time()
        cands, qs = run_model(name, X, y, q_ids, db_ids, cand, seed, args.calibration, target)
        cands["model"], qs["model"] = name, name
        all_c.append(cands)
        all_q.append(qs)
        # questions with no runnable candidate count as wrong and are never served
        cov, risk = serve_stats(qs["served"].to_numpy(), qs["label"].to_numpy(), n_total)
        p_full = q_labels.index.map(qs.set_index("question_id")["p_cal"]).to_numpy(dtype=float)
        y_full = q_labels.index.map(qs.set_index("question_id")["label"]).to_numpy(dtype=float)
        p_full, y_full = np.nan_to_num(p_full, nan=-1.0), np.nan_to_num(y_full, nan=0.0)
        rows.append({
            "model": name,
            "candidate_roc_auc": roc_auc_score(cands["label"], cands["p_cal"]),
            "selection_accuracy": qs["label"].sum() / n_total,
            "question_roc_auc": roc_auc_score(y_full, p_full),
            "aurc": aurc(y_full, p_full),
            "coverage": cov,
            "served_error": risk,
            "seconds": round(time.time() - t0, 1),
        })
    pd.concat(all_c).to_csv(out_dir / "predictions.csv", index=False)
    pd.concat(all_q).to_csv(out_dir / "questions.csv", index=False)
    m = pd.DataFrame(rows)
    m.to_csv(out_dir / "metrics.csv", index=False)

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f"Run {args.run}: {len(df)} candidates, {n_total} questions, target served error {target:.0%}, "
      f"{args.calibration} calibration. All numbers are on unseen databases (leave-one-database-out).\n")
    p("Which answer is chosen (accuracy over all questions):")
    p(f"  greedy query                    {q_labels['greedy_label'].mean():.1%}")
    p(f"  majority vote (baseline)        {q_labels['label'].mean():.1%}")
    for r in rows:
        p(f"  classifier picks: {r['model']:13s} {r['selection_accuracy']:.1%}")
    p(f"  oracle (any of 5 correct)       {q_labels['any_label'].mean():.1%}")

    p(f"\nServing at <= {target:.0%} error (threshold chosen on training databases):")
    p(f"  {'setup':48s} {'coverage':>9s} {'served err':>10s} {'AUC':>6s} {'AURC':>6s}")
    qpred = cfg["paths"]["results"] / "classifiers" / args.run / "platt" / "predictions.csv"
    if qpred.exists():
        qp = pd.read_csv(qpred)
        for name in args.models:
            d = qp[qp["model"] == name]
            if len(d):
                served = (d["p_cal"] >= d["threshold"]).to_numpy().astype(int)
                cov, risk = serve_stats(served, d["label"].to_numpy(), n_total)
                p(f"  {'majority vote + gate: ' + name:48s} {cov:9.1%} {risk:10.1%} "
                  f"{roc_auc_score(d['label'], d['p_cal']):6.3f} {aurc(d['label'].to_numpy(), d['p_cal'].to_numpy()):6.3f}")
    for r in rows:
        p(f"  {'classifier picks + gate: ' + r['model']:48s} {r['coverage']:9.1%} {r['served_error']:10.1%} "
          f"{r['question_roc_auc']:6.3f} {r['aurc']:6.3f}")
    p("\nCandidate-level ROC-AUC (each query scored separately): "
      + ", ".join(f"{r['model']} {r['candidate_roc_auc']:.3f}" for r in rows))

    is_maj = df.set_index(["question_id", "candidate"])["agree_cand_is_majority"]
    maj_lab = q_labels["label"]
    p("\nWhere the classifier's pick differs from majority vote (a different answer, not just another sample):")
    for name, qs in zip(args.models, all_q):
        moved = qs[is_maj.loc[list(zip(qs["question_id"], qs["candidate"]))].to_numpy() == 0]
        before = maj_lab.loc[moved["question_id"]].to_numpy()
        after = moved["label"].to_numpy()
        p(f"  {name:20s} {len(moved):4d} questions: wrong->right {int(((before == 0) & (after == 1)).sum())}, "
          f"right->wrong {int(((before == 1) & (after == 0)).sum())}")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
