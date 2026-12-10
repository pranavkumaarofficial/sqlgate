"""Train and compare classifiers with database-disjoint cross-validation (Step 5, Experiments 1 and 3).

    python scripts/07_train_classifiers.py                       # all models, full_v2 (default)
    python scripts/07_train_classifiers.py --models logistic_regression baseline_agreement
    python scripts/07_train_classifiers.py --calibration isotonic

Reads   data/features/<run>/features.csv, data/executions/<run>/labels.csv
Writes  results/classifiers/<run>/<calibration>/
          predictions.csv     question_id, db_id, fold, label, model, p_raw, p_cal, threshold
          metrics.csv         pooled metrics over all 1,534 out-of-database predictions, per model
          per_fold.csv        the same metrics per test database (Experiment 3)
          params.json         hyperparameters chosen by inner CV, per model and fold
          summary.txt         the report printed at the end

Every prediction comes from a model that never saw the question's database: hyperparameters,
calibration and the serving threshold are all chosen on the other 10 databases (see models/train.py).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time

import numpy as np
import pandas as pd

from sqlgate.config import load_config
from sqlgate.features.build import ID_COLUMNS
from sqlgate.models.calibration import reliability_table
from sqlgate.models.classifiers import BASELINES, CLASSIFIERS
from sqlgate.models.evaluate import bootstrap_auc_diff, coverage_at_risk, metrics
from sqlgate.models.train import lodo_predictions

METRIC_COLS = ["roc_auc", "pr_auc", "brier", "ece", "aurc"]


def serve_stats(d: pd.DataFrame) -> dict[str, float]:
    """Coverage and served error rate when serving p_cal >= the fold's in-training threshold."""
    served = d["p_cal"] >= d["threshold"]
    return {"coverage": float(served.mean()),
            "served_risk": float(1 - d.loc[served, "label"].mean()) if served.any() else float("nan")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--models", nargs="+", default=None, help="default: both baselines + all classifiers")
    parser.add_argument("--calibration", default=None, choices=["platt", "isotonic", "none"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    calibration = args.calibration or cfg.get("calibration", "platt")
    target_risk = cfg["gate"]["target_risk"]
    models = args.models or list(BASELINES) + list(cfg.get("classifiers", CLASSIFIERS))

    feats = pd.read_csv(cfg["paths"]["features"] / args.run / "features.csv")
    labels = pd.read_csv(cfg["paths"]["executions"] / args.run / "labels.csv")[["question_id", "label"]]
    df = feats.merge(labels, on="question_id", how="inner", validate="one_to_one")
    if len(df) != len(feats):
        sys.exit(f"{len(feats) - len(df)} questions have features but no label")
    feature_cols = [c for c in feats.columns if c not in ID_COLUMNS]
    X, y, dbs = df[feature_cols], df["label"].to_numpy(), df["db_id"].to_numpy()

    out_dir = cfg["paths"]["results"] / "classifiers" / args.run / calibration
    out_dir.mkdir(parents=True, exist_ok=True)

    preds, params, times = [], {}, {}
    for name in models:
        t0 = time.time()
        pred, params[name] = lodo_predictions(name, X, y, dbs, seed, calibration, target_risk, args.n_jobs)
        times[name] = time.time() - t0
        pred = pd.concat([df.loc[pred["row"], ID_COLUMNS + ["label"]].reset_index(drop=True),
                          pred.drop(columns=["row", "test_db"])], axis=1)
        pred.insert(4, "model", name)
        preds.append(pred)
        print(f"  {name:22s} done in {times[name]:5.1f}s", flush=True)
    preds = pd.concat(preds, ignore_index=True)

    pooled = pd.DataFrame([{"model": m, **metrics(d["label"], d["p_cal"]), **serve_stats(d),
                            "oracle_coverage": coverage_at_risk(d["label"], d["p_cal"], target_risk),
                            "seconds": times[m]}
                           for m, d in preds.groupby("model", sort=False)])
    per_fold = pd.DataFrame([{"model": m, "fold": f, "db_id": d["db_id"].iloc[0],
                              **metrics(d["label"], d["p_cal"]), **serve_stats(d)}
                             for (m, f), d in preds.groupby(["model", "fold"], sort=False)])
    preds.to_csv(out_dir / "predictions.csv", index=False)
    pooled.to_csv(out_dir / "metrics.csv", index=False)
    per_fold.to_csv(out_dir / "per_fold.csv", index=False)
    (out_dir / "params.json").write_text(json.dumps(params, indent=2, default=str))

    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f"Run {args.run}: {len(df)} questions, {len(feature_cols)} features, positive rate {y.mean():.1%}")
    p(f"11 leave-one-database-out folds; hyperparameters by inner LODO CV; {calibration} calibration "
      f"and serving threshold (risk <= {target_risk:.0%}) chosen on the training databases only.\n")

    p("Experiment 1: pooled over all out-of-database predictions (AURC: lower is better; "
      f"best possible {pooled['aurc_optimal'].iloc[0]:.3f})")
    p(f"  {'model':22s} {'ROC-AUC':>7s} {'PR-AUC':>7s} {'Brier':>6s} {'ECE':>6s} {'AURC':>6s}   "
      f"{'coverage':>8s} {'risk':>6s}  (oracle cov.)")
    for _, r in pooled.iterrows():
        p(f"  {r['model']:22s} {r['roc_auc']:7.3f} {r['pr_auc']:7.3f} {r['brier']:6.3f} {r['ece']:6.3f} "
          f"{r['aurc']:6.3f}   {r['coverage']:8.1%} {r['served_risk']:6.1%}  ({r['oracle_coverage']:.1%})")
    p("  coverage/risk: serving p >= the threshold chosen in training; oracle cov.: best possible on "
      "the test labels (upper bound, not a result)")

    p("\nMean ± sd over the 11 test databases")
    for m, d in per_fold.groupby("model", sort=False):
        p(f"  {m:22s} " + "  ".join(f"{c} {d[c].mean():.3f}±{d[c].std():.3f}" for c in ["roc_auc", "brier", "ece"]))

    p("\nExperiment 3: ROC-AUC per test database (positive rate in brackets)")
    wide = per_fold.pivot(index="db_id", columns="model", values="roc_auc")[models]
    pos = per_fold.drop_duplicates("db_id").set_index("db_id")["pos_rate"]
    p(f"  {'database':24s} " + " ".join(f"{m.replace('baseline_', 'b_')[:9]:>9s}" for m in models))
    for db, r in wide.iterrows():
        p(f"  {db[:17]:17s} ({pos[db]:.0%}) " + " ".join(f"{v:9.3f}" for v in r))
    clf_models = [m for m in models if m not in BASELINES]
    if clf_models:
        best = pooled[pooled["model"].isin(clf_models)].sort_values("roc_auc").iloc[-1]["model"]
        p(f"\n  {best} beats both baselines on "
          f"{int((wide[best] > wide[[b for b in BASELINES if b in models]].max(axis=1)).sum())}/11 databases")

        p(f"\nBest classifier by pooled ROC-AUC: {best}. Paired bootstrap (1,000 resamples of questions), "
          "ROC-AUC difference [95% interval]:")
        yb = preds[preds["model"] == best]["label"].to_numpy()
        pb = preds[preds["model"] == best]["p_cal"].to_numpy()
        for other in models:
            if other == best:
                continue
            po = preds[preds["model"] == other]["p_cal"].to_numpy()
            d, lo, hi = bootstrap_auc_diff(yb, pb, po, seed=seed)
            p(f"  {best} - {other:22s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'  *' if lo > 0 else ''}")
        p("  * interval above zero. Questions from one database are not independent, so read these as indicative.")

        p(f"\nReliability of {best} (pooled): bin, mean predicted, observed accuracy, n")
        for lo_edge, mp, acc, n in reliability_table(yb, pb):
            p(f"  [{lo_edge:.1f}, {lo_edge + 0.1:.1f})  {mp:.2f}  {acc:.2f}  {n:4d}")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
