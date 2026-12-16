"""How much do coverage and served error move when nothing meaningful changes? (Step 8c)

    python scripts/08c_run_to_run_sensitivity.py [--replicate data/executions_replicate/features.csv]

Two features are query run times, which differ every time the queries are executed. This refits the
random forest gate (the model the main gate picks in most folds) on the canonical data with:
  timing noise   run times multiplied by random factors of the size seen between two real executions
  seed           another random seed for the forest
  no timing      the two run-time features removed (not used anywhere else; a sensitivity check only)
  replicate      optional: features from an independent re-execution of the same queries
It explains the spread between runs. It is not used to choose a run, a seed or features.

Writes results/canonical/<run>_facts/sensitivity.csv
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sqlgate.config import load_config
from sqlgate.features.build import ID_COLUMNS
from sqlgate.models.train import lodo_predictions

TIMING = ["exec_log_mean_time", "served_log_time"]  # log(1 + seconds)
MODEL = "random_forest"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--replicate", default=None, help="features.csv of a re-execution of the same run")
    parser.add_argument("--noise", type=float, default=0.37, help="sd of log(time ratio) between two executions")
    parser.add_argument("--n-noise", type=int, default=8)
    parser.add_argument("--n-seeds", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config()
    paths, seed, target = cfg["paths"], cfg["seed"], cfg["gate"]["target_risk"]
    f = pd.read_csv(paths["features"] / args.run / "features.csv")
    y = pd.read_csv(paths["executions"] / args.run / "labels.csv").set_index("question_id").loc[f["question_id"], "label"].to_numpy()
    X, dbs = f.drop(columns=ID_COLUMNS), f["db_id"].to_numpy()
    rows = []

    def run(kind, i, X_, seed_=seed):
        pred, _ = lodo_predictions(MODEL, X_, y, dbs, seed_, "platt", target)
        s = (pred["p_cal"] >= pred["threshold"]).to_numpy()
        rows.append({"change": kind, "i": i, "roc_auc": roc_auc_score(y, pred["p_cal"]), "coverage": s.mean(),
                     "served_error": 1 - y[s].mean()})
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)

    run("none", 0, X)
    if args.replicate:
        r = pd.read_csv(args.replicate).set_index("question_id").loc[f["question_id"]]
        both = (X["exec_log_mean_time"].to_numpy() > 0) & (r["exec_log_mean_time"].to_numpy() > 0)
        ratio = np.log(np.expm1(r["exec_log_mean_time"].to_numpy()[both]) / np.expm1(X["exec_log_mean_time"].to_numpy()[both]))
        print(f"replicate: sd of log(time ratio) {ratio.std():.2f}, median ratio {np.exp(np.median(ratio)):.2f}", flush=True)
        run("replicate", 0, r[X.columns].reset_index(drop=True))
    run("no timing", 0, X.drop(columns=TIMING))
    for i in range(args.n_noise):
        rng, Xn = np.random.default_rng(1000 + i), X.copy()
        for c in TIMING:
            Xn[c] = np.log1p(np.expm1(X[c]) * np.exp(rng.normal(0, args.noise, len(X))))
        run("timing noise", i, Xn)
    for i in range(args.n_seeds):
        run("seed", i, X, seed + 1 + i)
    d = pd.DataFrame(rows)
    out = paths["results"] / "canonical" / f"{args.run}_facts"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "sensitivity.csv", index=False)
    print(d.groupby("change")[["coverage", "served_error", "roc_auc"]].agg(["min", "max"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
