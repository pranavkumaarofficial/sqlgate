"""Experiment 2 (feature-group ablation), database-level uncertainty for E1, E4 and E6, and the
descriptive checks quoted in the report (Step 8).

    python scripts/08_run_experiments.py              # run full_v2, after 07, 07b and 07e

E2 uses logistic regression with the same nested leave-one-database-out protocol as Step 5: all 75
features, all but one group, and one group alone. Nothing here is used to choose features.

Two intervals are reported for every difference:
  question bootstrap   resamples questions (as in Step 5). Too narrow: questions about one database
                       are not independent.
  database bootstrap   resamples whole databases. This is the one to base claims on.

Reads   data/features/<run>/features.csv, feature_groups.json; data/executions/<run>/labels.csv;
        data/reference/gold_results.jsonl (column counts, analysis only);
        results/classifiers, results/gate and results/candidate_selection (07, 07b, 07e)
Writes  results/experiments/<run>/
          ablation.csv        E2: ROC-AUC without / with only each group, differences and both intervals
          ablation_per_db.csv E2: ROC-AUC change per test database
          uncertainty.csv     E1, E4, E6: estimates with database-level intervals
          descriptive.json    single-feature ROC-AUCs, result-shape facts and leakage checks
          summary.txt         the report printed at the end
"""

from __future__ import annotations

import argparse
import io
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sqlgate.config import load_config
from sqlgate.features.build import ID_COLUMNS
from sqlgate.models.evaluate import bootstrap_auc_diff, database_bootstrap
from sqlgate.models.train import lodo_predictions

ABLATION_MODEL = "logistic_regression"
N_SHUFFLES = 5


def auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def per_db_auc(y, p, dbs) -> pd.Series:
    return pd.Series({d: auc(y[dbs == d], p[dbs == d]) for d in sorted(set(dbs))})


def compare(y, dbs, a, b, seed) -> dict:
    """ROC-AUC(a) - ROC-AUC(b): pooled, with both intervals, and in how many databases a > b."""
    point, qlo, qhi = bootstrap_auc_diff(y, a, b, seed=seed)
    _, lo, hi = database_bootstrap(dbs, lambda i: auc(y[i], a[i]) - auc(y[i], b[i]), seed=seed)
    d = per_db_auc(y, a, dbs) - per_db_auc(y, b, dbs)
    return {"diff": point, "question_lo": qlo, "question_hi": qhi, "database_lo": lo, "database_hi": hi,
            "mean_db_diff": float(d.mean()), "n_db_higher": int((d > 0).sum()), "n_db_lower": int((d < 0).sum())}


def ratio_rows(experiment, name, dbs, correct, served, n_seed) -> list[dict]:
    """Coverage and served error of one gate, with database-level intervals."""
    cov = database_bootstrap(dbs, lambda i: served[i].mean(), seed=n_seed)
    err = database_bootstrap(dbs, lambda i: 1 - correct[i][served[i]].mean() if served[i].any() else np.nan, seed=n_seed)
    return [{"experiment": experiment, "quantity": f"{name}: coverage", "estimate": cov[0], "lo": cov[1], "hi": cov[2]},
            {"experiment": experiment, "quantity": f"{name}: served error", "estimate": err[0], "lo": err[1], "hi": err[2]}]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths, seed, target = cfg["paths"], cfg["seed"], cfg["gate"]["target_risk"]
    calibration = cfg.get("calibration", "platt")

    feats = pd.read_csv(paths["features"] / args.run / "features.csv")
    groups = json.loads((paths["features"] / args.run / "feature_groups.json").read_text())
    labels = pd.read_csv(paths["executions"] / args.run / "labels.csv")
    df = feats.merge(labels, on="question_id", validate="one_to_one")
    assert len(df) == len(feats), "every question needs a label"
    cols = [c for c in feats.columns if c not in ID_COLUMNS]
    assert sorted(c for g in groups.values() for c in g) == sorted(cols), "every feature in exactly one group"
    y, dbs = df["label"].to_numpy(), df["db_id"].to_numpy()

    clf_path = paths["results"] / "classifiers" / args.run / calibration / "predictions.csv"
    gate_path = paths["results"] / "gate" / args.run / "decisions.csv"
    cand_path = paths["results"] / "candidate_selection" / args.run / "questions.csv"
    for path, script in [(clf_path, "07_train_classifiers"), (gate_path, "07b_decision_gate"),
                         (cand_path, "07e_candidate_selection")]:
        if not path.exists():
            sys.exit(f"{path} not found: run scripts/{script}.py first")
    out_dir = paths["results"] / "experiments" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    def lodo(columns, target_labels=y) -> np.ndarray:
        pred, _ = lodo_predictions(ABLATION_MODEL, df[columns], target_labels, dbs, seed, calibration, target, args.n_jobs)
        return pred["p_cal"].to_numpy()  # one row per question, in table order

    # ---------------- E2
    full = lodo(cols)
    rows, per_db = [], {"all features": per_db_auc(y, full, dbs)}
    for g, gcols in groups.items():
        without, only = lodo([c for c in cols if c not in gcols]), lodo(gcols)
        rows.append({"group": g, "n_features": len(gcols), "auc_full": auc(y, full), "auc_without": auc(y, without),
                     "auc_only": auc(y, only), **compare(y, dbs, without, full, seed)})
        per_db[f"without {g}"] = per_db_auc(y, without, dbs)
        print(f"  ablation: {g} done", flush=True)
    ablation = pd.DataFrame(rows)
    ablation.to_csv(out_dir / "ablation.csv", index=False)
    pd.DataFrame(per_db).rename_axis("db_id").to_csv(out_dir / "ablation_per_db.csv")

    # ---------------- database-level uncertainty for E1, E4, E6
    unc = []
    preds = pd.read_csv(clf_path)
    by_model = {m: d.set_index("question_id").loc[df["question_id"]] for m, d in preds.groupby("model")}
    p_of = {m: d["p_cal"].to_numpy() for m, d in by_model.items()}
    pairs = [(m, b) for m in p_of if not m.startswith("baseline_") for b in ("baseline_agreement", "baseline_logprob")]
    pairs += [("random_forest", "logistic_regression"), ("random_forest", "mlp")]
    for a, b in pairs:
        c = compare(y, dbs, p_of[a], p_of[b], seed)
        unc.append({"experiment": "E1", "quantity": f"ROC-AUC {a} - {b}", "estimate": c["diff"], "lo": c["database_lo"],
                    "hi": c["database_hi"], "question_lo": c["question_lo"], "question_hi": c["question_hi"],
                    "n_db_higher": c["n_db_higher"]})
    for m, d in by_model.items():
        served = (d["p_cal"] >= d["threshold"]).to_numpy()
        if served.any():
            unc += ratio_rows("E1", m, dbs, y, served, seed)
    dec = pd.read_csv(gate_path).set_index("question_id").loc[df["question_id"]]
    unc += ratio_rows("E4", "gate", dbs, dec["label"].to_numpy(), (dec["decision"] == "serve").to_numpy(), seed)
    for m, d in pd.read_csv(cand_path).groupby("model"):
        d = d.set_index("question_id").reindex(df["question_id"])  # no runnable candidate: wrong, never served
        lab, served = d["label"].fillna(0).to_numpy(dtype=int), d["served"].fillna(0).to_numpy(dtype=bool)
        gain = database_bootstrap(dbs, lambda i: lab[i].mean() - y[i].mean(), seed=seed)
        db_gain = pd.Series(lab - y).groupby(dbs).mean()
        unc.append({"experiment": "E6", "quantity": f"accuracy: {m} picks - majority vote", "estimate": gain[0],
                    "lo": gain[1], "hi": gain[2], "n_db_higher": int((db_gain > 0).sum())})
        unc += ratio_rows("E6", f"{m} picks + gate", dbs, lab, served, seed)
        maj = (by_model[m]["p_cal"] >= by_model[m]["threshold"]).to_numpy()
        dc = database_bootstrap(dbs, lambda i: served[i].mean() - maj[i].mean(), seed=seed)
        unc.append({"experiment": "E6", "quantity": f"coverage: {m} picks + gate - majority vote + gate",
                    "estimate": dc[0], "lo": dc[1], "hi": dc[2]})
    unc = pd.DataFrame(unc)
    unc.to_csv(out_dir / "uncertainty.csv", index=False)

    # ---------------- descriptive facts and leakage checks
    ref = pd.read_json(paths["reference"] / "gold_results.jsonl", lines=True).set_index("question_id").loc[df["question_id"]]
    has, wrong = df["has_served"].to_numpy() == 1, y == 0
    n_cols, ref_cols = df["served_n_cols"].to_numpy(), ref["n_cols"].to_numpy()
    nonempty = has & (df["served_empty"].to_numpy() == 0)
    unanimous = df["agree_top"].to_numpy() == 5
    intdiv = df["sql_int_division"].to_numpy() == 1
    shuffles = []
    for s in range(N_SHUFFLES):
        ys = np.random.default_rng(seed + s).permutation(y)
        shuffles.append(auc(ys, lodo(cols, ys)))
    desc = {
        "single_feature_auc": {c: auc(y, df[c].to_numpy()) for c in cols if df[c].nunique() > 1},
        "shape": {"accuracy_1_column": float(y[has & (n_cols == 1)].mean()),
                  "accuracy_4plus_columns": float(y[has & (n_cols >= 4)].mean()),
                  "wrong_served": int((has & wrong).sum()),
                  "wrong_different_n_columns": int((has & wrong & (n_cols != ref_cols)).sum()),
                  "wrong_extra_columns": int((has & wrong & (n_cols > ref_cols)).sum())},
        "integer_division": {"n": int(intdiv.sum()), "accuracy": float(y[intdiv].mean())},
        "checks": {"shuffled_labels_auc": shuffles, "nonempty_n": int(nonempty.sum()),
                   "nonempty_auc": auc(y[nonempty], full[nonempty]),
                   "nonempty_auc_agreement": auc(y[nonempty], p_of["baseline_agreement"][nonempty]),
                   "unanimous_n": int(unanimous.sum()), "unanimous_auc": auc(y[unanimous], full[unanimous])},
    }
    (out_dir / "descriptive.json").write_text(json.dumps(desc, indent=2))

    # ---------------- report
    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p(f"Run {args.run}: {len(df)} questions, {len(cols)} features, {len(set(dbs))} databases\n")
    p(f"Experiment 2: feature-group ablation, {ABLATION_MODEL}, all features ROC-AUC {auc(y, full):.3f}")
    p(f"  {'group':12s} {'#':>3s} {'alone':>6s} {'without':>8s} {'change':>7s}  {'95% by database':>18s}  "
      f"{'95% by question':>18s}  databases where it drops")
    for _, r in ablation.iterrows():
        p(f"  {r.group:12s} {r.n_features:3d} {r.auc_only:6.3f} {r.auc_without:8.3f} {r['diff']:+7.3f}  "
          f"[{r.database_lo:+.3f}, {r.database_hi:+.3f}]    [{r.question_lo:+.3f}, {r.question_hi:+.3f}]    "
          f"{r.n_db_lower}/{len(set(dbs))}")
    p("\nDatabase-level 95% intervals (E1, E4, E6)")
    for _, r in unc.iterrows():
        n = "" if pd.isna(r.n_db_higher) else f"  higher in {int(r.n_db_higher)}/{len(set(dbs))} databases"
        p(f"  {r.experiment} {r.quantity:62s} {r.estimate:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]{n}")
    s = pd.Series(desc["single_feature_auc"]).sort_values()
    p("\nStrongest single features: " + ", ".join(f"{k} {v:.3f}" for k, v in s[::-1].head(6).items()))
    p("Strongest negative:        " + ", ".join(f"{k} {v:.3f}" for k, v in s.head(6).items()))
    for k in ("shape", "integer_division", "checks"):
        p(f"{k}: " + ", ".join(f"{a} {np.round(b, 3)}" for a, b in desc[k].items()))
    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
