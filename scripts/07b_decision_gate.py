"""Decision gate: serve / repair / abstain, evaluated on unseen databases (Step 6).

    python scripts/07b_decision_gate.py              # full_v2, settings from configs/default.yaml (gate:)

Reads   data/features/<run>/features.csv, data/executions/<run>/labels.csv
Writes  results/gate/<run>/
          decisions.csv   per question: label, P(correct), threshold, decision (configured target and method)
          gate_metrics.csv  coverage and served error per threshold method and risk target
          per_db.csv      the same per test database
          gate.joblib     the final gate, fitted on all 11 databases, for the serving path
          gate.json       its model, hyperparameters and thresholds (readable)
          summary.txt     the report printed at the end

For each of the 11 test databases, the gate's model (chosen among the five classifiers by inner CV),
its calibration and its serve threshold are all fitted on the other 10 databases. The risk targets
compared (5, 10, 15, 20%) are fixed in advance; 10% is the project's target (gate.target_risk).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

from sqlgate.config import load_config
from sqlgate.decision.gate import (REPAIR, SERVE, THRESHOLD_METHODS, DecisionGate, choose_threshold, decide,
                                   outcome_metrics)
from sqlgate.features.build import ID_COLUMNS
from sqlgate.models.classifiers import CLASSIFIERS
from sqlgate.models.train import fit_gate, lodo_predictions

TARGETS = [0.05, 0.10, 0.15, 0.20]
REFERENCE_MODELS = ["baseline_agreement", "baseline_logprob"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    g = cfg["gate"]
    seed, calibration = cfg["seed"], cfg.get("calibration", "platt")
    target, method, conf = g["target_risk"], g.get("threshold_method", "empirical"), g.get("confidence", 0.95)
    gate_model, abstain_below = g.get("model", "auto"), g.get("abstain_below")
    candidates = list(cfg.get("classifiers", CLASSIFIERS))

    feats = pd.read_csv(cfg["paths"]["features"] / args.run / "features.csv")
    labels = pd.read_csv(cfg["paths"]["executions"] / args.run / "labels.csv")
    df = feats.merge(labels, on="question_id", how="inner", validate="one_to_one")
    feature_cols = [c for c in feats.columns if c not in ID_COLUMNS]
    X, y, dbs = df[feature_cols], df["label"].to_numpy(), df["db_id"].to_numpy()
    out_dir = cfg["paths"]["results"] / "gate" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Out-of-database predictions, plus each fold's training out-of-fold probabilities.
    runs = {}
    for name in [gate_model] + REFERENCE_MODELS:
        oof: list[pd.DataFrame] = []
        pred, params = lodo_predictions(name, X, y, dbs, seed, calibration, target, args.n_jobs, oof_out=oof)
        runs[name] = (pred, params, pd.concat(oof, ignore_index=True))
        print(f"  {name} done", flush=True)

    # 2. Thresholds per fold from training out-of-fold probabilities only; applied to the test database.
    rows, per_db, decisions = [], [], None
    for name, (pred, _, oof) in runs.items():
        for m in THRESHOLD_METHODS:
            for t in TARGETS:
                thr = {db: choose_threshold(y[d["row"]], d["p_cal"], t, m, conf) for db, d in oof.groupby("test_db")}
                dec = np.empty(len(pred), dtype=object)
                for db, d in pred.groupby("test_db"):
                    dec[d.index] = decide(d["p_cal"], thr[db], abstain_below)
                yy = y[pred["row"]]
                rows.append({"model": name, "method": m, "target": t, **outcome_metrics(yy, dec)})
                for db, d in pred.groupby("test_db"):
                    om = outcome_metrics(y[d["row"]], dec[d.index])
                    per_db.append({"model": name, "method": m, "target": t, "db_id": db, "threshold": thr[db], **om})
                if name == gate_model and m == method and t == target:
                    decisions = df.loc[pred["row"], ID_COLUMNS + ["label", "any_label"]].reset_index(drop=True)
                    decisions["p_cal"] = pred["p_cal"].to_numpy()
                    decisions["threshold"] = pred["test_db"].map(thr).to_numpy()
                    decisions["decision"] = dec
    metrics, per_db = pd.DataFrame(rows), pd.DataFrame(per_db)
    metrics.to_csv(out_dir / "gate_metrics.csv", index=False)
    per_db.to_csv(out_dir / "per_db.csv", index=False)
    decisions.to_csv(out_dir / "decisions.csv", index=False)

    # 3. The final gate for the serving path: fitted on all 11 databases.
    final = fit_gate(gate_model, X, y, dbs, seed, calibration, args.n_jobs, candidates=candidates)
    final_thr = choose_threshold(y, final.oof_cal, target, method, conf)
    meta = {"run": args.run, "model": final.name, "params": final.params, "calibration": calibration,
            "target_risk": target, "threshold_method": method, "serve_threshold": final_thr,
            "abstain_below": abstain_below, "n_train": len(y)}
    DecisionGate(final.model, final.calibrator, feature_cols, final_thr, abstain_below, meta).save(out_dir / "gate.joblib")
    (out_dir / "gate.json").write_text(json.dumps(meta, indent=2, default=str))

    # 4. Report.
    out = io.StringIO()
    p = lambda *a: print(*a, file=out)  # noqa: E731
    chosen = Counter(v["model"] for v in runs[gate_model][1].values()) if gate_model == "auto" else None
    p(f"Run {args.run}: {len(y)} questions; serving everything: coverage 100%, error {1 - y.mean():.1%}")
    p(f"Gate model: {gate_model}" + (f" (chosen per fold by inner CV: {dict(chosen)})" if chosen else ""))
    p(f"Thresholds chosen on the 10 training databases of each fold; {calibration} calibration.\n")

    p("Coverage and served error on unseen databases, per risk target (pooled over 11 databases).")
    p("'over' = databases whose served error exceeds the target (of those where anything is served).")
    p(f"  {'model':20s} {'method':9s} {'target':>6s}  {'coverage':>8s} {'error':>6s}  {'over':>5s}  {'worst db':>8s}")
    for _, r in metrics.iterrows():
        d = per_db[(per_db.model == r.model) & (per_db.method == r.method) & (per_db.target == r.target)]
        d = d[d.coverage > 0]
        over = int((d.served_risk > r.target).sum())
        worst = d.served_risk.max() if len(d) else float("nan")
        p(f"  {r.model:20s} {r.method:9s} {r.target:6.0%}  {r.coverage:8.1%} {r.served_risk:6.1%}  "
          f"{over:2d}/{len(d):<2d}  {worst:8.1%}")

    p(f"\nPer database at the project setting ({method}, target {target:.0%}):")
    d = per_db[(per_db.model == gate_model) & (per_db.method == method) & (per_db.target == target)]
    for _, r in d.iterrows():
        p(f"  {r.db_id:24s} threshold {r.threshold:5.3f}  coverage {r.coverage:6.1%}  error "
          f"{r.served_risk if r.coverage else float('nan'):6.1%}  (n={r.n})")

    rep = decisions[decisions.decision == REPAIR]
    srv = decisions[decisions.decision == SERVE]
    p(f"\nWhat goes to repair ({len(rep)} questions, {len(rep) / len(decisions):.0%}) at the project setting:")
    p(f"  already correct, withheld by the gate:          {int(rep.label.sum()):4d}  ({rep.label.mean():.0%})")
    fixable = int(((rep.label == 0) & (rep.any_label == 1)).sum())
    p(f"  wrong, but another of the 5 samples was right:  {fixable:4d}  ({fixable / len(rep):.0%})")
    p(f"  wrong, and no sample was right:                 {int((rep.any_label == 0).sum()):4d}  "
      f"({(rep.any_label == 0).mean():.0%})")
    p(f"  Served: {len(srv)}, of which wrong: {int((srv.label == 0).sum())}")
    p(f"\nFinal gate (all 11 databases): {final.name} {final.params if gate_model != 'auto' else ''}".rstrip())
    p(f"  serve threshold {final_thr:.3f} ({method}, target {target:.0%}) -> {out_dir / 'gate.joblib'}")

    report = out.getvalue()
    (out_dir / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
