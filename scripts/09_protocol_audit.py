"""Check the study protocol on the real data, not only on toy data (Step 9).

    python scripts/09_protocol_audit.py          # run full_v2; after 07b and 07e

Each check changes something that must not matter and confirms the output is identical:
  1. folds        every fold is one whole database; feature tables and folds.csv agree
  2. test labels  flip every label of the test database: its predictions, calibration, parameters and
                  serve threshold must not move (question level and candidate level)
  3. candidates   candidates of one question are never split between training and test, at the outer
                  or the inner level; IDs and labels are not features
  4. features     rebuild both feature tables with the gold SQL and difficulty replaced by junk: they
                  must equal the saved tables (skipped without the BIRD questions and generations)
  5. repair       rebuild the repair prompts the same way (skipped without the BIRD databases)
  6. ties         serve thresholds recomputed so that tied probabilities are kept together
                  (a sensitivity check: the reported thresholds are not changed)
  7. per database coverage, served error and how many databases exceed the target

Writes  results/protocol_audit/<run>/  audit.json, per_db.csv, tie_sensitivity.csv, summary.txt
Exits with status 1 if a check fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.data.splits import leave_one_database_out, load_folds
from sqlgate.features.build import ID_COLUMNS, build_feature_table
from sqlgate.features.candidate import CANDIDATE_ID_COLUMNS, build_candidate_table
from sqlgate.models.evaluate import risk_coverage_curve, threshold_for_risk
from sqlgate.models.train import lodo_predictions


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def threshold_keeping_ties(y, p, max_risk: float) -> float:
    """Like threshold_for_risk, but only considers cut-offs that serve all questions with the same P."""
    _, risk = risk_coverage_curve(y, p)
    s = np.sort(np.asarray(p, dtype=float))[::-1]
    last_of_tie = np.append(s[1:] < s[:-1], True)
    ok = np.flatnonzero((risk <= max_risk) & last_of_tie)
    return float(s[ok.max()]) if len(ok) else float("inf")


def same_tables(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and len(a) == len(b) and all(
        (a[c] == b[c]).all() if a[c].dtype == object else np.allclose(a[c], b[c], rtol=1e-9, atol=1e-9) for c in a)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths, seed, target = cfg["paths"], cfg["seed"], cfg["gate"]["target_risk"]
    results: dict[str, dict] = {}

    def record(name, ok, detail):
        results[name] = {"status": "skipped" if ok is None else "pass" if ok else "FAIL", "detail": detail}
        print(f"  {results[name]['status']:7s} {name}: {detail}", flush=True)

    q = pd.read_csv(paths["features"] / args.run / "features.csv")
    c = pd.read_csv(paths["features"] / args.run / "candidate_features.csv")
    ql = pd.read_csv(paths["executions"] / args.run / "labels.csv").set_index("question_id").loc[q["question_id"], "label"].to_numpy()
    cl = c[["question_id", "candidate"]].merge(pd.read_csv(paths["features"] / args.run / "candidate_labels.csv"),
                                               on=["question_id", "candidate"], validate="one_to_one")["label"].to_numpy()
    q_cols = [x for x in q.columns if x not in ID_COLUMNS]
    c_cols = [x for x in c.columns if x not in CANDIDATE_ID_COLUMNS]
    folds = load_folds(paths["splits"] / "folds.csv")

    # 1. folds
    one_db = q.groupby("fold")["db_id"].nunique().eq(1).all() and q.groupby("db_id")["fold"].nunique().eq(1).all()
    agree = all((t["question_id"].map(folds) == t["fold"]).all() for t in (q, c)) and set(folds) == set(q["question_id"])
    whole = all(set(q["db_id"].iloc[te]) == {db} and db not in set(q["db_id"].iloc[tr])
                for db, tr, te in leave_one_database_out(q["db_id"]))
    record("folds", bool(one_db and agree and whole), f"{q['fold'].nunique()} folds, each one whole database; {len(q)} questions")

    # 2. the test database's labels have no effect on anything fitted for it
    def flip_check(name, X, y, dbs):
        ref_oof: list[pd.DataFrame] = []
        ref, ref_par = lodo_predictions(name, X, y, dbs, seed, "platt", target, args.n_jobs, oof_out=ref_oof)
        bad = []
        for k, (db, _, te) in enumerate(leave_one_database_out(dbs)):
            # every fold is refitted; only the fold that tests this database is compared
            y2 = y.copy()
            y2[te] = 1 - y2[te]
            oof: list[pd.DataFrame] = []
            pred, par = lodo_predictions(name, X, y2, dbs, seed, "platt", target, args.n_jobs, oof_out=oof)
            same = (np.array_equal(pred.loc[te, ["p_raw", "p_cal", "threshold"]], ref.loc[te, ["p_raw", "p_cal", "threshold"]])
                    and par[db] == ref_par[db] and np.array_equal(oof[k]["p_cal"], ref_oof[k]["p_cal"]))
            if not same:
                bad.append(db)
        return bad

    for level, model, X, y, dbs in [("question", "logistic_regression", q[q_cols], ql, q["db_id"].to_numpy()),
                                    ("candidate", "naive_bayes", c[c_cols], cl, c["db_id"].to_numpy())]:
        bad = flip_check(model, X, y, dbs)
        record(f"test labels ({level} level)", not bad,
               f"{model}: flipping each test database's labels changes nothing fitted for it" if not bad else f"changed: {bad}")

    # 3. candidates of one question stay together
    qid, cdb = c["question_id"].to_numpy(), c["db_id"].to_numpy()
    split = 0
    for _, tr, te in leave_one_database_out(cdb):
        split += len(set(qid[tr]) & set(qid[te]))
        for a, b in LeaveOneGroupOut().split(tr, groups=cdb[tr]):
            split += len(set(qid[tr][a]) & set(qid[tr][b]))
    banned = {"question_id", "db_id", "fold", "candidate", "label", "any_label", "greedy_label", "difficulty"}
    record("candidates of one question stay together", split == 0 and not banned & set(c_cols + q_cols),
           f"{len(c)} candidates of {c['question_id'].nunique()} questions; {split} questions split in 11 outer and 110 inner folds; "
           "no ID, label or difficulty column among the features")

    # 4 and 5. gold SQL, labels and difficulty cannot reach features or repair prompts
    ds = BirdDataset.from_config(cfg)
    gen_path = paths["generations"] / args.run / "candidates.jsonl"
    if ds.questions_path.exists() and gen_path.exists():
        from sqlgate.execution.runner import read_executions
        from sqlgate.generation.generator import read_generations

        gens = read_generations(gen_path)
        execs = read_executions(paths["executions"] / args.run / "executions.jsonl")
        real = {x.question_id: x for x in ds.questions()}
        junk = {k: dataclasses.replace(x, gold_sql="JUNK_GOLD", difficulty="JUNK") for k, x in real.items()}
        tb = cfg["selection"]["tie_break"]
        read_back = lambda t: pd.read_csv(io.StringIO(t.to_csv(index=False)))  # noqa: E731  (same rounding as the file)
        okq = same_tables(read_back(build_feature_table(junk, gens, execs, folds, tb)), q)
        okc = same_tables(read_back(build_candidate_table(junk, gens, execs, folds, tb)), c)
        record("features without gold SQL or difficulty", okq and okc,
               f"rebuilt tables equal the saved ones: question {okq}, candidate {okc}")
        if ds.databases_dir.exists():
            from sqlgate.agent.repair_agent import build_context, repair_messages
            from sqlgate.agent.tools import SchemaTools
            from sqlgate.generation.prompts import PromptBuilder

            g = cfg["generation"]["prompt"]
            base, tools = PromptBuilder(ds, n_examples=g["n_examples"], max_value_len=g["max_value_len"]), SchemaTools(ds)
            differ = leaked = 0
            for k in sorted(real):
                a = repair_messages(base, real[k], build_context(real[k], gens[k], execs[k], tools))
                b = repair_messages(base, junk[k], build_context(junk[k], gens[k], execs[k], tools))
                differ += a != b
                leaked += "JUNK" in json.dumps(b)
            record("repair prompts without gold SQL or difficulty", differ == 0 and leaked == 0,
                   f"{len(real)} prompts built twice; {differ} differ, {leaked} contain the junk gold SQL")
        else:
            record("repair prompts without gold SQL or difficulty", None, "BIRD databases not downloaded")
    else:
        record("features without gold SQL or difficulty", None, "BIRD questions or generations not downloaded")

    # 6. tie handling in the serve threshold
    rows = []
    for name in ["baseline_agreement", "baseline_logprob", "naive_bayes", "logistic_regression", "decision_tree", "random_forest"]:
        oof: list[pd.DataFrame] = []
        pred, _ = lodo_predictions(name, q[q_cols], ql, q["db_id"].to_numpy(), seed, "platt", target, args.n_jobs, oof_out=oof)
        for t in (target, 0.20):
            for rule, f in [("reported", threshold_for_risk), ("ties kept together", threshold_keeping_ties)]:
                thr = {d["test_db"].iloc[0]: f(ql[d["row"]], d["p_cal"].to_numpy(), t) for d in oof}
                s = (pred["p_cal"] >= pred["test_db"].map(thr)).to_numpy()
                rows.append({"model": name, "target": t, "rule": rule, "coverage": s.mean(),
                             "served_error": 1 - ql[s].mean() if s.any() else np.nan})
        print(f"  ties: {name} done", flush=True)
    ties = pd.DataFrame(rows)

    # 7. per database
    per_db = []
    def add(name, db, label, served):
        for d in sorted(set(db)):
            m = db == d
            s = m & served
            per_db.append({"gate": name, "db_id": d, "n": int(m.sum()), "served": int(s.sum()), "wrong": int((label[s] == 0).sum()),
                           "coverage": s.sum() / m.sum(), "served_error": (label[s] == 0).mean() if s.any() else np.nan,
                           "over_target": bool(s.any() and (label[s] == 0).mean() > target)})
    dec = pd.read_csv(paths["results"] / "gate" / args.run / "decisions.csv")
    add("majority vote + gate (main)", dec["db_id"].to_numpy(), dec["label"].to_numpy(), (dec["decision"] == "serve").to_numpy())
    for m, d in pd.read_csv(paths["results"] / "candidate_selection" / args.run / "questions.csv").groupby("model"):
        d = q[["question_id", "db_id"]].merge(d.drop(columns="db_id"), on="question_id", how="left")
        add(f"E6: {m} picks + gate", d["db_id"].to_numpy(), d["label"].fillna(0).to_numpy(), d["served"].fillna(0).to_numpy() == 1)
    per_db = pd.DataFrame(per_db)

    out_dir = paths["results"] / "protocol_audit" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    ties.to_csv(out_dir / "tie_sensitivity.csv", index=False)
    per_db.to_csv(out_dir / "per_db.csv", index=False)
    (out_dir / "audit.json").write_text(json.dumps(results, indent=2))
    out = ["Protocol audit", *(f"  {v['status']:7s} {k}: {v['detail']}" for k, v in results.items()),
           "", "Serve threshold, ties", ties.round(4).to_string(index=False), "",
           f"Databases over the {target:.0%} target (of those where anything is served)"]
    for name, d in per_db.groupby("gate", sort=False):
        s = d[d.served > 0]
        out += [f"  {name}: {int(s.over_target.sum())} of {len(s)}; pooled coverage {d.served.sum() / d.n.sum():.1%}, "
                f"served error {d.wrong.sum() / d.served.sum():.1%}, worst {s.served_error.max():.1%}"]
    out += ["", per_db.round(3).to_string(index=False)]
    (out_dir / "summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 1 if any(v["status"] == "FAIL" for v in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
