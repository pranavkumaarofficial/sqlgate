"""Adaptive compute: generate one query first, and the five samples only when it is not trusted.

    python scripts/16_adaptive_compute.py --run qwen38_27b

Policy, evaluated on held-out databases (11 leave-one-database-out folds):
  Stage 1  the greedy query alone. Its features are computed by the Step 4 code with that query as the only
           candidate. A random forest gate, trained and calibrated on the 10 training databases, gives
           P(correct); its threshold is chosen on their out-of-fold predictions for the 10% target.
           Serve the greedy answer if P >= threshold.
  Stage 2  otherwise generate the 5 samples and apply the main SQLGate gate (Step 6, decisions.csv, same folds):
           serve the majority answer or abstain.
Compared with always generating all 6 queries and using the main gate. Cost is counted in generated tokens
(prompt tokens are cached across a question's queries). Settings are fixed here; the result is reported as is.
Writes results/adaptive/<run>/.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from sqlgate.config import PROJECT_ROOT, load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.execution.runner import read_executions
from sqlgate.features.build import ID_COLUMNS, question_features
from sqlgate.generation.generator import read_generations
from sqlgate.models.train import lodo_predictions

TARGET = 0.10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config()
    paths, seed = cfg["paths"], cfg["seed"]
    ds = BirdDataset.from_config(cfg)
    qs = {q.question_id: q for q in ds.questions()}
    gens = read_generations(paths["generations"] / args.run)
    exes = read_executions(paths["executions"] / args.run / "executions.jsonl")
    labels = pd.read_csv(paths["executions"] / args.run / "labels.csv").set_index("question_id")
    folds = pd.read_csv(paths["splits"] / "folds.csv").set_index("question_id")["fold"]

    rows = []
    for qid in sorted(gens):
        g, e = gens[qid], exes[qid]
        one = question_features(qs[qid], {"greedy": None, "candidates": [g["greedy"]]},
                                {"greedy": None, "candidates": [e["greedy"]]}, cfg["selection"]["tie_break"])
        rows.append({"question_id": qid, "db_id": qs[qid].db_id, "fold": int(folds[qid]), **one})
    f1 = pd.DataFrame(rows)
    cols = [c for c in f1.columns if c not in ID_COLUMNS and f1[c].nunique() > 1]  # one-query agreement columns are constant
    y1 = labels.loc[f1.question_id, "greedy_label"].to_numpy()
    pred, _ = lodo_predictions("random_forest", f1[cols], y1, f1.db_id.to_numpy(), seed, cfg["calibration"], TARGET,
                               args.n_jobs)
    f1["p1"], f1["t1"] = pred.p_cal.to_numpy(), pred.threshold.to_numpy()
    gate_dir = (PROJECT_ROOT / "results/canonical/full_v2/gate") if args.run == "full_v2" else paths["results"] / "gate" / args.run
    dec = pd.read_csv(gate_dir / "decisions.csv").set_index("question_id")

    tok1 = {q: gens[q]["greedy"]["n_tokens"] for q in gens}
    tok5 = {q: sum(c["n_tokens"] for c in gens[q]["candidates"]) for q in gens}
    d = f1[["question_id", "db_id", "p1", "t1"]].copy()
    d["greedy_label"], d["label"] = y1, labels.loc[d.question_id, "label"].to_numpy()
    d["gate_serve"] = (dec.loc[d.question_id, "decision"] == "serve").to_numpy()
    d["stage1_serve"] = d.p1 >= d.t1
    d["serve"] = d.stage1_serve | d.gate_serve
    d["correct_if_served"] = np.where(d.stage1_serve, d.greedy_label, d.label)
    d["tokens_adaptive"] = [tok1[q] + (0 if s else tok5[q]) for q, s in zip(d.question_id, d.stage1_serve)]
    d["tokens_always6"] = [tok1[q] + tok5[q] for q in d.question_id]

    def summary(serve: pd.Series, correct: pd.Series, tokens: pd.Series, queries: int) -> dict:
        return {"coverage": serve.mean(), "served_error": 1 - correct[serve].mean(), "answered": int(serve.sum()),
                "wrong": int((serve & (correct == 0)).sum()), "generated_tokens": int(tokens.sum()),
                "queries_generated": queries}

    n = len(d)
    res = {"always_6_queries": summary(d.gate_serve, d.label, d.tokens_always6, 6 * n),
           "adaptive": summary(d.serve, d.correct_if_served, d.tokens_adaptive, int(n + 5 * (~d.stage1_serve).sum())),
           "stage1_only_greedy": summary(d.stage1_serve, d.greedy_label,
                                         pd.Series([tok1[q] for q in d.question_id]), n)}
    res["stage1_served_share"] = float(d.stage1_serve.mean())
    res["token_saving"] = 1 - res["adaptive"]["generated_tokens"] / res["always_6_queries"]["generated_tokens"]
    per_db = d.groupby("db_id").apply(lambda x: pd.Series({
        "n": len(x), "coverage": x.serve.mean(),
        "served_error": 1 - x.correct_if_served[x.serve].mean() if x.serve.any() else np.nan,
        "stage1_share": x.stage1_serve.mean()}), include_groups=False)
    res["dbs_over_target"] = f"{int((per_db.served_error > TARGET + 1e-9).sum())}/{int(per_db.served_error.notna().sum())}"
    out = paths["results"] / "adaptive" / args.run
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "decisions.csv", index=False)
    per_db.to_csv(out / "per_db.csv")
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
