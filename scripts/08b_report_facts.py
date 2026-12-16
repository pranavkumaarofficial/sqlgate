"""Facts in the report that do not come from the experiments: dataset, prompts, generation,
execution, and two calibration remarks (Step 8b).

    python scripts/08b_report_facts.py                  # needs Steps 1 and 2 (BIRD data, data-full_v2)
    python scripts/08b_report_facts.py --old-gold       # also re-runs the 2024 reference queries (minutes)

Writes results/canonical/<run>_facts/facts.json, and repair_prompts.json from the summary of
`07c_repair.py prepare` if it has been run. Analysis only: it reads gold SQL and labels.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.execution.executor import execute, freeze_time
from sqlgate.execution.runner import read_executions
from sqlgate.features.build import ID_COLUMNS
from sqlgate.generation.generator import read_generations
from sqlgate.generation.prompts import PromptBuilder
from sqlgate.labeling.labeler import label_hash, load_reference_results, result_hash
from sqlgate.models.calibration import fit_calibrator
from sqlgate.models.classifiers import make_classifier
from sqlgate.models.evaluate import metrics
from sqlgate.models.train import lodo_predictions


def repair_prompt_facts(summary: str) -> dict:
    """What `07c_repair.py prepare` reported, as numbers."""
    m = re.search(r"Prompt tokens: median (\d+), max (\d+) \(limit (\d+).*shortened to fit: (\d+); still over: (\d+)", summary)
    return {"prompts": int(re.search(r": (\d+) questions from", summary)[1]),
            **dict(zip(["median_tokens", "max_tokens", "limit_tokens", "shortened", "over_limit"], map(int, m.groups()))),
            "checks": {k: int(n) for n, k in re.findall(r"^ +(\d+)  (.+)$", summary, re.M)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="full_v2")
    parser.add_argument("--old-gold", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    paths, seed = cfg["paths"], cfg["seed"]
    ds = BirdDataset.from_config(cfg)
    qs = ds.questions()
    labels = pd.read_csv(paths["executions"] / args.run / "labels.csv").set_index("question_id")
    sel = pd.read_csv(paths["executions"] / args.run / "selection.csv").set_index("question_id")
    execs = read_executions(paths["executions"] / args.run / "executions.jsonl")
    gens = read_generations(paths["generations"] / args.run / "candidates.jsonl")
    gold = pd.read_json(paths["reference"] / "gold_results.jsonl", lines=True).set_index("question_id")
    refs = load_reference_results(paths["reference"] / "gold_results.jsonl")
    facts: dict = {}

    meta = pd.DataFrame([{"question_id": q.question_id, "db_id": q.db_id, "difficulty": q.difficulty} for q in qs]).set_index("question_id")
    facts["questions"] = len(qs)
    facts["difficulty"] = meta["difficulty"].value_counts().to_dict()
    facts["per_db"] = {db: {"n": len(d), **d["difficulty"].value_counts().to_dict(), "majority_accuracy": float(labels.loc[d.index, "label"].mean())}
                       for db, d in meta.groupby("db_id")}
    facts["gold"] = {"empty": int((gold["n_rows"] == 0).sum()), "single_value": float(((gold["n_rows"] == 1) & (gold["n_cols"] == 1)).mean()),
                     "uses_join": float(np.mean([" join " in " ".join(q.gold_sql.lower().split()) for q in qs])),
                     "uses_current_time": int(sum(freeze_time(q.gold_sql) != q.gold_sql for q in qs)),
                     "slowest_seconds": float(gold["elapsed"].max())}

    acc = {"all": labels, **{k: labels.loc[d.index] for k, d in meta.groupby("difficulty")}}
    facts["accuracy"] = {k: {"n": len(d), "greedy": float(d["greedy_label"].mean()), "majority": float(d["label"].mean()),
                             "oracle": float(d["any_label"].mean())} for k, d in acc.items()}
    facts["by_agreement"] = {int(k): {"n": len(d), "accuracy": float(labels.loc[d.index, "label"].mean())} for k, d in sel.groupby("agreement")}
    runs = [e for x in execs.values() for e in [x["greedy"], *x["candidates"]]]
    facts["execution"] = {"queries": len(runs), "failed": sum(not e["ok"] for e in runs),
                          "errors": dict(Counter(e["error_type"] for e in runs if not e["ok"]).most_common())}
    empty = sel.index[sel["served_empty"] == 1]
    facts["served_empty"] = {"n": len(empty), "correct": int(labels.loc[empty, "label"].sum())}

    gen_meta = json.loads((paths["generations"] / args.run / "meta.json").read_text())
    batches = [json.loads(x) for x in (paths["generations"] / args.run / "batches.jsonl").read_text().splitlines() if x.strip()]
    facts["generation"] = {"questions": len(gens), "minutes": sum(b["seconds"] for b in batches) / 60, "gpu": gen_meta["environment"]["gpu"],
                           "vllm": gen_meta["environment"]["vllm_version"]}
    x = gens[721]
    facts["question_721"] = {"correct": sum(label_hash(e["result_hash"], refs[721]) for e in [execs[721]["greedy"], *execs[721]["candidates"]]),
                             "same_sql_as_greedy": sum(" ".join(c["sql"].split()) == " ".join(x["greedy"]["sql"].split()) for c in x["candidates"])}
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(cfg["generation"]["model"].removesuffix("-AWQ"))
        g = cfg["generation"]["prompt"]
        pb = PromptBuilder(ds, n_examples=g["n_examples"], max_value_len=g["max_value_len"])
        chat = lambda m: "".join(f"<|im_start|>{a['role']}\n{a['content']}<|im_end|>\n" for a in m) + "<|im_start|>assistant\n"  # noqa: E731
        n = [len(tok.encode(chat(pb.messages(q))).ids) for q in qs]
        facts["prompt_tokens"] = {"median": statistics.median(n), "max": max(n)}
    except Exception as e:  # no tokenizer or no network
        print(f"prompt token counts skipped ({type(e).__name__})")

    feats = pd.read_csv(paths["features"] / args.run / "features.csv")
    X, y, dbs = feats.drop(columns=ID_COLUMNS), labels.loc[feats["question_id"], "label"].to_numpy(), feats["db_id"].to_numpy()
    nb, _ = lodo_predictions("naive_bayes", X, y, dbs, seed)
    # the same Naive Bayes, Platt-scaled on its probabilities instead of asinh(log-odds)
    from sklearn.base import clone
    from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_predict

    on_p = np.empty(len(y))
    for db in sorted(set(dbs)):
        tr, te = np.flatnonzero(dbs != db), np.flatnonzero(dbs == db)
        est, grid = make_classifier("naive_bayes", seed)
        best = GridSearchCV(est, grid, cv=LeaveOneGroupOut(), scoring="roc_auc", refit=False).fit(X.iloc[tr], y[tr], groups=dbs[tr]).best_params_
        est = clone(est).set_params(**best)
        oof = cross_val_predict(clone(est), X.iloc[tr], y[tr], groups=dbs[tr], cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
        on_p[te] = fit_calibrator(oof, y[tr])(est.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1])
    facts["naive_bayes"] = {"share_probability_exactly_0_or_1": float(nb["p_raw"].isin([0.0, 1.0]).mean()),
                            "auc_calibrated_on_log_odds": float(roc_auc_score(y, nb["p_cal"])),
                            "auc_calibrated_on_probabilities": float(roc_auc_score(y, on_p))}
    facts["isotonic"] = {}
    for m in ("logistic_regression", "random_forest"):
        d, _ = lodo_predictions(m, X, y, dbs, seed, "isotonic")
        s = (d["p_cal"] >= d["threshold"]).to_numpy()
        facts["isotonic"][m] = {"roc_auc": metrics(y, d["p_cal"])["roc_auc"], "coverage": float(s.mean()), "served_error": float(1 - y[s].mean())}

    if args.old_gold:
        old = {r["question_id"]: r for r in json.loads((paths["bird_root"] / "dev_20240627" / "dev.json").read_text(encoding="utf-8"))}
        norm = lambda s: " ".join(s.strip().rstrip(";").split())  # noqa: E731
        changed = [q for q in qs if norm(old[q.question_id]["SQL"]) != norm(q.gold_sql)]
        differs = 0
        for q in changed:
            r = execute(ds.db_path(q.db_id), old[q.question_id]["SQL"], timeout=300)
            differs += not r.ok or label_hash(result_hash(r.rows), refs[q.question_id]) == 0
        facts["cleaned_release"] = {"changed_queries": len(changed), "different_answer": int(differs)}

    out = paths["results"] / "canonical" / f"{args.run}_facts"
    out.mkdir(parents=True, exist_ok=True)
    (out / "facts.json").write_text(json.dumps(facts, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    rep = paths["repair"] / "repair_r1" / "summary.txt"
    if rep.exists():
        (out / "repair_prompts.json").write_text(json.dumps(repair_prompt_facts(rep.read_text(encoding="utf-8")), indent=2) + "\n",
                                                 encoding="utf-8", newline="\n")
    print(json.dumps(facts, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
