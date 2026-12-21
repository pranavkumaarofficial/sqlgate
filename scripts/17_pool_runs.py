"""Pool the samples of several models into one run, for candidate selection across models (E6 pooled).

    python scripts/17_pool_runs.py --name pool_q36_q38 --runs qwen36_35b_a3b qwen38_27b

Each question gets the 5 samples of every listed model, in the listed order, with `source_model` = the model's
position in the list. The greedy query is the first model's. Generation and execution records are copied
as saved: nothing is generated or executed again. Then run the usual steps on the pooled run:

    python scripts/05_execute_and_label.py --run pool_q36_q38      # nothing to execute; selects and labels
    python scripts/06_extract_features.py --run pool_q36_q38
    python scripts/06b_candidate_features.py --run pool_q36_q38
    python scripts/07_train_classifiers.py --run pool_q36_q38
    python scripts/07b_decision_gate.py --run pool_q36_q38
    python scripts/07e_candidate_selection.py --run pool_q36_q38

The pool is fixed before running. The question-level majority vote pools all samples; its tie-break by
log-probability compares models on different scales, so the per-candidate classifier (07e) is the main result.
"""

from __future__ import annotations

import argparse
import json
import sys

from sqlgate.config import load_config
from sqlgate.execution.runner import read_executions
from sqlgate.generation.generator import read_generations, write_atomic


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    cfg = load_config()
    gens = [read_generations(cfg["paths"]["generations"] / r) for r in args.runs]
    exes = [read_executions(cfg["paths"]["executions"] / r / "executions.jsonl") for r in args.runs]
    qids = sorted(gens[0])
    if any(set(g) != set(qids) or set(e) != set(qids) for g, e in zip(gens, exes)):
        sys.exit("every run must have generations and executions for the same questions")
    gen_lines, exe_lines = [], []
    for q in qids:
        cands, ex = [], []
        for k, (g, e) in enumerate(zip(gens, exes)):
            cands += [{**c, "source_model": k} for c in g[q]["candidates"]]
            ex += [{**c, "same_sql_as": None} for c in e[q]["candidates"]]
        gen_lines.append(json.dumps({**gens[0][q], "candidates": cands}, ensure_ascii=False) + "\n")
        exe_lines.append(json.dumps({**exes[0][q], "candidates": ex}, ensure_ascii=False) + "\n")
    gdir, edir = cfg["paths"]["generations"] / args.name, cfg["paths"]["executions"] / args.name
    gdir.mkdir(parents=True, exist_ok=True)
    edir.mkdir(parents=True, exist_ok=True)
    write_atomic(gdir / "candidates.jsonl", "".join(gen_lines))
    write_atomic(edir / "executions.jsonl", "".join(exe_lines))
    metas = [json.loads((cfg["paths"]["generations"] / r / "meta.json").read_text()) for r in args.runs]
    write_atomic(gdir / "meta.json", json.dumps({"pooled_from": args.runs, "source_settings": metas}, indent=2))
    print(f"{len(qids)} questions, {sum(len(g[qids[0]]['candidates']) for g in gens)} samples each -> {gdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
