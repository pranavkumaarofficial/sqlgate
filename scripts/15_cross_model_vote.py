"""Accuracy experiment: majority vote over the samples of several models together.

    python scripts/15_cross_model_vote.py

Each model contributes its 5 samples. Samples vote with their execution result, as in Step 3 (only samples
that ran and were not cut off vote). Ties go to the group whose first vote comes from the model listed first
in the set; log-probabilities are not used because they are not comparable across models.

The sets are fixed here, before looking at the results, by size and availability only:
  largest3   the three largest models
  all_new    every hosted model
No set is chosen by its accuracy. Single-model rows use the same rule on that model alone.
Writes results/models/cross_model_vote.csv.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import pandas as pd

from sqlgate.config import PROJECT_ROOT, load_config
from sqlgate.execution.runner import read_executions
from sqlgate.labeling.labeler import label_hash, load_reference_results

SETS = {
    "largest3": ["qwen35_397b", "gptoss_120b", "deepseek_v41_flash"],
    "all_new": ["qwen35_397b", "gptoss_120b", "deepseek_v41_flash", "qwen38_27b", "qwen4_35b_a3b",
                "qwen36_35b_a3b", "qwen35_9b", "qwen35_4b"],
}


def vote(execs: list[dict]) -> str | None:
    """execs: one execution record per model, in priority order. Returns the winning result hash."""
    counts: dict[str, int] = defaultdict(int)
    first: dict[str, int] = {}
    pos = 0
    for rec in execs:
        for c in rec["candidates"]:
            h = c["result_hash"]
            if h is not None:
                counts[h] += 1
                first.setdefault(h, pos)
            pos += 1
    if not counts:
        return None
    return max(counts, key=lambda h: (counts[h], -first[h]))


def main() -> int:
    cfg = load_config()
    refs = load_reference_results(cfg["paths"]["reference"] / "gold_results.jsonl")
    runs = sorted({r for s in SETS.values() for r in s} | {"full_v2"})
    ex = {}
    for r in runs:
        p = cfg["paths"]["executions"] / r / "executions.jsonl"
        if p.exists():
            e = read_executions(p)
            if len(e) == len(refs):
                ex[r] = e
    rows = []
    for name, members in [(r, [r]) for r in ex] + [(k, v) for k, v in SETS.items()]:
        if not all(m in ex for m in members):
            print(f"skip {name}: missing {[m for m in members if m not in ex]}")
            continue
        correct = [label_hash(vote([ex[m][q] for m in members]), refs[q]) for q in refs]
        anyc = [int(any(label_hash(c["result_hash"], refs[q]) for m in members for c in ex[m][q]["candidates"])) for q in refs]
        rows.append({"set": name, "models": "+".join(members), "n_samples": 5 * len(members),
                     "majority_acc": sum(correct) / len(refs), "any_correct": sum(anyc) / len(refs)})
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "results/models"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cross_model_vote.csv", index=False)
    print(df.to_string(index=False, formatters={"majority_acc": "{:.1%}".format, "any_correct": "{:.1%}".format}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
