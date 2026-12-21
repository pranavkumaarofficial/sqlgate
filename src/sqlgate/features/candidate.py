"""Per-candidate features: one row per sampled query, so a classifier can score each one (Step 7b).

The question-level table (build.py) describes only the majority-vote answer. Here every sampled query
that produced a result gets its own row, built with the same five feature groups, as if that query
were the one served:

  - execution, confidence, SQL structure and question-SQL fit describe this candidate;
  - agreement keeps the question-level columns (how split the 5 samples are) and adds where this
    candidate stands: how many samples share its result, whether it is in the majority group, its
    group's rank, and whether the greedy query agrees with it.

In a pooled run (samples from several models, scripts/17_pool_runs.py) two columns are added: the model
that wrote the candidate (log-probabilities differ in scale between models) and how many of the models
produced the same result. Runs of one model are unchanged.

Only candidates whose query ran and was not cut off get a row: the others have no result to serve.
Same rules as build.py: nothing here reads labels, reference answers, gold SQL or difficulty.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from sqlgate.data.bird import Question
from sqlgate.features.agreement import agreement_features
from sqlgate.features.confidence import confidence_features
from sqlgate.features.consistency import consistency_features
from sqlgate.features.execution import execution_features
from sqlgate.features.structure import structure_features
from sqlgate.selection.selector import select

CANDIDATE_ID_COLUMNS = ["question_id", "db_id", "fold", "candidate"]


def candidate_rows(q: Question, gen: dict[str, Any], exe: dict[str, Any], tie_break: str) -> list[dict[str, Any]]:
    """Feature rows (without IDs) for every candidate of one question that has a result, with its index."""
    samples, sample_execs = gen["candidates"], exe["candidates"]
    sel = select(samples, sample_execs, tie_break=tie_break)
    hashes = [e["result_hash"] for e in sample_execs]
    sizes = {h: hashes.count(h) for h in hashes if h is not None}
    distinct_sizes = sorted(set(sizes.values()), reverse=True)
    greedy_hash = (exe.get("greedy") or {}).get("result_hash")
    question_agree = agreement_features(sel, [s["sql"] for s in samples], exe.get("greedy"))

    rows = []
    for i, h in enumerate(hashes):
        if h is None:
            continue
        sql = samples[i]["sql"]
        row: dict[str, Any] = {"candidate": i}
        row.update(execution_features(sample_execs, i))
        row.update(question_agree)
        row.update({
            "agree_cand_size": sizes[h],
            "agree_cand_share": sizes[h] / len(samples),
            "agree_cand_gap": sel.agreement - sizes[h],
            "agree_cand_rank": distinct_sizes.index(sizes[h]) + 1,
            "agree_cand_is_majority": int(h == sel.result_hash),
            "greedy_agrees": int(greedy_hash is not None and greedy_hash == h),
        })
        if "source_model" in samples[i]:  # pooled runs only (scripts/17_pool_runs.py): which model wrote it
            row["conf_source_model"] = samples[i]["source_model"]
            row["agree_cand_n_models"] = len({s["source_model"] for s, x in zip(samples, hashes) if x == h})
        row.update(confidence_features(samples, gen.get("greedy"), i))
        row.update(structure_features(sql))
        row.update(consistency_features(q.question, q.evidence, sql))
        rows.append(row)
    return rows


def build_candidate_table(
    questions: dict[int, Question],
    generations: dict[int, dict[str, Any]],
    executions: dict[int, dict[str, Any]],
    folds: dict[int, int],
    tie_break: str = "highest_mean_logprob",
) -> pd.DataFrame:
    rows = []
    for qid in sorted(generations):
        q = questions[qid]
        for r in candidate_rows(q, generations[qid], executions[qid], tie_break):
            rows.append({"question_id": qid, "db_id": q.db_id, "fold": folds[qid], **r})
    if not rows:  # no candidate ran in any question
        return pd.DataFrame(columns=CANDIDATE_ID_COLUMNS)
    df = pd.DataFrame(rows)
    return df[CANDIDATE_ID_COLUMNS + [c for c in df.columns if c not in CANDIDATE_ID_COLUMNS]]
