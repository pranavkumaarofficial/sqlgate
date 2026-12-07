"""Assemble all feature groups into one table, one row per question (Step 4).

Inputs are only what SQLGate has at inference time: the question and its evidence, the generated
queries (with log-probabilities) and their execution records. The reference answers, the gold SQL,
the labels and the difficulty are never read here. `db_id` and `fold` are kept as ID columns for
splitting; they are not features.

The served answer is re-selected with the Step 3 selector (deterministic), so it is the same as in
selection.csv.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from sqlgate.data.bird import Question
from sqlgate.features.agreement import agreement_features
from sqlgate.features.confidence import confidence_features, reference_index
from sqlgate.features.consistency import consistency_features
from sqlgate.features.execution import execution_features
from sqlgate.features.structure import structure_features
from sqlgate.selection.selector import select

ID_COLUMNS = ["question_id", "db_id", "fold"]

# Prefix of each group's columns. Used for the feature-group ablation (Experiment 2).
GROUP_PREFIXES = {
    "execution": ("exec_", "has_served", "served_"),
    "agreement": ("agree_", "greedy_", "sql_n_distinct"),
    "confidence": ("conf_",),
    "structure": ("sql_",),
    "consistency": ("fit_",),
}


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {g: [] for g in GROUP_PREFIXES}
    for c in columns:
        if c in ID_COLUMNS:
            continue
        # sql_n_distinct belongs to agreement although it starts with "sql_": check exact names first
        g = next((g for g, ps in GROUP_PREFIXES.items() if c in ps), None) or next(
            (g for g, ps in GROUP_PREFIXES.items() if any(c.startswith(p) for p in ps)), None)
        if g is None:
            raise ValueError(f"feature {c!r} belongs to no group")
        groups[g].append(c)
    return groups


def question_features(q: Question, gen: dict[str, Any], exe: dict[str, Any], tie_break: str) -> dict[str, Any]:
    samples, sample_execs = gen["candidates"], exe["candidates"]
    sel = select(samples, sample_execs, tie_break=tie_break)
    served_sql = samples[reference_index(samples, sel.served)]["sql"]
    row: dict[str, Any] = {}
    row.update(execution_features(sample_execs, sel.served))
    row.update(agreement_features(sel, [s["sql"] for s in samples], exe.get("greedy")))
    row.update(confidence_features(samples, gen.get("greedy"), sel.served))
    row.update(structure_features(served_sql))
    row.update(consistency_features(q.question, q.evidence, served_sql))
    return row


def build_feature_table(
    questions: dict[int, Question],
    generations: dict[int, dict[str, Any]],
    executions: dict[int, dict[str, Any]],
    folds: dict[int, int],
    tie_break: str = "highest_mean_logprob",
) -> pd.DataFrame:
    rows = []
    for qid in sorted(generations):
        q = questions[qid]
        row = {"question_id": qid, "db_id": q.db_id, "fold": folds[qid]}
        row.update(question_features(q, generations[qid], executions[qid], tie_break))
        rows.append(row)
    return pd.DataFrame(rows)
