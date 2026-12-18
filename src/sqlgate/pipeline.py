"""SQLGate for one question: run the candidate queries, pick an answer, score it, decide.

The candidates come from the language model (generation/) or from a saved run (the demo). Nothing here reads
a reference answer. Repair is not part of this path: it has not been evaluated, so an answer the gate does
not trust is withheld.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from sqlgate.data.bird import Question
from sqlgate.decision.gate import SERVE
from sqlgate.execution.executor import ExecutionResult, execute
from sqlgate.execution.runner import execute_question
from sqlgate.features.build import question_features
from sqlgate.selection.selector import Selection, select


class Gate(Protocol):
    serve_threshold: float

    def decide(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class Answer:
    question: str
    served: bool                    # False = SQLGate abstains
    confidence: float               # calibrated P(correct)
    threshold: float                # serve if confidence >= threshold
    sql: str | None                 # the selected query, None if no sample gave a usable result
    result: ExecutionResult | None  # the answer's rows; None unless served, so a withheld answer never leaves here
    selection: Selection
    candidates: list[dict[str, Any]]  # per sample: sql and its execution record (row counts, no rows)
    features: dict[str, Any]


def answer_question(question: str, evidence: str, db_path: Path, generation: dict[str, Any], gate: Gate,
                    timeout: float = 30.0, max_rows: int | None = 500_000,
                    tie_break: str = "highest_mean_logprob",
                    recorded_elapsed: dict[str, Any] | None = None) -> Answer:
    """`generation`: {"greedy": sample, "candidates": [samples]} as saved by generation/generator.py.

    `recorded_elapsed` ({"greedy": s, "candidates": [s, ...]}) replaces the measured run times, which are
    features, so that a replay gives the same confidence on every computer."""
    samples, greedy = generation["candidates"], generation.get("greedy")
    exe = execute_question((0, "", str(db_path), greedy["sql"] if greedy else None, [s["sql"] for s in samples],
                            timeout, max_rows))
    if recorded_elapsed:
        for rec, seconds in zip(exe["candidates"], recorded_elapsed["candidates"], strict=True):
            rec["elapsed"] = seconds
        if exe["greedy"] is not None:
            exe["greedy"]["elapsed"] = recorded_elapsed["greedy"]

    sel = select(samples, exe["candidates"], tie_break=tie_break)
    q = Question(0, "", question, evidence, gold_sql="", difficulty="unknown")
    features = question_features(q, {"greedy": greedy, "candidates": samples}, exe, tie_break)
    p, decision = gate.decide(pd.DataFrame([features]))
    sql = samples[sel.served]["sql"] if sel.served is not None else None
    served = bool(decision[0] == SERVE and sql is not None)
    return Answer(
        question=question,
        served=served,
        confidence=float(p[0]),
        threshold=float(gate.serve_threshold),
        sql=sql,
        result=execute(Path(db_path), sql, timeout=timeout, max_rows=max_rows) if served else None,
        selection=sel,
        candidates=[{"sql": s["sql"], **{k: v for k, v in e.items() if k != "preview"}}
                    for s, e in zip(samples, exe["candidates"], strict=True)],
        features=features,
    )
