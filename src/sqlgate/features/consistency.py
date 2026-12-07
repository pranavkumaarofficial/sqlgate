"""Question-SQL fit: does the served query contain what the question and the evidence ask for?

Uses only the question text, the BIRD evidence (both given to the model, so available at inference)
and the served SQL. Each `fit_*_missing` flag is 1 when the question asks for something the SQL lacks.
"""

from __future__ import annotations

import re
from typing import Any

_Q = {
    "count": re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b", re.I),
    "group": re.compile(r"\b(per|each|every|for each|by each)\b", re.I),
    "superlative": re.compile(r"\b(highest|lowest|most|least|top|best|worst|largest|smallest|biggest|"
                              r"maximum|minimum|max|min|oldest|youngest|earliest|latest|first|last)\b", re.I),
    "percent": re.compile(r"\b(percent|percentage|ratio|rate|proportion)\b|%", re.I),
    "average": re.compile(r"\b(average|avg|mean)\b", re.I),
    "distinct": re.compile(r"\b(different|distinct|unique)\b", re.I),
}
_SQL = {
    "count": re.compile(r"\bcount\s*\(", re.I),
    "group": re.compile(r"\bgroup\s+by\b|\bover\s*\(", re.I),
    "superlative": re.compile(r"\border\s+by\b|\bmax\s*\(|\bmin\s*\(", re.I),
    "percent": re.compile(r"/", re.I),
    "average": re.compile(r"\bavg\s*\(|/", re.I),
    "distinct": re.compile(r"\bdistinct\b|\bgroup\s+by\b", re.I),
}
_LITERAL = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def consistency_features(question: str, evidence: str, sql: str) -> dict[str, Any]:
    sql = sql or ""
    f: dict[str, Any] = {}
    for k, pattern in _Q.items():
        asks = bool(pattern.search(question))
        f[f"fit_asks_{k}"] = int(asks)
        f[f"fit_{k}_missing"] = int(asks and not _SQL[k].search(sql))

    # Values the evidence spells out ('Blue', "2010") should appear in the SQL with the same spelling.
    lits = [a or b for a, b in _LITERAL.findall(evidence or "")]
    lits = [x.strip() for x in lits if x.strip()]
    exact = sum(x in sql for x in lits)
    case_only = sum(x not in sql and x.lower() in sql.lower() for x in lits)
    f["fit_ev_n_literals"] = len(lits)
    f["fit_ev_literal_coverage"] = exact / len(lits) if lits else 1.0
    f["fit_ev_case_mismatch"] = case_only
    f["fit_has_evidence"] = int(bool((evidence or "").strip()))
    f["fit_q_n_words"] = len(question.split())
    return f
