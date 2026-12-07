"""SQL-structure features of the served query, parsed with sqlglot (SQLite dialect).

If the query doesn't parse, `sql_parse_ok` is 0 and the counts are 0.
"""

from __future__ import annotations

import math
from typing import Any

import sqlglot
from sqlglot import exp

_CLAUSES = {
    "sql_has_group_by": exp.Group,
    "sql_has_order_by": exp.Order,
    "sql_has_limit": exp.Limit,
    "sql_has_having": exp.Having,
    "sql_has_distinct": exp.Distinct,
    "sql_has_case": (exp.Case, exp.If),
    "sql_has_cast": exp.Cast,
    "sql_has_like": exp.Like,
    "sql_has_union": exp.Union,
    "sql_has_window": exp.Window,
}

STRUCTURE_COLUMNS = [
    "sql_parse_ok", "sql_log_chars", "sql_n_tables", "sql_n_joins", "sql_n_subqueries", "sql_n_aggregates",
    "sql_n_conditions", "sql_n_select_cols", "sql_n_literals", "sql_int_division", *_CLAUSES,
]


def _is_real(node: exp.Expression) -> bool:
    """True if the expression is clearly non-integer: a CAST to a real type or a decimal literal."""
    for c in node.find_all(exp.Cast):
        if c.to.this in {exp.DataType.Type.FLOAT, exp.DataType.Type.DOUBLE, exp.DataType.Type.DECIMAL}:
            return True
    return any(lit.is_number and "." in lit.this for lit in node.find_all(exp.Literal))


def structure_features(sql: str) -> dict[str, Any]:
    f = dict.fromkeys(STRUCTURE_COLUMNS, 0)
    f["sql_log_chars"] = math.log1p(len(sql or ""))
    try:
        tree = sqlglot.parse_one(sql or "", read="sqlite")
    except Exception:
        return f
    if tree is None:
        return f
    f["sql_parse_ok"] = 1
    f["sql_n_tables"] = len({t.name.lower() for t in tree.find_all(exp.Table)})
    f["sql_n_joins"] = len(list(tree.find_all(exp.Join)))
    f["sql_n_subqueries"] = max(len(list(tree.find_all(exp.Select))) - 1, 0)
    f["sql_n_aggregates"] = len(list(tree.find_all(exp.AggFunc)))
    where = list(tree.find_all(exp.Where)) + list(tree.find_all(exp.Having))
    f["sql_n_conditions"] = sum(1 + len(list(w.find_all(exp.And, exp.Or))) for w in where)
    top = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    f["sql_n_select_cols"] = len(top.expressions) if top is not None else 0
    f["sql_n_literals"] = len(list(tree.find_all(exp.Literal)))
    # SQLite divides integers as integers (COUNT(x) / 12 -> 1). Flag a division where neither side is real.
    f["sql_int_division"] = int(any(not _is_real(d) for d in tree.find_all(exp.Div)))
    for name, kind in _CLAUSES.items():
        f[name] = int(tree.find(*kind) is not None) if isinstance(kind, tuple) else int(tree.find(kind) is not None)
    return f
