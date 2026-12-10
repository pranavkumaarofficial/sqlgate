"""Execution features: what happened when the 5 sampled queries ran, and what the served answer looks like.

Inputs are the execution records of Step 3 (see execution/runner.py). Nothing here reads reference answers.
"""

from __future__ import annotations

import math
from typing import Any

SCHEMA_ERRORS = {"no_such_column", "no_such_table", "ambiguous_column"}
TIMEOUT_ERRORS = {"timeout"}


def execution_features(samples: list[dict[str, Any]], served: int | None) -> dict[str, float]:
    """`samples`: execution records of the sampled queries; `served`: index of the served sample or None."""
    n = len(samples)
    ok = [s for s in samples if s["ok"]]
    errors = [s["error_type"] for s in samples if not s["ok"]]
    f = {
        "exec_success_rate": len(ok) / n if n else 0.0,
        "exec_n_schema_errors": sum(e in SCHEMA_ERRORS for e in errors),
        "exec_n_timeouts": sum(e in TIMEOUT_ERRORS for e in errors),
        "exec_n_other_errors": sum(e not in SCHEMA_ERRORS | TIMEOUT_ERRORS for e in errors),
        "exec_empty_rate": sum(s["n_rows"] == 0 for s in ok) / len(ok) if ok else 0.0,
        "exec_log_mean_time": math.log1p(sum(s["elapsed"] for s in ok) / len(ok)) if ok else 0.0,
    }
    s = samples[served] if served is not None else None
    f.update({
        "has_served": int(s is not None),
        "served_empty": int(s is not None and s["n_rows"] == 0),
        "served_log_rows": math.log1p(s["n_rows"]) if s else 0.0,
        "served_n_cols": s["n_cols"] if s else 0,
        "served_single_value": int(s is not None and s["n_rows"] == 1 and s["n_cols"] == 1),
        "served_has_null": int(s is not None and any(v is None for row in s["preview"] for v in row)),
        "served_log_time": math.log1p(s["elapsed"]) if s else 0.0,
    })
    return f
