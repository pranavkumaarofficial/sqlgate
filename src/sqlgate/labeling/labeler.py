"""Decide whether a query result is the correct answer, the way BIRD scores it.

BIRD's official metric (Execution Accuracy) treats a result as a *set of rows*:
  - row order does not matter
  - duplicate rows do not matter
  - inside a row, column order DOES matter, and values must be exactly equal (1 == 1.0)

`results_match` does that comparison directly. `result_hash` turns a result into a short
fingerprint with the same rule (equal fingerprint <=> results match), so we can store the
reference answers once and never re-run the slow reference queries.

The reference results are used only to make labels and evaluate. Nothing on the inference path
may read them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from sqlgate.execution.executor import ExecutionResult

Row = tuple[Any, ...]


def results_match(a: Iterable[Row], b: Iterable[Row]) -> bool:
    """BIRD-style equality: same set of rows."""
    return set(a) == set(b)


def _canonical(value: Any) -> Any:
    # Python treats 1 == 1.0 (and 0 == -0.0) as equal inside a set, so the fingerprint must too.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def result_hash(rows: Iterable[Row]) -> str:
    """Order- and duplicate-insensitive fingerprint. Equal hashes <=> results_match."""
    canon = {tuple(_canonical(v) for v in row) for row in rows}
    h = hashlib.sha256()
    for r in sorted(repr(row) for row in canon):
        h.update(r.encode("utf-8", errors="surrogatepass"))
        h.update(b"\n")
    return h.hexdigest()[:32]


def label(pred: ExecutionResult, reference: dict[str, Any]) -> int:
    """1 if the predicted result is the reference answer, else 0.

    `reference` is one record from the saved reference results (see `load_reference_results`).
    A query that failed or was cut off at max_rows is never counted as correct.
    """
    if not pred.ok or pred.truncated or not reference["ok"]:
        return 0
    return int(result_hash(pred.rows) == reference["result_hash"])


def label_hash(fingerprint: str | None, reference: dict[str, Any]) -> int:
    """Same as `label`, for a saved fingerprint. None (query failed or was cut off) is never correct."""
    return int(fingerprint is not None and bool(reference["ok"]) and fingerprint == reference["result_hash"])


# ---------- saved reference results ----------


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def reference_record(question_id: int, db_id: str, res: ExecutionResult, preview_rows: int = 10) -> dict[str, Any]:
    """What we store per reference query: a fingerprint plus a small preview for error analysis."""
    return {
        "question_id": question_id,
        "db_id": db_id,
        "ok": res.ok,
        "error": res.error,
        "n_rows": res.n_rows,
        "n_distinct_rows": len(set(res.rows)),
        "n_cols": res.n_cols,
        "columns": res.columns,
        "elapsed": round(res.elapsed, 4),
        "result_hash": result_hash(res.rows) if res.ok else None,
        "preview": [[_jsonable(v) for v in row] for row in res.rows[:preview_rows]],
    }


def load_reference_results(path: Path) -> dict[int, dict[str, Any]]:
    """question_id -> saved reference record."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[rec["question_id"]] = rec
    return out
