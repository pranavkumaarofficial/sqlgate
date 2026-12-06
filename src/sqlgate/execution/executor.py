"""Execute SQL on SQLite in read-only mode with timeouts and row limits.

Every query (reference or generated) goes through `execute()`, which never raises on bad SQL:
it returns an `ExecutionResult` that records success, rows, timing, and a coarse error type.
Those fields later become the execution-based reliability features.

Safety, in layers:
  1. The database file is opened with SQLite's read-only flag.
  2. An authorizer allows only reading (SELECT, reading columns, functions, recursive CTEs).
     This also blocks ATTACH and temp tables, which the read-only flag alone does not.
  3. A progress handler interrupts queries that run past the time limit.

Reproducibility: 39 BIRD reference queries use the current date or time ('now', CURRENT_DATE,
CURRENT_TIMESTAMP), mostly to compute ages. Their answers would change from day to day (one changes
every second). `freeze_time()` replaces those with a fixed moment, FIXED_NOW, before any query runs,
so reference and generated queries all see the same "today" whenever and wherever they run. FIXED_NOW
is noon, so even a time-zone shift ('localtime') stays inside the same year.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlgate.data.bird import connect_readonly

FIXED_NOW = "2026-12-04 12:00:00"

_TIME_PATTERNS = [
    (re.compile(r"""(['"])now\1""", re.IGNORECASE), f"'{FIXED_NOW}'"),
    (re.compile(r"\bCURRENT_TIMESTAMP\b", re.IGNORECASE), f"'{FIXED_NOW}'"),
    (re.compile(r"\bCURRENT_DATE\b", re.IGNORECASE), f"'{FIXED_NOW[:10]}'"),
    (re.compile(r"\bCURRENT_TIME\b", re.IGNORECASE), f"'{FIXED_NOW[11:]}'"),
    # Date functions without a time argument also mean "now": date(), DATETIME() (reference Q1031),
    # julianday(), ... and strftime('%Y') with only a format.
    (re.compile(r"\b(date|time|datetime|julianday|unixepoch)\s*\(\s*\)", re.IGNORECASE),
     lambda m: f"{m.group(1)}('{FIXED_NOW}')"),
    (re.compile(r"\b(strftime)\s*\(\s*('(?:[^']|'')*')\s*\)", re.IGNORECASE),
     lambda m: f"{m.group(1)}({m.group(2)}, '{FIXED_NOW}')"),
]


def freeze_time(sql: str) -> str:
    """Replace references to the current date/time with FIXED_NOW."""
    for pattern, replacement in _TIME_PATTERNS:
        # always a function, so the replacement text is never parsed as a regex template
        sql = pattern.sub(replacement if callable(replacement) else (lambda _, r=replacement: r), sql)
    return sql


_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}

# Coarse error categories, matched on SQLite's message text (checked in order).
_ERROR_PATTERNS = [
    ("timeout", ("interrupted",)),
    ("blocked", ("not authorized", "prohibited", "readonly", "read-only")),
    ("syntax", ("syntax error", "incomplete input", "unrecognized token")),
    ("no_such_table", ("no such table",)),
    ("no_such_column", ("no such column",)),
    ("ambiguous_column", ("ambiguous column",)),
    ("function", ("no such function", "wrong number of arguments", "misuse of")),
    ("multiple_statements", ("one statement at a time",)),
]


@dataclass
class ExecutionResult:
    ok: bool
    rows: list[tuple[Any, ...]] = field(default_factory=list)  # at most max_rows rows
    columns: list[str] = field(default_factory=list)
    n_rows: int = 0               # rows fetched (== len(rows))
    truncated: bool = False       # True if the query had more than max_rows rows
    elapsed: float = 0.0          # seconds, including fetching
    error: str | None = None      # SQLite's error message
    error_type: str | None = None # one of the _ERROR_PATTERNS keys, "empty_sql", or "other"

    @property
    def n_cols(self) -> int:
        return len(self.columns)

    @property
    def is_empty(self) -> bool:
        return self.ok and self.n_rows == 0


def classify_error(message: str) -> str:
    msg = message.lower()
    for name, needles in _ERROR_PATTERNS:
        if any(n in msg for n in needles):
            return name
    return "other"


def _authorizer(action: int, *_args: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def execute(db_path: Path, sql: str, timeout: float = 30.0, max_rows: int | None = 500_000) -> ExecutionResult:
    """Run one SQL statement read-only. Never raises for SQL problems."""
    sql = (sql or "").strip()
    if not sql:
        return ExecutionResult(ok=False, error="empty SQL", error_type="empty_sql")

    con = connect_readonly(Path(db_path))
    # Some BIRD text values are not valid UTF-8; keep them instead of failing the whole query.
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    con.set_authorizer(_authorizer)
    start = time.perf_counter()
    deadline = start + timeout
    con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 1000)

    try:
        cur = con.execute(freeze_time(sql))
        columns = [d[0] for d in (cur.description or [])]
        rows: list[tuple[Any, ...]] = []
        truncated = False
        while True:
            batch = cur.fetchmany(10_000)
            if not batch:
                break
            rows.extend(batch)
            if max_rows is not None and len(rows) > max_rows:
                rows = rows[:max_rows]
                truncated = True
                break
        return ExecutionResult(
            ok=True,
            rows=rows,
            columns=columns,
            n_rows=len(rows),
            truncated=truncated,
            elapsed=time.perf_counter() - start,
        )
    except Exception as e:  # sqlite3.Error, plus odd cases such as OverflowError on huge ints
        return ExecutionResult(
            ok=False,
            elapsed=time.perf_counter() - start,
            error=f"{type(e).__name__}: {e}",
            error_type=classify_error(str(e)),
        )
    finally:
        con.close()
