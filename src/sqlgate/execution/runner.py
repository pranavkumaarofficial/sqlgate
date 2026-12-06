"""Run every generated query of a generation run once, read-only, and save what happened (Step 3).

Output: one JSONL line per question, in the same shape as the generation records:
    {question_id, db_id,
     greedy:     {ok, error_type, error, n_rows, n_cols, truncated, elapsed, result_hash, same_sql_as, preview},
     candidates: [5 x the same fields]}

`result_hash` is the BIRD-style fingerprint of the result (see labeling/labeler.py), set only when the
query ran and was not cut off at max_rows, so equal hashes always mean equal answers. Nothing here reads
the reference answers.

A query whose SQL text is identical to an earlier one of the same question is not run again: its record
is a copy, with `same_sql_as` naming the earlier slot ("greedy" or the sample index). Note that `elapsed`
is measured while other queries run in parallel, so it is noisy.

Resumable: questions already in the output file are skipped. The file is on local disk, so it is
appended to directly; a half-written last line from a crash is cut off on restart.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from sqlgate.execution.executor import execute
from sqlgate.generation.generator import repair_tail
from sqlgate.labeling.labeler import result_hash

PREVIEW_ROWS = 3
PREVIEW_CHARS = 100
ERROR_CHARS = 300


def _preview_value(v: Any) -> Any:
    if isinstance(v, bytes):
        return f"<{len(v)} bytes>"
    if isinstance(v, str) and len(v) > PREVIEW_CHARS:
        return v[:PREVIEW_CHARS] + "..."
    return v


def query_record(sql: str, db_path: Path, timeout: float, max_rows: int | None) -> dict[str, Any]:
    """Run one query and keep what later steps need (not the full rows)."""
    res = execute(db_path, sql, timeout=timeout, max_rows=max_rows)
    return {
        "ok": res.ok,
        "error_type": res.error_type,
        "error": res.error[:ERROR_CHARS] if res.error else None,
        "n_rows": res.n_rows,
        "n_cols": res.n_cols,
        "truncated": res.truncated,
        "elapsed": round(res.elapsed, 4),
        "result_hash": result_hash(res.rows) if res.ok and not res.truncated else None,
        "same_sql_as": None,
        "preview": [[_preview_value(v) for v in row] for row in res.rows[:PREVIEW_ROWS]],
    }


def execute_question(job: tuple) -> dict[str, Any]:
    """Run the greedy query and the samples of one question; identical SQL text runs once."""
    question_id, db_id, db_path, greedy_sql, sample_sqls, timeout, max_rows = job
    slots: list[tuple[Any, str | None]] = ([("greedy", greedy_sql)] if greedy_sql is not None else []) + list(
        enumerate(sample_sqls)
    )
    first_slot: dict[str, Any] = {}
    records: dict[Any, dict[str, Any]] = {}
    for slot, sql in slots:
        key = (sql or "").strip()
        if key in first_slot:
            records[slot] = {**records[first_slot[key]], "same_sql_as": first_slot[key]}
        else:
            first_slot[key] = slot
            records[slot] = query_record(sql or "", Path(db_path), timeout, max_rows)
    return {
        "question_id": question_id,
        "db_id": db_id,
        "greedy": records.get("greedy"),
        "candidates": [records[i] for i in range(len(sample_sqls))],
    }


def read_executions(path: Path) -> dict[int, dict[str, Any]]:
    """question_id -> execution record."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a cut-off last line: that question is redone
                out[int(rec["question_id"])] = rec
    return out


def execute_run(
    generations: dict[int, dict[str, Any]],
    db_path_of: Callable[[str], Path],
    out_path: Path,
    timeout: float,
    max_rows: int | None,
    workers: int,
    log: Callable[[str], None] = print,
) -> Path:
    """Execute the queries of every generated question not yet in out_path. Returns out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(out_path)
    done = set(read_executions(out_path)) if out_path.exists() else set()
    todo = sorted((r for q, r in generations.items() if q not in done), key=lambda r: (r["db_id"], r["question_id"]))
    log(f"{len(generations)} questions: {len(generations) - len(todo)} already executed, {len(todo)} to go "
        f"({workers} workers, {timeout:.0f}s limit per query)")

    jobs = [
        (r["question_id"], r["db_id"], str(db_path_of(r["db_id"])),
         r["greedy"]["sql"] if r.get("greedy") else None, [c["sql"] for c in r["candidates"]], timeout, max_rows)
        for r in todo
    ]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool, open(out_path, "a", encoding="utf-8") as f:
        futures = [pool.submit(execute_question, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            f.flush()  # each finished question is saved, so a crash loses only questions still running
            if i % 100 == 0 or i == len(jobs):
                rate = (time.time() - t0) / i
                log(f"  {i}/{len(jobs)} questions ({time.time() - t0:.0f}s, ~{rate * (len(jobs) - i) / 60:.0f} min left)")
    return out_path
