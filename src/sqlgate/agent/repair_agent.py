"""Bounded repair: show the model its earlier attempts and what went wrong, and ask again (Step 7).

One repair round, for each question the gate did not serve:

  1. summarise the earlier attempts: the distinct outcomes of the 5 samples (error, empty, or the
     result's shape and first rows), most-voted first, with one SQL per outcome;
  2. diagnose with the read-only tools (tools.py): closest real names for a missing column or table,
     where a quoted value actually occurs (and in what case), integer division, extra columns,
     NULLs, disagreement between samples, and BIRD's notes on the columns the query uses;
  3. build a repair prompt: the same schema / hint / question as the first prompt (so vLLM's prefix
     cache still applies), then the attempts and the checks.

The repair prompt is then run exactly like the first generation (5 samples + 1 greedy query), so the
repaired answer gets the same features and the same gate re-checks it. This is the "re-sample around
the repair" option for the problem that a single repaired query has no agreement features
(CLAUDE.md §8). A round is bounded (one generation per question); `agent.max_repair_attempts` caps
the number of rounds.

Inputs are only what SQLGate has at inference time: question, hint, schema, database, and the
earlier generation and execution records. Never the gold SQL, reference answers or labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlgate.agent.tools import SchemaTools, missing_name, referenced
from sqlgate.data.bird import Question
from sqlgate.features.structure import structure_features
from sqlgate.generation.prompts import SYSTEM_PROMPT, PromptBuilder
from sqlgate.selection.selector import mean_logprob, select

REPAIR_PROMPT_VERSION = "repair-r1"
MAX_SQL_CHARS = 800
MAX_CELL_CHARS = 60
MAX_COLUMN_NOTES = 8

REPAIR_SYSTEM_PROMPT = SYSTEM_PROMPT + (
    "\n- Earlier attempts at this question and checks on them are shown. Fix what is wrong; if an "
    "earlier query is already right, return it unchanged."
)

REPAIR_INSTRUCTION = ("Write a corrected SQLite query for the question. "
                      "Return one SQLite query in a ```sql code block.")


@dataclass
class Attempt:
    sql: str
    votes: int            # samples (of 5) with this outcome
    outcome: str          # human-readable: error / empty / shape + first rows
    error_type: str | None = None
    error: str | None = None
    n_rows: int = 0
    n_cols: int = 0
    preview: list[list[Any]] = field(default_factory=list)


@dataclass
class RepairContext:
    attempts: list[Attempt]
    hints: list[str]


def _cell(v: Any) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= MAX_CELL_CHARS else s[:MAX_CELL_CHARS] + "..."


def _outcome(ex: dict[str, Any]) -> str:
    if not ex["ok"]:
        return f"error: {(ex.get('error') or ex.get('error_type') or 'failed').split(': ', 1)[-1]}"
    if ex["n_rows"] == 0:
        return "returned no rows"
    rows = "; ".join("(" + ", ".join(_cell(v) for v in r) + ")" for r in ex.get("preview", []))
    more = " ..." if ex["n_rows"] > len(ex.get("preview", [])) else ""
    return (f"returned {ex['n_rows']} row{'s' * (ex['n_rows'] != 1)} x {ex['n_cols']} "
            f"column{'s' * (ex['n_cols'] != 1)}: {rows}{more}")


def summarise_attempts(gen: dict[str, Any], exe: dict[str, Any], max_attempts: int = 3) -> list[Attempt]:
    """Distinct outcomes of the sampled queries, the served one first, then by votes."""
    samples, execs = gen["candidates"], exe["candidates"]
    sel = select(samples, execs)
    groups: dict[str, list[int]] = {}
    for i, ex in enumerate(execs):
        key = ex["result_hash"] or f"error:{ex.get('error_type')}:{ex.get('error')}"
        if (samples[i].get("sql") or "").strip():
            groups.setdefault(key, []).append(i)
    served_key = execs[sel.served]["result_hash"] if sel.served is not None else None
    order = sorted(groups, key=lambda k: (k != served_key, -len(groups[k])))
    out = []
    for k in order[:max_attempts]:
        best = max(groups[k], key=lambda i: (mean_logprob(samples[i]), -i))
        ex, sql = execs[best], samples[best]["sql"].strip()
        out.append(Attempt(sql[:MAX_SQL_CHARS] + (" ..." if len(sql) > MAX_SQL_CHARS else ""), len(groups[k]),
                           _outcome(ex), ex.get("error_type"), ex.get("error"), ex.get("n_rows", 0),
                           ex.get("n_cols", 0), ex.get("preview") or []))
    return out


def diagnose(q: Question, attempts: list[Attempt], tools: SchemaTools, n_distinct_results: int) -> list[str]:
    """Checks on the earlier attempts, as short sentences for the prompt."""
    hints: list[str] = []
    db = q.db_id
    seen_cols: list[tuple[str, str]] = []
    for a in attempts:
        tables, cols, literals = referenced(a.sql, tools, db)
        for c in cols:
            if c not in seen_cols:
                seen_cols.append(c)
        name = missing_name(a.error)
        if a.error_type == "no_such_column" and name:
            near = tools.closest_columns(db, name)
            hints.append(f"Column {name} does not exist" + (f"; similar columns: {', '.join(near)}." if near else "."))
        elif a.error_type == "no_such_table" and name:
            near = tools.closest_tables(db, name)
            hints.append(f"Table {name} does not exist" + (f"; similar tables: {', '.join(near)}." if near else "."))
        elif a.error_type == "ambiguous_column":
            hints.append(f"{a.error.split(': ', 1)[-1] if a.error else 'A column name'} is ambiguous: "
                         "prefix it with its table alias.")
        elif a.error_type and a.error_type not in ("no_such_column", "no_such_table"):
            hints.append(f"An attempt failed with: {(a.error or a.error_type).split(': ', 1)[-1][:150]}.")
        if a.error_type is None and a.n_rows == 0:
            for lit in literals[:4]:
                hits = tools.find_value(db, lit, tables)
                exact = [h for h in hits if h[2] == lit]
                if hits and not exact:
                    t, c, v = hits[0]
                    hints.append(f"The value '{lit}' is stored as '{v}' (in {t}.{c}).")
                elif not hits and tables:
                    hints.append(f"The value '{lit}' was not found in {', '.join(tables)}.")
        if a.error_type is None and structure_features(a.sql)["sql_int_division"]:
            hints.append("A division has integers on both sides, so SQLite drops the fraction: "
                         "use CAST(... AS REAL) for ratios and percentages.")
        if a.error_type is None and a.n_cols >= 2:
            hints.append(f"An answer has {a.n_cols} columns: return only the columns the question asks for, "
                         "in the order it asks for them.")
        if a.error_type is None and any(v is None for r in a.preview for v in r):
            hints.append("An answer contains NULL values: check whether they should be filtered out.")
    if n_distinct_results >= 2:
        hints.append(f"The 5 samples disagree: they gave {n_distinct_results} different results.")
    notes = [f"{t}.{c}: {d}" for t, c in seen_cols[:MAX_COLUMN_NOTES] if (d := tools.describe(db, t, c))]
    if notes:
        hints.append("Notes on the columns used: " + " / ".join(notes))
    return list(dict.fromkeys(hints))


def build_context(q: Question, gen: dict[str, Any], exe: dict[str, Any], tools: SchemaTools,
                  max_attempts: int = 3) -> RepairContext:
    attempts = summarise_attempts(gen, exe, max_attempts)
    n_results = len({ex["result_hash"] for ex in exe["candidates"] if ex["result_hash"]})
    return RepairContext(attempts, diagnose(q, attempts, tools, n_results))


def repair_messages(base: PromptBuilder, q: Question, ctx: RepairContext) -> list[dict[str, str]]:
    """The first prompt's schema / hint / question, then the attempts and the checks."""
    parts = ["Database schema:", base.schema_text(q.db_id), ""]
    if q.evidence:
        parts.append(f"Hint: {q.evidence}")
    parts.append(f"Question: {q.question}")
    parts.append("")
    if ctx.attempts:
        parts.append("Earlier attempts (from 5 samples):")
        for i, a in enumerate(ctx.attempts, 1):
            parts.append(f"Attempt {i} ({a.votes} of 5 samples):\n```sql\n{a.sql}\n```\n-> {a.outcome}")
        parts.append("")
    else:
        parts.append("Earlier attempts produced no SQL.")
        parts.append("")
    if ctx.hints:
        parts.append("Checks:")
        parts.extend(f"- {h}" for h in ctx.hints)
        parts.append("")
    parts.append(REPAIR_INSTRUCTION)
    return [{"role": "system", "content": REPAIR_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(parts)}]


def shrink(ctx: RepairContext) -> RepairContext | None:
    """A smaller context for a prompt that is too long, or None if it cannot shrink further.
    Order: drop the column notes, then attempts beyond the first, then shorten the SQL shown."""
    notes = [h for h in ctx.hints if h.startswith("Notes on the columns")]
    if notes:
        return RepairContext(ctx.attempts, [h for h in ctx.hints if h not in notes])
    if len(ctx.attempts) > 1:
        return RepairContext(ctx.attempts[:1], ctx.hints)
    if ctx.attempts and len(ctx.attempts[0].sql) > 200:
        a = ctx.attempts[0]
        short = Attempt(a.sql[: len(a.sql) // 2] + " ...", a.votes, a.outcome, a.error_type, a.error, a.n_rows,
                        a.n_cols, a.preview)
        return RepairContext([short], ctx.hints)
    return None


def fit_messages(base: PromptBuilder, q: Question, ctx: RepairContext, count_tokens, limit: int
                 ) -> tuple[list[dict[str, str]], RepairContext, int]:
    """Repair messages within `limit` tokens, shrinking the context as needed. Returns
    (messages, the context used, tokens). May still exceed the limit if the first prompt alone does."""
    msgs = repair_messages(base, q, ctx)
    n = count_tokens(msgs)
    while n > limit and (smaller := shrink(ctx)) is not None:
        ctx = smaller
        msgs = repair_messages(base, q, ctx)
        n = count_tokens(msgs)
    return msgs, ctx, n


class StoredPrompts:
    """Prompt builder for generate_run that serves prompts prepared earlier (question_id -> messages).
    Lets the GPU machine run a repair round from one file, without the executions or the gate."""

    def __init__(self, messages_by_id: dict[int, list[dict[str, str]]]):
        self._m = messages_by_id

    def messages(self, q: Question) -> list[dict[str, str]]:
        return self._m[q.question_id]
