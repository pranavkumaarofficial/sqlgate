"""Agent tools: schema inspection, value lookup, column descriptions, SQL inspection (Step 7).

All read-only: they look at the schema, BIRD's column descriptions and the database itself through
a read-only connection. None of them reads gold SQL, reference answers or labels.

The repair agent calls them deterministically (repair_agent.diagnose decides which, from what went
wrong), rather than letting the 7B model choose tools: a small model is unreliable at tool calls,
and a fixed procedure is reproducible.
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache

import sqlglot
from sqlglot import exp

from sqlgate.data.bird import BirdDataset, connect_readonly, quote_ident

MAX_NOTE_CHARS = 200


class SchemaTools:
    def __init__(self, ds: BirdDataset):
        self.ds = ds

    # ---------- schema ----------

    @lru_cache(maxsize=None)
    def tables(self, db_id: str) -> tuple[str, ...]:
        return tuple(t.name for t in self.ds.schema(db_id).tables)

    @lru_cache(maxsize=None)
    def columns(self, db_id: str, table: str) -> tuple[str, ...]:
        for t in self.ds.schema(db_id).tables:
            if t.name.lower() == table.lower():
                return tuple(c.name for c in t.columns)
        return ()

    def find_table(self, db_id: str, name: str) -> str | None:
        """The table's name as in the database, matched case-insensitively."""
        return next((t for t in self.tables(db_id) if t.lower() == name.lower()), None)

    def closest_columns(self, db_id: str, name: str, n: int = 3, min_ratio: float = 0.6) -> list[str]:
        """Column names most similar to `name`, as table.column, from every table of the database
        (the right table is often one the query did not use)."""
        name = name.split(".")[-1].strip("`\"[]").lower()
        if len(name) < 3:
            return []
        pool = {f"{t}.{c}": c.lower() for t in self.tables(db_id) for c in self.columns(db_id, t)}
        ratio = {k: difflib.SequenceMatcher(None, name, v).ratio() for k, v in pool.items()}
        return [k for k in sorted(pool, key=lambda k: -ratio[k])[:n] if ratio[k] >= min_ratio]

    def closest_tables(self, db_id: str, name: str, n: int = 3) -> list[str]:
        return difflib.get_close_matches(name.strip("`\"[]"), self.tables(db_id), n=n, cutoff=0.5)

    # ---------- descriptions ----------

    def describe(self, db_id: str, table: str, column: str) -> str | None:
        """BIRD's description of a column, trimmed (None if there is nothing useful)."""
        rows = self.ds.descriptions(db_id).get(self.find_table(db_id, table) or table, [])
        d = next((r for r in rows if r.column.lower() == column.lower()), None)
        if d is None:
            return None
        parts = [p for p in (d.full_name if d.full_name.lower() != d.column.lower() else "", d.description,
                             d.value_description)
                 if p and p.lower() not in ("", "none", column.lower(), d.column.lower())]
        text = " ".join(" | ".join(dict.fromkeys(parts)).split())
        return text[:MAX_NOTE_CHARS] + ("..." if len(text) > MAX_NOTE_CHARS else "") if text else None

    # ---------- values ----------

    def find_value(self, db_id: str, value: str, tables: list[str], limit: int = 3) -> list[tuple[str, str, str]]:
        """Text columns of `tables` that contain `value` ignoring case: (table, column, value as stored)."""
        found = []
        con = connect_readonly(self.ds.db_path(db_id))
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        try:
            for t in tables:
                for c in self.ds.schema(db_id).table(t).columns:
                    if c.type and not any(k in c.type.upper() for k in ("CHAR", "TEXT", "CLOB")):
                        continue
                    row = con.execute(f"SELECT {quote_ident(c.name)} FROM {quote_ident(t)} "
                                      f"WHERE {quote_ident(c.name)} = ? COLLATE NOCASE LIMIT 1", (value,)).fetchone()
                    if row is not None:
                        found.append((t, c.name, row[0]))
                        if len(found) >= limit:
                            return found
        finally:
            con.close()
        return found


# ---------- SQL inspection ----------

_MSG_NAME = re.compile(r"no such (?:column|table): (.+?)\s*$", re.IGNORECASE)  # names may contain spaces


def missing_name(error: str | None) -> str | None:
    """The name in SQLite's "no such column: X" / "no such table: X" message."""
    m = _MSG_NAME.search(error or "")
    return m.group(1) if m else None


def referenced(sql: str, tools: SchemaTools, db_id: str) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """(tables, (table, column) pairs, string literals) used by a query, with aliases resolved.
    A column whose table can't be resolved is matched to the first referenced table that has it."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return [], [], []
    alias, tables = {}, []
    for t in tree.find_all(exp.Table):
        real = tools.find_table(db_id, t.name)
        if real:
            alias[(t.alias_or_name or t.name).lower()] = real
            alias[t.name.lower()] = real
            if real not in tables:
                tables.append(real)
    cols = []
    for c in tree.find_all(exp.Column):
        t = alias.get((c.table or "").lower())
        if t is None:
            t = next((tb for tb in tables if c.name.lower() in (x.lower() for x in tools.columns(db_id, tb))), None)
        if t and (t, c.name) not in cols and c.name.lower() in (x.lower() for x in tools.columns(db_id, t)):
            cols.append((t, c.name))
    literals = list(dict.fromkeys(lit.this for lit in tree.find_all(exp.Literal) if lit.is_string))
    return tables, cols, literals
