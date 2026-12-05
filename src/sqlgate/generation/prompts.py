"""Build the model's input (prompt) and read the SQL back out of its output.

Prompt layout (chat messages):
    system: fixed instructions
    user:   Database schema:            <- identical for every question on the same database,
            CREATE TABLE ...               so vLLM's prefix cache processes it only once per database
            Hint: <evidence>            <- question-specific part comes last
            Question: <question>
            Return one SQLite query ...

What goes in: tables, columns, types, keys, a few example values per column, the hint and the question.
What stays out: the reference SQL (never), difficulty (never), and the long column descriptions
(the repair agent looks those up only when it needs them).

Changing anything that alters the prompt text means bumping PROMPT_VERSION.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from sqlgate.data.bird import BirdDataset, Question, Table

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a database schema, an optional hint, and a question, "
    "write one SQLite query that answers the question.\n"
    "- Use only tables and columns that exist in the schema.\n"
    "- Quote names that contain spaces or symbols with backticks.\n"
    "- Return only the needed columns, in the order the question asks for them.\n"
    "- Reply with the SQL in a single ```sql code block and nothing else."
)

FINAL_INSTRUCTION = "Return one SQLite query in a ```sql code block."

_SIMPLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RESERVED = {
    "abort", "action", "add", "all", "alter", "and", "as", "asc", "between", "by", "case", "check",
    "collate", "column", "constraint", "create", "cross", "current", "date", "default", "delete",
    "desc", "distinct", "drop", "else", "end", "except", "exists", "foreign", "from", "full",
    "group", "having", "in", "index", "inner", "insert", "intersect", "into", "is", "join", "key",
    "left", "like", "limit", "match", "natural", "not", "null", "of", "offset", "on", "or",
    "order", "outer", "primary", "references", "right", "select", "set", "table", "then", "time",
    "to", "union", "unique", "update", "using", "values", "when", "where", "with",
}


def ident(name: str) -> str:
    """Write a table/column name so SQLite accepts it: bare if simple, else in backticks."""
    if _SIMPLE_NAME.fullmatch(name) and name.lower() not in _RESERVED:
        return name
    return "`" + name.replace("`", "``") + "`"


def sql_literal(value: Any, max_len: int | None = None) -> str:
    """Write an example value as SQL. A cut-off string gets '...' *outside* the quotes,
    so the model doesn't mistake the shortened text for a real value. Line breaks become spaces:
    examples sit in a `--` comment, and a line break would end the comment early."""
    if isinstance(value, str):
        value = " ".join(value.split()) if any(c in value for c in "\r\n\t") else value
        cut = max_len is not None and len(value) > max_len
        text = value[:max_len] if cut else value
        return "'" + text.replace("'", "''") + "'" + ("..." if cut else "")
    return repr(value)


class PromptBuilder:
    """Builds prompts for one BIRD dataset. Schema text is computed once per database."""

    def __init__(self, ds: BirdDataset, n_examples: int = 3, max_value_len: int = 40):
        self.ds = ds
        self.n_examples = n_examples
        self.max_value_len = max_value_len
        self._schema_cache: dict[str, str] = {}

    # ---------- schema ----------

    def schema_text(self, db_id: str) -> str:
        if db_id not in self._schema_cache:
            schema = self.ds.schema(db_id)
            pk_of = {t.name: [c.name for c in t.columns if c.primary_key] for t in schema.tables}
            self._schema_cache[db_id] = "\n".join(self._render_table(db_id, t, pk_of) for t in schema.tables)
        return self._schema_cache[db_id]

    def _render_table(self, db_id: str, table: Table, pk_of: dict[str, list[str]]) -> str:
        pks = pk_of[table.name]
        fk_cols = {fk.column for fk in table.foreign_keys}
        entries: list[tuple[str, str]] = []  # (definition, comment)

        for col in table.columns:
            definition = ident(col.name) + (f" {col.type}" if col.type else "")
            if col.primary_key and len(pks) == 1:
                definition += " PRIMARY KEY"
            comment = ""
            # Example values show formats and spellings ('Blue' vs 'blue', dates like '201112').
            # Integer key columns are just ids (1, 2, 3), so they get none, to save tokens.
            is_int_key = (col.primary_key or col.name in fk_cols) and "INT" in col.type.upper()
            if self.n_examples and not is_int_key:
                values = self.ds.sample_values(db_id, table.name, col.name, self.n_examples, max_len=None)
                if values:
                    comment = "examples: " + ", ".join(sql_literal(v, self.max_value_len) for v in values)
            entries.append((definition, comment))

        if len(pks) > 1:
            entries.append(("PRIMARY KEY (" + ", ".join(ident(c) for c in pks) + ")", ""))

        seen = set()
        position = {c.name: i for i, c in enumerate(table.columns)}
        for fk in sorted(table.foreign_keys, key=lambda fk: position.get(fk.column, len(position))):
            ref_col = fk.ref_column
            if ref_col is None:  # BIRD sometimes omits it: SQLite then means the referenced table's primary key
                ref_pks = pk_of.get(fk.ref_table) or next(
                    (v for k, v in pk_of.items() if k.lower() == fk.ref_table.lower()), []
                )
                ref_col = ref_pks[0] if len(ref_pks) == 1 else None
            key = (fk.column, fk.ref_table, ref_col)
            if key in seen:
                continue
            seen.add(key)
            target = ident(fk.ref_table) + (f"({ident(ref_col)})" if ref_col else "")
            entries.append((f"FOREIGN KEY ({ident(fk.column)}) REFERENCES {target}", ""))

        lines = [f"CREATE TABLE {ident(table.name)} ("]
        for i, (definition, comment) in enumerate(entries):
            line = "  " + definition + ("," if i < len(entries) - 1 else "")
            if comment:
                line += "  -- " + comment
            lines.append(line)
        lines.append(");")
        return "\n".join(lines)

    # ---------- messages ----------

    def messages(self, q: Question) -> list[dict[str, str]]:
        """Chat messages for one question. Uses only db_id, evidence and question (never gold_sql)."""
        parts = ["Database schema:", self.schema_text(q.db_id), ""]
        if q.evidence:
            parts.append(f"Hint: {q.evidence}")
        parts.append(f"Question: {q.question}")
        parts.append("")
        parts.append(FINAL_INSTRUCTION)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(parts)},
        ]


def prompt_hash(messages: list[dict[str, str]]) -> str:
    """Fingerprint of a prompt, stored with every generation so we can tell which prompt produced it."""
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


# ---------- reading the answer ----------

_CODE_BLOCK = re.compile(r"```[ \t]*([A-Za-z0-9_-]*)[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_BLOCK = re.compile(r"```[ \t]*(?:sql|sqlite)?[ \t]*\n(.*)$", re.DOTALL | re.IGNORECASE)
_SQL_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE | re.MULTILINE)


def extract_sql(text: str) -> tuple[str, str]:
    """Pull the SQL out of a model reply.

    Returns (sql, how) where `how` records what we found, which is itself a useful signal:
      "code_block"     - a complete ```sql block (the last one, if several)
      "unclosed_block" - a block that was cut off (e.g. hit the token limit)
      "bare_sql"       - no code block; SQL found from the first SELECT/WITH
      "none"           - nothing that looks like SQL
    """
    text = text or ""
    blocks = [(lang.lower(), body) for lang, body in _CODE_BLOCK.findall(text)]
    sql_blocks = [b for lang, b in blocks if lang in ("sql", "sqlite", "")]
    if sql_blocks:
        return _clean(sql_blocks[-1]), "code_block"
    m = _OPEN_BLOCK.search(text)
    if m and _SQL_START.search(m.group(1)):
        return _clean(m.group(1)), "unclosed_block"
    m = _SQL_START.search(text)
    if m:
        return _clean(text[m.start():]), "bare_sql"
    return "", "none"


def _clean(sql: str) -> str:
    sql = sql.strip()
    while sql.endswith(";"):
        sql = sql[:-1].rstrip()
    return sql
