"""Load BIRD questions, database schemas, sample values, and column descriptions.

Everything here is read-only. The reference SQL (`Question.gold_sql`) is used only for
labeling and evaluation; nothing on the inference path should read it.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Question:
    question_id: int
    db_id: str
    question: str
    evidence: str          # expert hint; "" when BIRD has none
    gold_sql: str          # reference query: labels and evaluation only
    difficulty: str        # simple | moderate | challenging: analysis only, never a feature


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    primary_key: bool


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class Table:
    name: str
    columns: list[Column]
    foreign_keys: list[ForeignKey]
    ddl: str               # the CREATE TABLE statement stored in the database


@dataclass
class DatabaseSchema:
    db_id: str
    tables: list[Table] = field(default_factory=list)

    def table(self, name: str) -> Table:
        for t in self.tables:
            if t.name.lower() == name.lower():
                return t
        raise KeyError(f"{self.db_id} has no table {name!r}")


@dataclass(frozen=True)
class ColumnDescription:
    column: str            # original column name in the database
    full_name: str         # human-readable name
    description: str
    data_format: str
    value_description: str


def quote_ident(name: str) -> str:
    """Quote a SQLite identifier (BIRD has names with spaces and parentheses)."""
    return '"' + name.replace('"', '""') + '"'


def connect_readonly(path: Path) -> sqlite3.Connection:
    """Open a SQLite file in read-only mode; writes raise an error."""
    if not path.exists():
        raise FileNotFoundError(path)
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _decode(raw: bytes) -> str:
    """BIRD description CSVs are mostly UTF-8 (some with a BOM); a few are Windows-1252."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")  # never fails


class BirdDataset:
    """Access to one BIRD split: its questions and its databases."""

    def __init__(self, questions_path: Path, databases_dir: Path):
        self.questions_path = Path(questions_path)
        self.databases_dir = Path(databases_dir)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "BirdDataset":
        root = cfg["paths"]["bird_root"]
        return cls(root / cfg["data"]["questions_file"], root / cfg["data"]["databases_dir"])

    # ---------- questions ----------

    def questions(self, limit: int | None = None) -> list[Question]:
        with open(self.questions_path, encoding="utf-8") as f:
            records = json.load(f)
        qs = [
            Question(
                question_id=int(r["question_id"]),
                db_id=r["db_id"],
                question=r["question"].strip(),
                evidence=(r.get("evidence") or "").strip(),
                gold_sql=r["SQL"].strip(),
                difficulty=r.get("difficulty") or "unknown",
            )
            for r in records
        ]
        return qs[:limit] if limit else qs

    # ---------- databases ----------

    @property
    def db_ids(self) -> list[str]:
        return sorted(p.name for p in self.databases_dir.iterdir() if (p / f"{p.name}.sqlite").exists())

    def db_path(self, db_id: str) -> Path:
        return self.databases_dir / db_id / f"{db_id}.sqlite"

    @lru_cache(maxsize=None)
    def schema(self, db_id: str) -> DatabaseSchema:
        con = connect_readonly(self.db_path(db_id))
        try:
            rows = con.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
            tables = []
            for name, ddl in rows:
                info = con.execute(f"PRAGMA table_info({quote_ident(name)})").fetchall()
                cols = [Column(name=c[1], type=c[2] or "", primary_key=c[5] > 0) for c in info]
                fk_rows = con.execute(f"PRAGMA foreign_key_list({quote_ident(name)})").fetchall()
                fks = [ForeignKey(column=r[3], ref_table=r[2], ref_column=r[4]) for r in fk_rows]
                tables.append(Table(name=name, columns=cols, foreign_keys=fks, ddl=ddl or ""))
        finally:
            con.close()
        return DatabaseSchema(db_id=db_id, tables=tables)

    def sample_values(self, db_id: str, table: str, column: str, k: int = 3, max_len: int | None = 40) -> list[Any]:
        """Up to k distinct non-null values from a column; strings longer than max_len get '...' appended."""
        con = connect_readonly(self.db_path(db_id))
        try:
            rows = con.execute(
                f"SELECT DISTINCT {quote_ident(column)} FROM {quote_ident(table)} "
                f"WHERE {quote_ident(column)} IS NOT NULL LIMIT ?",
                (k,),
            ).fetchall()
        finally:
            con.close()
        out = []
        for (v,) in rows:
            if isinstance(v, bytes):
                v = f"<{len(v)} bytes>"
            elif isinstance(v, str) and max_len is not None and len(v) > max_len:
                v = v[:max_len] + "..."
            out.append(v)
        return out

    # ---------- descriptions ----------

    @lru_cache(maxsize=None)
    def descriptions(self, db_id: str) -> dict[str, list[ColumnDescription]]:
        """Column descriptions per table, keyed by the table's name in the database."""
        table_names = {t.name.lower(): t.name for t in self.schema(db_id).tables}
        out: dict[str, list[ColumnDescription]] = {}
        for csv_path in sorted((self.databases_dir / db_id / "database_description").glob("*.csv")):
            table = table_names.get(csv_path.stem.lower(), csv_path.stem)
            reader = csv.DictReader(io.StringIO(_decode(csv_path.read_bytes())))
            rows = []
            for r in reader:
                r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
                if not r.get("original_column_name"):
                    continue
                rows.append(
                    ColumnDescription(
                        column=r["original_column_name"],
                        full_name=r.get("column_name", ""),
                        description=r.get("column_description", ""),
                        data_format=r.get("data_format", ""),
                        value_description=r.get("value_description", ""),
                    )
                )
            out[table] = rows
        return out
