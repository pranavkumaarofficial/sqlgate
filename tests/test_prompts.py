import sqlite3

import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset, Question
from sqlgate.generation.prompts import (
    SYSTEM_PROMPT,
    PromptBuilder,
    extract_sql,
    ident,
    prompt_hash,
    sql_literal,
)

# ---------- small helpers (no data needed) ----------


@pytest.mark.parametrize(
    "name, expected",
    [("colour", "colour"), ("Free Meal Count (K-12)", "`Free Meal Count (K-12)`"), ("Date", "`Date`"),
     ("order", "`order`"), ("a`b", "`a``b`"), ("2col", "`2col`")],
)
def test_ident(name, expected):
    assert ident(name) == expected


def test_sql_literal():
    assert sql_literal("Blue") == "'Blue'"
    assert sql_literal("O'Brien") == "'O''Brien'"
    assert sql_literal("abcdefgh", max_len=3) == "'abc'..."
    assert sql_literal("line one\nline two") == "'line one line two'"   # would break the -- comment
    assert sql_literal(3) == "3" and sql_literal(2.5) == "2.5"


@pytest.mark.parametrize(
    "text, sql, how",
    [
        ("```sql\nSELECT 1;\n```", "SELECT 1", "code_block"),
        ("Here you go:\n```SQL\nSELECT a\nFROM t\n```\nThis counts rows.", "SELECT a\nFROM t", "code_block"),
        ("```\nSELECT 2\n```", "SELECT 2", "code_block"),
        ("```sql\nSELECT 1\n```\nBetter:\n```sql\nSELECT 2\n```", "SELECT 2", "code_block"),
        ("```python\nprint(1)\n```\n```sql\nSELECT 3\n```", "SELECT 3", "code_block"),
        ("```sql\nSELECT name FROM t WHERE", "SELECT name FROM t WHERE", "unclosed_block"),
        ("SELECT COUNT(*) FROM superhero;", "SELECT COUNT(*) FROM superhero", "bare_sql"),
        ("The answer is:\nWITH x AS (SELECT 1) SELECT * FROM x", "WITH x AS (SELECT 1) SELECT * FROM x", "bare_sql"),
        ("I cannot answer that.", "", "none"),
        ("", "", "none"),
    ],
)
def test_extract_sql(text, sql, how):
    assert extract_sql(text) == (sql, how)


# ---------- prompts built from BIRD ----------

ds = BirdDataset.from_config(load_config())
needs_data = pytest.mark.skipif(not ds.questions_path.exists(), reason="BIRD data not downloaded")


@pytest.fixture(scope="module")
def pb():
    return PromptBuilder(ds)


@needs_data
def test_schema_superhero(pb):
    s = pb.schema_text("superhero")
    assert s.count("CREATE TABLE") == 10
    assert "  colour TEXT  -- examples: " in s
    assert "FOREIGN KEY (eye_colour_id) REFERENCES colour(id)" in s
    assert "id INTEGER PRIMARY KEY" in s


@needs_data
def test_schema_quirks(pb):
    s = pb.schema_text("debit_card_specializing")
    ym = s[s.index("CREATE TABLE yearmonth"):]
    ym = ym[: ym.index(");")]
    assert "PRIMARY KEY (CustomerID, `Date`)" in ym                     # composite key
    assert ym.count("FOREIGN KEY") == 1                                 # duplicate link removed
    assert "REFERENCES customers(CustomerID)" in ym                     # missing target column filled in
    assert "`Date` TEXT,  -- examples: '201112'" in ym                  # text key column keeps examples
    assert "`Free Meal Count (K-12)`" in pb.schema_text("california_schools")


@needs_data
def test_every_schema_is_valid_sql(pb):
    for db in ds.db_ids:
        con = sqlite3.connect(":memory:")
        con.executescript(pb.schema_text(db))  # raises if the text isn't valid SQLite
        n_tables = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        assert n_tables == len(ds.schema(db).tables), db
        con.close()


@needs_data
def test_messages(pb):
    qs = {q.question_id: q for q in ds.questions()}
    q = qs[721]
    m = pb.messages(q)
    assert [x["role"] for x in m] == ["system", "user"] and m[0]["content"] == SYSTEM_PROMPT
    user = m[1]["content"]
    assert user.startswith("Database schema:\nCREATE TABLE")
    assert f"Hint: {q.evidence}" in user and f"Question: {q.question}" in user
    assert user.index("CREATE TABLE") < user.index("Hint:") < user.index("Question:")

    no_hint = Question(1, "superhero", "How many heroes?", "", "SELECT 1", "simple")
    assert "Hint:" not in pb.messages(no_hint)[1]["content"]


@needs_data
def test_no_leakage(pb):
    for q in ds.questions():
        m = pb.messages(q)
        assert q.gold_sql not in m[0]["content"] + m[1]["content"]


@needs_data
def test_shared_schema_prefix(pb):
    a, b = [q for q in ds.questions() if q.db_id == "formula_1"][:2]
    ua, ub = pb.messages(a)[1]["content"], pb.messages(b)[1]["content"]
    prefix = "Database schema:\n" + pb.schema_text("formula_1") + "\n"
    assert ua.startswith(prefix) and ub.startswith(prefix)


@needs_data
def test_prompt_hash(pb):
    qs = ds.questions(limit=2)
    assert prompt_hash(pb.messages(qs[0])) == prompt_hash(PromptBuilder(ds).messages(qs[0]))
    assert prompt_hash(pb.messages(qs[0])) != prompt_hash(pb.messages(qs[1]))
