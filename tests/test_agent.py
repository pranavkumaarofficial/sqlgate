import ast
from pathlib import Path

import pytest

from sqlgate.agent.repair_agent import (RepairContext, StoredPrompts, build_context, fit_messages, repair_messages,
                                        summarise_attempts)
from sqlgate.agent.tools import SchemaTools, missing_name, referenced
from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset, Question
from sqlgate.generation.prompts import PromptBuilder
from tests.test_features import exe, gen_sample

AGENT_DIR = Path(__file__).parents[1] / "src" / "sqlgate" / "agent"
ds = BirdDataset.from_config(load_config())
needs_data = pytest.mark.skipif(not ds.questions_path.exists(), reason="BIRD data not downloaded")
Q = Question(721, "superhero", "How many superheroes have blue eyes?", "blue eyes refers to colour = 'Blue'",
             gold_sql="SECRET GOLD", difficulty="simple")


def test_missing_name():
    assert missing_name("OperationalError: no such column: s.County Name") == "s.County Name"
    assert missing_name("no such table: heros") == "heros"
    assert missing_name("syntax error") is None and missing_name(None) is None


def test_agent_never_reads_labels_or_gold():
    """Leakage guard, as for the features: no labeler import, no gold_sql / difficulty."""
    for path in AGENT_DIR.glob("*.py"):
        tree = ast.parse(path.read_text())
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(m and "labeling" in m for m in imports), path.name
        assert not {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} & {"gold_sql", "difficulty"}


@needs_data
def test_tools():
    tools = SchemaTools(ds)
    tables, cols, lits = referenced(
        "SELECT COUNT(*) FROM superhero AS T1 JOIN colour AS T2 ON T1.eye_colour_id = T2.id WHERE T2.colour = 'blue'",
        tools, "superhero")
    assert tables == ["superhero", "colour"] and ("colour", "colour") in cols and lits == ["blue"]
    assert "colour.colour" in tools.closest_columns("superhero", "T2.colur")
    assert tools.find_value("superhero", "blue", ["colour"])[0] == ("colour", "colour", "Blue")


@needs_data
def test_attempts_and_diagnosis():
    sqls = ["SELECT COUNT(*) FROM superhero AS T1 JOIN colour AS T2 ON T1.eye_colour_id = T2.id WHERE T2.colour = 'blue'"] * 3 \
        + ["SELECT COUNT(*) FROM superhero WHERE eye_colur = 'Blue'", "SELECT COUNT(*) / 2 FROM superhero"]
    gen = {"candidates": [gen_sample(s) for s in sqls]}
    ex = {"candidates": [exe("empty", n_rows=0, preview=())] * 3
          + [exe(None, ok=False, err="no_such_column"), exe("half")]}
    ex["candidates"][3]["error"] = "OperationalError: no such column: eye_colur"
    attempts = summarise_attempts(gen, ex)
    assert [a.votes for a in attempts] == [3, 1, 1] and attempts[0].outcome == "returned no rows"
    ctx = build_context(Q, gen, ex, SchemaTools(ds))
    text = "\n".join(ctx.hints)
    assert "'blue' is stored as 'Blue'" in text
    assert "eye_colur does not exist" in text and "superhero.eye_colour_id" in text
    assert "integers on both sides" in text and "disagree" in text

    base = PromptBuilder(ds)
    msgs = repair_messages(base, Q, ctx)
    assert base.schema_text("superhero") in msgs[1]["content"]       # same schema prefix as the first prompt
    assert "SECRET GOLD" not in str(msgs)
    small, small_ctx, n = fit_messages(base, Q, ctx, lambda m: len(str(m)), limit=0)
    assert len(small_ctx.attempts) == 1 and not any(h.startswith("Notes") for h in small_ctx.hints)
    assert StoredPrompts({721: msgs}).messages(Q) == msgs


def test_no_attempts_prompt():
    class Base:
        def schema_text(self, db):
            return "CREATE TABLE t (a);"

    msgs = repair_messages(Base(), Q, RepairContext([], []))
    assert "Earlier attempts produced no SQL." in msgs[1]["content"]
