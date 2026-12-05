import sqlite3

import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset

cfg = load_config()
ds = BirdDataset.from_config(cfg)
pytestmark = pytest.mark.skipif(
    not ds.questions_path.exists() or not ds.databases_dir.exists(),
    reason="BIRD data not downloaded (run scripts/01_download_bird.py)",
)


def test_questions_and_databases():
    qs = ds.questions()
    assert len(qs) == 1534
    assert len(ds.db_ids) == 11
    assert {q.db_id for q in qs} == set(ds.db_ids)
    assert {q.difficulty for q in qs} == {"simple", "moderate", "challenging"}


def test_example_question():
    q = next(q for q in ds.questions() if q.question_id == 721)
    assert q.db_id == "superhero"
    assert q.question == "How many superheroes have blue eyes?"
    assert "colour = 'Blue'" in q.evidence
    assert q.gold_sql.upper().startswith("SELECT COUNT")


def test_limit():
    assert len(ds.questions(limit=10)) == 10


def test_schema():
    s = ds.schema("superhero")
    assert len(s.tables) == 10
    colour = s.table("colour")
    assert [c.name for c in colour.columns] == ["id", "colour"]
    assert colour.columns[0].primary_key
    hero = s.table("superhero")
    assert any(fk.column == "eye_colour_id" and fk.ref_table == "colour" for fk in hero.foreign_keys)


def test_sample_values():
    vals = ds.sample_values("superhero", "colour", "colour", k=3)
    assert len(vals) == 3 and all(isinstance(v, str) for v in vals)
    # names with spaces need quoting
    vals = ds.sample_values("california_schools", "frpm", "Free Meal Count (K-12)", k=2)
    assert len(vals) == 2


def test_descriptions_all_databases():
    for db in ds.db_ids:
        desc = ds.descriptions(db)
        schema = ds.schema(db)
        # one description file per table, one description row per column
        assert set(desc) == {t.name for t in schema.tables}, db
        assert sum(len(v) for v in desc.values()) == sum(len(t.columns) for t in schema.tables), db
    # one of the files that is not UTF-8
    assert ds.descriptions("formula_1")["qualifying"]


def test_readonly():
    from sqlgate.data.bird import connect_readonly

    con = connect_readonly(ds.db_path("superhero"))
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM colour")
    con.close()
