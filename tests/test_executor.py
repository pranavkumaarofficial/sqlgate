import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.execution.executor import classify_error, execute

ds = BirdDataset.from_config(load_config())
pytestmark = pytest.mark.skipif(not ds.databases_dir.exists(), reason="BIRD data not downloaded")
DB = ds.db_path("superhero")


def test_correct_query():
    q = next(q for q in ds.questions() if q.question_id == 721)
    r = execute(DB, q.gold_sql)
    assert r.ok and r.rows == [(234,)] and r.n_cols == 1 and not r.truncated
    assert r.error is None and r.elapsed >= 0


def test_wrong_but_valid_query_is_empty():
    # the lowercase 'blue' mistake from our walkthrough: runs fine, returns 0
    r = execute(DB, "SELECT COUNT(*) FROM superhero s JOIN colour c ON s.eye_colour_id = c.id WHERE c.colour = 'blue'")
    assert r.ok and r.rows == [(0,)]
    r = execute(DB, "SELECT superhero_name FROM superhero WHERE id < 0")
    assert r.ok and r.is_empty


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("SELEC * FROM superhero", "syntax"),
        ("SELECT * FROM heroes", "no_such_table"),
        ("SELECT eye_color FROM superhero", "no_such_column"),
        ("SELECT id FROM superhero JOIN colour ON superhero.eye_colour_id = colour.id", "ambiguous_column"),
        ("SELECT nosuchfn(id) FROM superhero", "function"),
        ("SELECT 1; SELECT 2", "multiple_statements"),
        ("", "empty_sql"),
    ],
)
def test_error_types(sql, expected):
    r = execute(DB, sql)
    assert not r.ok and r.error_type == expected, r.error


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM colour",
        "UPDATE colour SET colour = 'x'",
        "DROP TABLE colour",
        "CREATE TEMP TABLE t AS SELECT 1",
        "ATTACH DATABASE '/tmp/sqlgate_should_not_exist.db' AS x",
        "PRAGMA writable_schema = 1",
    ],
)
def test_writes_blocked(sql):
    r = execute(DB, sql)
    assert not r.ok and r.error_type == "blocked", r.error


def test_timeout():
    infinite = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    r = execute(DB, infinite, timeout=0.3)
    assert not r.ok and r.error_type == "timeout"
    assert r.elapsed < 2


def test_max_rows():
    r = execute(DB, "SELECT id FROM superhero", max_rows=10)
    assert r.ok and r.n_rows == 10 and r.truncated
    r = execute(DB, "SELECT id FROM superhero", max_rows=None)
    assert r.ok and r.n_rows > 10 and not r.truncated


def test_recursive_cte_and_window_allowed():
    r = execute(DB, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5) SELECT SUM(x) FROM c")
    assert r.rows == [(15,)]
    r = execute(DB, "SELECT id, RANK() OVER (ORDER BY height_cm DESC) FROM superhero LIMIT 3")
    assert r.ok and r.n_rows == 3


def test_freeze_time_rewrites():
    from sqlgate.execution.executor import FIXED_NOW, freeze_time

    assert freeze_time("SELECT julianday('now')") == f"SELECT julianday('{FIXED_NOW}')"
    assert freeze_time('SELECT date("NOW")') == f"SELECT date('{FIXED_NOW}')"
    assert freeze_time("SELECT CURRENT_TIMESTAMP, current_date, CURRENT_TIME") == (
        f"SELECT '{FIXED_NOW}', '{FIXED_NOW[:10]}', '{FIXED_NOW[11:]}'"
    )
    # date functions with no time argument also read the clock
    assert freeze_time("SELECT DATETIME() - birthday") == f"SELECT DATETIME('{FIXED_NOW}') - birthday"
    assert freeze_time("SELECT date( ), julianday()") == f"SELECT date('{FIXED_NOW}'), julianday('{FIXED_NOW}')"
    assert freeze_time("SELECT strftime('%Y')") == f"SELECT strftime('%Y', '{FIXED_NOW}')"
    assert freeze_time("SELECT strftime('%Y', d) FROM t") == "SELECT strftime('%Y', d) FROM t"
    assert freeze_time("SELECT date(d), update_date() FROM t") == "SELECT date(d), update_date() FROM t"
    # ordinary text is left alone
    assert freeze_time("SELECT 'available now', nowhere FROM t") == "SELECT 'available now', nowhere FROM t"


def test_time_dependent_query_is_stable():
    sql = ("SELECT julianday('now'), STRFTIME('%Y', CURRENT_TIMESTAMP), datetime(CURRENT_TIMESTAMP, 'localtime'), "
           "date(), strftime('%Y-%m-%d')")
    a, b = execute(DB, sql), execute(DB, sql)
    assert a.ok and a.rows == b.rows
    assert a.rows[0][1] == "2026"
    assert a.rows[0][3] == a.rows[0][4] == "2026-12-04"


def test_classify_unknown():
    assert classify_error("something odd happened") == "other"
