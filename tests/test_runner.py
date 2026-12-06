import json

import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.execution.runner import execute_question, execute_run, read_executions
from sqlgate.labeling.labeler import result_hash

cfg = load_config()
ds = BirdDataset.from_config(cfg)
pytestmark = pytest.mark.skipif(not ds.questions_path.exists(), reason="BIRD data not downloaded")

DB = "superhero"
COUNT = "SELECT COUNT(*) FROM superhero"


def test_execute_question_dedupes_and_records():
    samples = [COUNT, COUNT + " WHERE 1 = 0", "SELECT nope FROM superhero", COUNT, ""]
    rec = execute_question((1, DB, str(ds.db_path(DB)), COUNT, samples, 30, 500_000))
    g, c = rec["greedy"], rec["candidates"]
    assert g["ok"] and g["same_sql_as"] is None and g["n_rows"] == 1 and g["n_cols"] == 1
    assert c[0]["same_sql_as"] == "greedy" and c[0]["result_hash"] == g["result_hash"]
    assert c[3]["same_sql_as"] == "greedy"
    assert c[1]["ok"] and c[1]["n_rows"] == 1 and c[1]["result_hash"] != g["result_hash"]  # COUNT over no rows = 0
    assert not c[2]["ok"] and c[2]["error_type"] == "no_such_column" and c[2]["result_hash"] is None
    assert not c[4]["ok"] and c[4]["error_type"] == "empty_sql"
    assert json.dumps(rec)  # JSON-safe


def test_truncated_result_has_no_hash():
    rec = execute_question((1, DB, str(ds.db_path(DB)), None, ["SELECT id FROM superhero"], 30, 10))
    c = rec["candidates"][0]
    assert rec["greedy"] is None and c["ok"] and c["truncated"] and c["result_hash"] is None


def test_hash_matches_labeler():
    from sqlgate.execution.executor import execute

    rec = execute_question((1, DB, str(ds.db_path(DB)), None, [COUNT], 30, 500_000))
    assert rec["candidates"][0]["result_hash"] == result_hash(execute(ds.db_path(DB), COUNT).rows)


def test_execute_run_resumes(tmp_path):
    def gen(qid):
        return {"question_id": qid, "db_id": DB, "greedy": {"sql": COUNT}, "candidates": [{"sql": COUNT}] * 5}

    gens = {q: gen(q) for q in range(4)}
    out = tmp_path / "executions.jsonl"
    execute_run({q: gens[q] for q in range(2)}, ds.db_path, out, 30, 500_000, workers=2, log=lambda *_: None)
    out.write_text(out.read_text() + '{"question_id": 3, "db_')  # crash mid-write
    logs = []
    execute_run(gens, ds.db_path, out, 30, 500_000, workers=2, log=logs.append)
    assert "2 already executed, 2 to go" in logs[0]
    recs = read_executions(out)
    assert sorted(recs) == [0, 1, 2, 3]
    assert len(out.read_text().splitlines()) == 4
