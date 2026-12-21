"""The whole serving path on the bundled data: runs on a fresh clone, without BIRD or a GPU."""

import json

import pandas as pd
import pytest

from sqlgate import demo
from sqlgate.cli import main
from sqlgate.config import PROJECT_ROOT
from sqlgate.pipeline import answer_question


@pytest.fixture(scope="module")
def answers():
    return {qid: demo.replay(qid) for qid in demo.questions()}


def test_demo_matches_the_gate_of_its_run(answers):
    run = demo.gate().meta["run"]
    gate_dir = PROJECT_ROOT / ("results/canonical/full_v2/gate" if run == "full_v2" else f"results/gate/{run}")
    dec = pd.read_csv(gate_dir / "decisions.csv")
    dec = dec[dec.db_id == "superhero"].set_index("question_id")
    assert set(answers) == set(dec.index) == set(demo.labels())
    for qid, a in answers.items():
        assert a.confidence == pytest.approx(dec.p_cal[qid], abs=1e-6)
        assert a.served == (dec.decision[qid] == "serve")
        assert demo.labels()[qid] == dec.label[qid]


def test_gate_was_not_trained_on_the_demo_database():
    assert demo.gate().meta["held_out_database"] == "superhero"
    assert demo.gate().meta["n_train"] == 1534 - len(demo.questions())


def test_withheld_answers_carry_no_rows(answers):
    withheld = [a for a in answers.values() if not a.served]
    assert withheld and all(a.result is None for a in withheld)
    assert all(a.result is not None and a.result.ok for a in answers.values() if a.served)
    for a in withheld:  # the per-query records hold counts and hashes, never the rows
        assert all("rows" not in c and "preview" not in c for c in a.candidates)


def test_abstains_when_no_query_works(answers):
    gen = demo.questions()[721]["generation"]
    broken = {"greedy": None, "candidates": [{**s, "sql": "SELECT nope FROM nowhere"} for s in gen["candidates"]]}
    a = answer_question("How many?", "", demo.DB_PATH, broken, demo.gate())
    assert not a.served and a.sql is None and a.result is None


def test_cli_serves_and_withholds(answers, capsys):
    served = next(q for q, a in answers.items() if a.served)
    withheld = next(q for q, a in answers.items() if not a.served)
    assert main(["demo", str(served)]) == 0
    out = capsys.readouterr().out
    assert "SERVE" in out and "Selected SQL" in out and "Confidence" in out and "\nAnswer\n" in out
    assert main(["demo", str(withheld)]) == 0
    out = capsys.readouterr().out
    assert "ABSTAIN" in out and "\nAnswer\n" not in out
    assert main(["demo", str(withheld), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["decision"] == "abstain" and data["rows"] is None


def test_cli_unknown_question(capsys):
    assert main(["demo", "1"]) == 2
    assert "No saved question 1" in capsys.readouterr().err


def test_cli_names_the_model_of_each_query(answers, capsys):
    models = demo.gate().meta["language_models"]
    assert main(["demo", "721"]) == 0
    out = capsys.readouterr().out
    assert " + ".join(models) in out
    if len(models) > 1:
        assert all(f"({m})" in out for m in models)
