import numpy as np
import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset, Question
from sqlgate.data.splits import leave_one_database_out, load_folds, make_folds, save_folds


def _q(qid, db):
    return Question(qid, db, "q", "", "SELECT 1", "simple")


def test_make_folds_small():
    qs = [_q(1, "b_db"), _q(2, "a_db"), _q(3, "b_db"), _q(4, "c_db")]
    assert make_folds(qs) == {1: 1, 2: 0, 3: 1, 4: 2}  # alphabetical: a_db=0, b_db=1, c_db=2


def test_save_and_load(tmp_path):
    qs = [_q(1, "b_db"), _q(2, "a_db")]
    folds = make_folds(qs)
    save_folds(qs, folds, tmp_path / "folds.csv")
    assert load_folds(tmp_path / "folds.csv") == folds


def test_leave_one_database_out_small():
    dbs = ["x", "y", "x", "z", "y"]
    out = list(leave_one_database_out(dbs))
    assert [db for db, _, _ in out] == ["x", "y", "z"]
    db, train, test = out[0]
    assert test.tolist() == [0, 2] and train.tolist() == [1, 3, 4]


ds = BirdDataset.from_config(load_config())


@pytest.mark.skipif(not ds.questions_path.exists(), reason="BIRD data not downloaded")
def test_bird_folds():
    qs = ds.questions()
    folds = make_folds(qs)
    assert len(folds) == 1534 and set(folds.values()) == set(range(11))

    db_ids = [q.db_id for q in qs]
    seen_test = []
    covered = np.zeros(len(qs), dtype=int)
    for db, train, test in leave_one_database_out(db_ids):
        seen_test.append(db)
        covered[test] += 1
        assert len(set(train) & set(test)) == 0
        assert {db_ids[i] for i in test} == {db}         # test set is exactly one database
        assert db not in {db_ids[i] for i in train}      # that database never appears in training
    assert sorted(seen_test) == seen_test and len(seen_test) == 11
    assert (covered == 1).all()                          # every question is tested exactly once
    assert make_folds(qs) == folds                       # deterministic
