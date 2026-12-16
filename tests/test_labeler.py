import pytest

from sqlgate.data.bird import BirdDataset
from sqlgate.config import load_config
from sqlgate.execution.executor import ExecutionResult
from sqlgate.labeling.labeler import label, load_reference_results, reference_record, result_hash, results_match

GOLD = [(1, "a"), (2, "b")]


@pytest.mark.parametrize(
    "pred, same",
    [
        ([(1, "a"), (2, "b")], True),             # identical
        ([(2, "b"), (1, "a")], True),             # different row order
        ([(1, "a"), (2, "b"), (1, "a")], True),   # duplicate rows
        ([(1.0, "a"), (2.0, "b")], True),         # 1 == 1.0
        ([(1, "a")], False),                      # missing a row
        ([(1, "a"), (2, "b"), (3, "c")], False),  # extra row
        ([("a", 1), ("b", 2)], False),            # swapped columns
        ([(1, "a", None), (2, "b", None)], False),  # extra column
        ([(1, "A"), (2, "B")], False),            # case matters
        ([(1.5, "a"), (2, "b")], False),          # different number
        ([], False),                              # empty result
    ],
)
def test_match_and_hash_agree(pred, same):
    assert results_match(pred, GOLD) is same
    assert (result_hash(pred) == result_hash(GOLD)) is same


def test_hash_special_values():
    assert result_hash([(None,)]) == result_hash([(None,), (None,)])
    assert result_hash([(None,)]) != result_hash([("None",)])
    assert result_hash([(0.0,)]) == result_hash([(-0.0,)]) == result_hash([(0,)])
    assert result_hash([(b"\x00\x01",)]) != result_hash([("\x00\x01",)])
    assert result_hash([]) == result_hash([])
    # mixed types in one column must not break sorting
    assert result_hash([(None,), (1,), ("x",)]) == result_hash([("x",), (None,), (1,)])


def test_label():
    ref = reference_record(1, "db", ExecutionResult(ok=True, rows=GOLD, columns=["id", "name"], n_rows=2))
    assert label(ExecutionResult(ok=True, rows=[(2, "b"), (1, "a")], n_rows=2), ref) == 1
    assert label(ExecutionResult(ok=True, rows=[(1, "a")], n_rows=1), ref) == 0
    assert label(ExecutionResult(ok=False, error="boom"), ref) == 0
    assert label(ExecutionResult(ok=True, rows=GOLD, n_rows=2, truncated=True), ref) == 0


# ---------- the saved reference file (skipped until scripts/02_reference_results.py has run) ----------

REF_PATH = load_config()["paths"]["reference"] / "gold_results.jsonl"


@pytest.mark.skipif(
    not REF_PATH.exists() or not BirdDataset.from_config(load_config()).questions_path.exists(),
    reason="needs the BIRD data and scripts/02_reference_results.py",
)
def test_saved_reference_results():
    from sqlgate.execution.executor import execute

    refs = load_reference_results(REF_PATH)
    assert len(refs) == 1534 and all(r["ok"] for r in refs.values())
    assert all(r["n_rows"] > 0 for r in refs.values())  # no reference answer is empty

    # re-running a reference query reproduces its saved fingerprint, and labels as correct
    ds = BirdDataset.from_config(load_config())
    q = next(q for q in ds.questions() if q.question_id == 721)
    res = execute(ds.db_path(q.db_id), q.gold_sql)
    assert label(res, refs[721]) == 1
    assert refs[721]["preview"] == [[234]]
