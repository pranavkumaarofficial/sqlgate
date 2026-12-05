import json

import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.generation.backends import FakeBackend
from sqlgate.generation.generator import generate_run, read_generations, repair_tail, sample_seed
from sqlgate.generation.prompts import PromptBuilder

cfg = load_config()
ds = BirdDataset.from_config(cfg)
pytestmark = pytest.mark.skipif(not ds.questions_path.exists(), reason="BIRD data not downloaded")
GEN = cfg["generation"]


@pytest.fixture(scope="module")
def setup():
    qs = ds.questions(limit=10)
    return qs, PromptBuilder(ds)


def _run(qs, pb, out, backend=None, gen=GEN, **kw):
    return generate_run(qs, pb, backend or FakeBackend(), gen, out, base_seed=42, batch_size=4, log=lambda *_: None, **kw)


def test_record_format(setup, tmp_path):
    qs, pb = setup
    path = _run(qs, pb, tmp_path / "run")
    recs = read_generations(path)
    assert sorted(recs) == sorted(q.question_id for q in qs)
    r = recs[qs[0].question_id]
    assert r["db_id"] == qs[0].db_id and len(r["prompt_hash"]) == 16
    assert len(r["candidates"]) == GEN["n_candidates"] and r["greedy"] is not None
    for s in [r["greedy"], *r["candidates"]]:
        assert s["sql"].startswith("SELECT") and s["extraction"] == "code_block"
        assert len(s["tokens"]) == len(s["logprobs"]) == len(s["ranks"]) == s["n_tokens"]
    assert [c["seed"] for c in r["candidates"]] == [sample_seed(42, qs[0].question_id, i) for i in range(5)]
    meta = json.loads((tmp_path / "run" / "meta.json").read_text())
    assert meta["settings"]["n_candidates"] == 5 and meta["environment"]["backend"] == "fake"


def test_resume_after_disconnect(setup, tmp_path):
    qs, pb = setup
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="disconnect"):
        _run(qs, pb, out, backend=FakeBackend(fail_after_calls=1))  # 1 batch of 4 saved, then "disconnect"
    assert len(read_generations(out / "candidates.jsonl")) == 4

    backend = FakeBackend()
    _run(qs, pb, out, backend=backend)  # resume
    assert backend.calls == 2  # only the 6 remaining questions (batches of 4 + 2)
    recs = read_generations(out / "candidates.jsonl")
    assert len(recs) == 10

    # same output as an uninterrupted run
    clean = read_generations(_run(qs, pb, tmp_path / "clean"))
    assert {k: v["candidates"] for k, v in recs.items()} == {k: v["candidates"] for k, v in clean.items()}


def test_half_written_line_is_repaired(setup, tmp_path):
    qs, pb = setup
    out = tmp_path / "run"
    _run(qs[:4], pb, out)
    with open(out / "candidates.jsonl", "a") as f:
        f.write('{"question_id": 999, "db_id": "x", "cand')  # crash mid-write
    _run(qs, pb, out)
    lines = (out / "candidates.jsonl").read_text().splitlines()
    assert len(lines) == 10 and all(json.loads(l) for l in lines)


def test_repair_tail(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}\n{"c"')
    repair_tail(p)
    assert p.read_text() == '{"a": 1}\n{"b": 2}\n'


def test_refuses_to_mix_settings(setup, tmp_path):
    qs, pb = setup
    out = tmp_path / "run"
    _run(qs[:2], pb, out)
    with pytest.raises(ValueError, match="different settings"):
        _run(qs, pb, out, gen={**GEN, "temperature": 0.5})


def test_samples_differ_and_are_reproducible(setup, tmp_path):
    qs, pb = setup
    a = read_generations(_run(qs, pb, tmp_path / "a"))
    b = read_generations(_run(qs, pb, tmp_path / "b"))
    assert a == b  # same seeds -> same queries
    distinct = {c["sql"] for r in a.values() for c in r["candidates"]}
    assert len(distinct) > 1  # different seeds -> different samples
