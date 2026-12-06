import json

import pytest

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.generation.backends import FakeBackend
from sqlgate.generation.generator import generate_run, read_generations, repair_tail, run_settings, sample_seed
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
    k = GEN["top_k_logprobs"]
    for s in [r["greedy"], *r["candidates"]]:
        assert s["sql"].startswith("SELECT") and s["extraction"] == "code_block"
        assert len(s["tokens"]) == len(s["logprobs"]) == len(s["ranks"]) == len(s["top_logprobs"]) == s["n_tokens"]
        for lp, rank, top in zip(s["logprobs"], s["ranks"], s["top_logprobs"]):
            assert len(top) == k and top == sorted(top, reverse=True)
            assert lp <= top[0] and (rank != 1 or lp == top[0])
    assert [c["seed"] for c in r["candidates"]] == [sample_seed(42, qs[0].question_id, i) for i in range(5)]
    meta = json.loads((tmp_path / "run" / "meta.json").read_text())
    assert meta["settings"]["n_candidates"] == 5 and meta["environment"]["backend"] == "fake"
    assert meta["settings"]["top_k_logprobs"] == k
    assert path.name == "candidates.jsonl" and len(path.read_text().splitlines()) == len(qs)


def test_resume_after_disconnect(setup, tmp_path):
    qs, pb = setup
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="disconnect"):
        _run(qs, pb, out, backend=FakeBackend(fail_after_calls=1))  # 1 batch of 4 saved, then "disconnect"
    assert len(read_generations(out)) == 4  # readable from the part files before the run is complete
    assert not (out / "candidates.jsonl").exists()
    assert len(list((out / "parts").glob("part-*.jsonl"))) == 1

    backend = FakeBackend()
    _run(qs, pb, out, backend=backend)  # resume
    assert backend.calls == 2  # only the 6 remaining questions (batches of 4 + 2)
    recs = read_generations(out / "candidates.jsonl")
    assert len(recs) == 10 and read_generations(out) == recs

    # same output as an uninterrupted run
    clean = read_generations(_run(qs, pb, tmp_path / "clean"))
    assert {k: v["candidates"] for k, v in recs.items()} == {k: v["candidates"] for k, v in clean.items()}


def test_resume_old_single_file_layout(setup, tmp_path):
    """Runs from before the part files appended to candidates.jsonl; a crash could cut the last line."""
    qs, pb = setup
    out = tmp_path / "run"
    _run(qs[:4], pb, out)
    (out / "candidates.jsonl").write_text((out / "candidates.jsonl").read_text()
                                          + '{"question_id": 999, "db_id": "x", "cand')  # crash mid-write
    for p in (out / "parts").iterdir():
        p.unlink()
    backend = FakeBackend()
    _run(qs, pb, out, backend=backend)
    assert backend.calls == 2  # the 4 old questions are not redone
    lines = (out / "candidates.jsonl").read_text().splitlines()
    assert len(lines) == 10 and all(json.loads(l) for l in lines)
    assert [json.loads(l)["question_id"] for l in lines] == sorted(q.question_id for q in qs)


def test_corrupt_part_is_redone_without_losing_others(setup, tmp_path):
    """A part file cut off during upload: its readable records are kept, the rest are generated again."""
    qs, pb = setup
    out = tmp_path / "run"
    _run(qs[:4], pb, out)
    part = next((out / "parts").glob("part-*.jsonl"))
    lines = part.read_text().splitlines()
    part.write_text(lines[0] + "\n" + lines[1][:50])  # keep 1 record, cut the 2nd, lose 3rd and 4th
    (out / "candidates.jsonl").unlink()
    backend = FakeBackend()
    _run(qs, pb, out, backend=backend)
    assert backend.calls == 3  # 9 questions in batches of 4: 4 + 4 + 1
    assert sorted(read_generations(out / "candidates.jsonl")) == sorted(q.question_id for q in qs)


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
    with pytest.raises(ValueError, match="different settings"):
        _run(qs, pb, out, gen={**GEN, "top_k_logprobs": 0})


def test_refuses_to_resume_run_without_top_k(setup, tmp_path):
    """A run started before top-k log-probs existed (its settings have no such key) must not be extended."""
    qs, pb = setup
    out = tmp_path / "run"
    out.mkdir()
    old = {k: v for k, v in run_settings(GEN, 42).items() if k != "top_k_logprobs"}
    (out / "meta.json").write_text(json.dumps({"settings": old, "environment": {}}))
    with pytest.raises(ValueError, match="top_k_logprobs"):
        _run(qs, pb, out)


def test_samples_differ_and_are_reproducible(setup, tmp_path):
    qs, pb = setup
    a = read_generations(_run(qs, pb, tmp_path / "a"))
    b = read_generations(_run(qs, pb, tmp_path / "b"))
    assert a == b  # same seeds -> same queries
    distinct = {c["sql"] for r in a.values() for c in r["candidates"]}
    assert len(distinct) > 1  # different seeds -> different samples
