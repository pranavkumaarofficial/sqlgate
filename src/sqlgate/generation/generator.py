"""Generate candidate SQL for many questions, saving as we go so a disconnect loses at most one batch.

Output folder (one per run, e.g. data/generations/pilot100/):
  meta.json         - model, sampling settings, prompt version, environment. A run can only be resumed
                      with exactly the same settings, so one run never mixes two setups.
  candidates.jsonl  - one line per question:
                      {question_id, db_id, prompt_hash,
                       greedy:     {sql, text, extraction, tokens, logprobs, ranks, n_tokens, finish_reason, seed},
                       candidates: [5 x the same fields]}
  batches.jsonl     - timing per batch (questions, seconds, tokens generated)

Seeds: sample i of question q uses seed = base_seed * 100000 + q * 10 + i, so a rerun reproduces
the same queries. The greedy query (temperature 0) doesn't depend on a seed.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sqlgate.data.bird import Question
from sqlgate.generation.backends import Backend, RawOutput, Request
from sqlgate.generation.prompts import PROMPT_VERSION, PromptBuilder, extract_sql, prompt_hash

GREEDY_INDEX = 9  # seed slot for the greedy query (samples use 0..n-1)


def sample_seed(base_seed: int, question_id: int, i: int) -> int:
    return base_seed * 100_000 + question_id * 10 + i


def run_settings(gen_cfg: dict[str, Any], base_seed: int) -> dict[str, Any]:
    """The settings that define a run. Resuming requires these to match exactly."""
    return {
        "model": gen_cfg["model"],
        "prompt_version": PROMPT_VERSION,
        "prompt": gen_cfg["prompt"],
        "greedy": gen_cfg["greedy"],
        "n_candidates": gen_cfg["n_candidates"],
        "temperature": gen_cfg["temperature"],
        "top_p": gen_cfg["top_p"],
        "max_new_tokens": gen_cfg["max_new_tokens"],
        "seed": base_seed,
    }


def _sample_record(raw: RawOutput, seed: int | None) -> dict[str, Any]:
    sql, how = extract_sql(raw.text)
    return {
        "sql": sql,
        "extraction": how,
        "text": raw.text,
        "finish_reason": raw.finish_reason,
        "n_tokens": len(raw.tokens),
        "tokens": raw.tokens,
        "logprobs": [round(x, 5) for x in raw.logprobs],
        "ranks": raw.ranks,
        "seed": seed,
    }


def repair_tail(path: Path) -> None:
    """If a crash left a half-written last line, cut it off so new lines aren't glued onto it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def load_done_ids(path: Path) -> set[int]:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["question_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # a half-written last line from a crash; that question is redone
    return done


def _check_or_write_meta(out_dir: Path, settings: dict[str, Any], backend_info: dict[str, Any]) -> None:
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["settings"] != settings:
            diff = {k: (old["settings"].get(k), settings.get(k)) for k in settings if old["settings"].get(k) != settings.get(k)}
            raise ValueError(
                f"{out_dir} was started with different settings {diff}. "
                "Use a new --run-name instead of mixing two setups in one run."
            )
        return
    meta = {
        "settings": settings,
        "environment": backend_info,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def generate_run(
    questions: list[Question],
    builder: PromptBuilder,
    backend: Backend,
    gen_cfg: dict[str, Any],
    out_dir: Path,
    base_seed: int,
    batch_size: int = 32,
    log: Callable[[str], None] = print,
) -> Path:
    """Generate for every question not yet in out_dir/candidates.jsonl. Returns that file's path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = run_settings(gen_cfg, base_seed)
    env = backend.info()
    _check_or_write_meta(out_dir, settings, env)
    session_gpu = env.get("gpu") or env.get("backend")  # recorded per batch: a run may be resumed elsewhere

    out_path = out_dir / "candidates.jsonl"
    repair_tail(out_path)
    done = load_done_ids(out_path)
    # Same-database questions together, so the shared schema prefix stays in vLLM's cache.
    todo = sorted((q for q in questions if q.question_id not in done), key=lambda q: (q.db_id, q.question_id))
    log(f"{len(questions)} questions: {len(done & {q.question_id for q in questions})} already done, {len(todo)} to go")

    n = settings["n_candidates"]
    t_run = time.time()
    for b in range(0, len(todo), batch_size):
        batch = todo[b : b + batch_size]
        requests: list[Request] = []
        for q in batch:
            msgs = builder.messages(q)
            if settings["greedy"]:
                requests.append(Request(msgs, 0.0, 1.0, settings["max_new_tokens"], sample_seed(base_seed, q.question_id, GREEDY_INDEX)))
            for i in range(n):
                requests.append(Request(msgs, settings["temperature"], settings["top_p"], settings["max_new_tokens"],
                                        sample_seed(base_seed, q.question_id, i)))

        t0 = time.time()
        raws = backend.generate(requests)
        elapsed = time.time() - t0
        assert len(raws) == len(requests)

        per_q = (1 if settings["greedy"] else 0) + n
        lines = []
        for j, q in enumerate(batch):
            chunk = raws[j * per_q : (j + 1) * per_q]
            reqs = requests[j * per_q : (j + 1) * per_q]
            greedy = _sample_record(chunk[0], None) if settings["greedy"] else None
            samples = chunk[1:] if settings["greedy"] else chunk
            sample_reqs = reqs[1:] if settings["greedy"] else reqs
            record = {
                "question_id": q.question_id,
                "db_id": q.db_id,
                "prompt_hash": prompt_hash(reqs[0].messages),
                "greedy": greedy,
                "candidates": [_sample_record(r, rq.seed) for r, rq in zip(samples, sample_reqs)],
            }
            lines.append(json.dumps(record, ensure_ascii=False))

        with open(out_path, "a", encoding="utf-8") as f:  # one write per batch: a crash loses at most this batch
            f.write("\n".join(lines) + "\n")
        gen_tokens = sum(len(r.tokens) for r in raws)
        with open(out_dir / "batches.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"questions": len(batch), "requests": len(requests), "seconds": round(elapsed, 2),
                                "generated_tokens": gen_tokens, "gpu": session_gpu,
                                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        done_now = b + len(batch)
        rate = (time.time() - t_run) / done_now
        log(f"  {done_now}/{len(todo)} questions  ({elapsed:.0f}s this batch, {gen_tokens / max(elapsed, 1e-9):.0f} tok/s, "
            f"~{rate * (len(todo) - done_now) / 60:.0f} min left)")
    return out_path


def read_generations(path: Path) -> dict[int, dict[str, Any]]:
    """question_id -> saved generation record."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["question_id"]] = rec
    return out

