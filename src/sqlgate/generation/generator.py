"""Generate candidate SQL for many questions, saving as we go so a disconnect loses at most one batch.

Output folder (one per run, e.g. data/generations/full_v2/):
  meta.json         - model, sampling settings, prompt version, environment. A run can only be resumed
                      with exactly the same settings, so one run never mixes two setups.
  parts/part-*.jsonl - one file per finished batch, written in one go (temp file, then rename).
                      A crash or a killed Colab VM loses at most the batch in progress, and can never
                      leave a half-written or half-uploaded file behind (which matters on Google Drive,
                      where an appended file is re-uploaded in the background and may be cut off).
  candidates.jsonl  - all records, one line per question sorted by question_id. Written when a run
                      completes; this is the file later steps read. Each line:
                      {question_id, db_id, prompt_hash,
                       greedy:     {sql, text, extraction, tokens, logprobs, ranks, top_logprobs,
                                    n_tokens, finish_reason, seed},
                       candidates: [5 x the same fields]}
  batches.jsonl     - timing per batch (questions, seconds, tokens generated). Informational only.

Seeds: sample i of question q uses seed = base_seed * 100000 + q * 10 + i, so a rerun reproduces
the same queries. The greedy query (temperature 0) doesn't depend on a seed.

Older runs wrote only candidates.jsonl, appending one batch at a time. Reading and resuming still
handles that layout.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from sqlgate.data.bird import Question
from sqlgate.generation.backends import Backend, RawOutput, Request
from sqlgate.generation.prompts import PROMPT_VERSION, PromptBuilder, extract_sql, prompt_hash

GREEDY_INDEX = 9  # seed slot for the greedy query (samples use 0..n-1)
CANDIDATES = "candidates.jsonl"
PARTS = "parts"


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
        "top_k_logprobs": gen_cfg.get("top_k_logprobs", 0),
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
        "top_logprobs": [[round(x, 4) for x in step] for step in raw.top_logprobs],
        "seed": seed,
    }


# ---------- files ----------


def write_atomic(path: Path, text: str) -> None:
    """Write a whole file so it either appears complete or not at all."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def repair_tail(path: Path) -> None:
    """If a crash left a half-written last line, cut it off so new lines aren't glued onto it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Records of a JSONL file. Unreadable lines are skipped: those questions count as not done."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "question_id" in rec:
                yield rec


def _record_files(run_dir: Path) -> list[Path]:
    files = sorted((run_dir / PARTS).glob("part-*.jsonl")) if (run_dir / PARTS).is_dir() else []
    if (run_dir / CANDIDATES).exists():
        files.append(run_dir / CANDIDATES)
    return files


def read_generations(path: Path) -> dict[int, dict[str, Any]]:
    """question_id -> saved generation record.

    `path` is a run folder (reads candidates.jsonl and every part file, so it also works on a run
    that hasn't finished) or a single JSONL file.
    """
    path = Path(path)
    files = _record_files(path) if path.is_dir() else [path]
    out: dict[int, dict[str, Any]] = {}
    for f in files:
        for rec in _read_jsonl(f):
            out.setdefault(int(rec["question_id"]), rec)
    return out


def load_done_ids(run_dir: Path) -> set[int]:
    return set(read_generations(run_dir)) if Path(run_dir).exists() else set()


def consolidate(run_dir: Path) -> Path:
    """Write every record of the run into candidates.jsonl, sorted by question_id."""
    run_dir = Path(run_dir)
    recs = read_generations(run_dir)
    write_atomic(run_dir / CANDIDATES, "".join(json.dumps(recs[q], ensure_ascii=False) + "\n" for q in sorted(recs)))
    return run_dir / CANDIDATES


def _check_or_write_meta(out_dir: Path, settings: dict[str, Any], backend_info: dict[str, Any]) -> None:
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old["settings"] != settings:
            keys = set(settings) | set(old["settings"])
            diff = {k: (old["settings"].get(k), settings.get(k)) for k in sorted(keys)
                    if old["settings"].get(k) != settings.get(k)}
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
    write_atomic(meta_path, json.dumps(meta, indent=2))


# ---------- the run ----------


def generate_run(
    questions: list[Question],
    builder: PromptBuilder,
    backend: Backend,
    gen_cfg: dict[str, Any],
    out_dir: Path,
    base_seed: int,
    batch_size: int = 64,
    log: Callable[[str], None] = print,
    extra_settings: dict[str, Any] | None = None,
) -> Path:
    """Generate for every question not yet saved in out_dir. Returns the path of candidates.jsonl.

    `extra_settings` are added to the run's settings in meta.json (e.g. a repair round's prompt version
    and source run); they override the defaults and must also match on resume."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    out_dir = Path(out_dir)
    (out_dir / PARTS).mkdir(parents=True, exist_ok=True)
    settings = {**run_settings(gen_cfg, base_seed), **(extra_settings or {})}
    env = backend.info()
    _check_or_write_meta(out_dir, settings, env)
    session_gpu = env.get("gpu") or env.get("backend")  # recorded per batch: a run may be resumed elsewhere

    repair_tail(out_dir / CANDIDATES)  # older runs appended to this file
    done = load_done_ids(out_dir)
    # Same-database questions together, so the shared schema prefix stays in vLLM's cache.
    todo = sorted((q for q in questions if q.question_id not in done), key=lambda q: (q.db_id, q.question_id))
    log(f"{len(questions)} questions: {len(questions) - len(todo)} already done, {len(todo)} to go")

    n = settings["n_candidates"]
    top_k = settings["top_k_logprobs"]
    per_q = (1 if settings["greedy"] else 0) + n
    t_run = time.time()
    for b in range(0, len(todo), batch_size):
        batch = todo[b : b + batch_size]
        requests: list[Request] = []
        for q in batch:
            msgs = builder.messages(q)
            if settings["greedy"]:
                requests.append(Request(msgs, 0.0, 1.0, settings["max_new_tokens"],
                                        sample_seed(base_seed, q.question_id, GREEDY_INDEX), top_k))
            for i in range(n):
                requests.append(Request(msgs, settings["temperature"], settings["top_p"], settings["max_new_tokens"],
                                        sample_seed(base_seed, q.question_id, i), top_k))

        t0 = time.time()
        raws = backend.generate(requests)
        elapsed = time.time() - t0
        if len(raws) != len(requests):
            raise RuntimeError(f"backend returned {len(raws)} outputs for {len(requests)} requests")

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
            lines.append(json.dumps(record, ensure_ascii=False) + "\n")

        # One new file per batch. The name is unique, so a later batch never overwrites a saved one.
        part = out_dir / PARTS / f"part-{batch[0].question_id:05d}-{time.time_ns()}.jsonl"
        write_atomic(part, "".join(lines))
        gen_tokens = sum(len(r.tokens) for r in raws)
        with open(out_dir / "batches.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"questions": len(batch), "requests": len(requests), "seconds": round(elapsed, 2),
                                "generated_tokens": gen_tokens, "gpu": session_gpu, "part": part.name,
                                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
        done_now = b + len(batch)
        rate = (time.time() - t_run) / done_now
        log(f"  {done_now}/{len(todo)} questions  ({elapsed:.0f}s this batch, {gen_tokens / max(elapsed, 1e-9):.0f} tok/s, "
            f"~{rate * (len(todo) - done_now) / 60:.0f} min left)")

    out_path = consolidate(out_dir)
    missing = {q.question_id for q in questions} - set(read_generations(out_path))
    if missing:
        raise RuntimeError(f"{len(missing)} questions missing after the run, e.g. {sorted(missing)[:5]}")
    log(f"All {len(questions)} questions saved in {out_path}")
    return out_path
