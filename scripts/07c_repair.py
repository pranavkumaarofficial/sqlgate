"""Repair round: prepare repair prompts (laptop), then generate repaired queries (GPU) (Step 7).

1. Laptop, no GPU: diagnose every question the gate sent to repair and save its repair prompt.
    python scripts/07c_repair.py prepare                          # source full_v2, run name repair_r1
    python scripts/07c_repair.py prepare --show 1471              # print one question's repair prompt

2. Colab GPU: generate 5 samples + 1 greedy query per prompt, exactly like Step 2 (resumable).
    python scripts/07c_repair.py generate --run-name repair_r1 --out-root /content/drive/MyDrive/sqlgate/generations
    python scripts/07c_repair.py generate --run-name smoke_repair --backend fake --limit 3    # laptop test

3. Laptop: execute, label and featurise the repair run with the usual scripts, then re-check it:
    python scripts/05_execute_and_label.py --run repair_r1
    python scripts/06_extract_features.py --run repair_r1
    python scripts/07d_recheck_repairs.py --run repair_r1

Files
  data/repair/<run>/prompts.jsonl   one line per question: question_id, db_id, messages, the attempts
                                    and checks that went into the prompt. The GPU step needs only this
                                    file (copy it to Drive next to the generations folder).
  data/repair/<run>/summary.txt     what was prepared
  data/generations/<run>/           the generated queries, same format as Step 2

A second round repairs what the first did not fix: prepare --source repair_r1 --decisions
results/repair/repair_r1/decisions.csv --run-name repair_r2. agent.max_repair_attempts caps rounds.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import pandas as pd

from sqlgate.agent.repair_agent import (REPAIR_PROMPT_VERSION, StoredPrompts, build_context, fit_messages,
                                        repair_messages)
from sqlgate.agent.tools import SchemaTools
from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset, Question
from sqlgate.execution.runner import read_executions
from sqlgate.generation.generator import generate_run, read_generations, write_atomic
from sqlgate.generation.prompts import PromptBuilder


def chatml(messages: list[dict[str, str]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"


def prepare(cfg, args) -> int:
    rounds = cfg.get("agent", {}).get("max_repair_attempts", 3)
    if args.round > rounds:
        sys.exit(f"round {args.round} > agent.max_repair_attempts = {rounds}")
    gen_cfg = cfg["generation"]
    ds = BirdDataset.from_config(cfg)
    questions = {q.question_id: q for q in ds.questions()}
    gens = read_generations(cfg["paths"]["generations"] / args.source)
    execs = read_executions(cfg["paths"]["executions"] / args.source / "executions.jsonl")
    decisions_path = Path(args.decisions or cfg["paths"]["results"] / "gate" / args.source / "decisions.csv")
    dec = pd.read_csv(decisions_path)
    ids = sorted(dec.loc[dec["decision"] == "repair", "question_id"].astype(int))
    if args.ids:
        ids = [i for i in ids if i in set(args.ids)]
    if args.limit:
        ids = ids[: args.limit]

    base = PromptBuilder(ds, n_examples=gen_cfg["prompt"]["n_examples"], max_value_len=gen_cfg["prompt"]["max_value_len"])
    tools = SchemaTools(ds)
    if args.show is not None:
        q = questions[args.show]
        ctx = build_context(q, gens[q.question_id], execs[q.question_id], tools)
        for m in repair_messages(base, q, ctx):
            print(f"===== {m['role']}\n{m['content']}")
        return 0

    out_dir = cfg["paths"]["repair"] / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = gen_cfg["max_model_len"] - gen_cfg["max_new_tokens"]
    count_tokens = token_counter(gen_cfg["model"])
    lines, kinds, n_attempts, lens, shrunk = [], collections.Counter(), [], [], 0
    for k, qid in enumerate(ids, 1):
        q = questions[qid]
        full = build_context(q, gens[qid], execs[qid], tools)
        msgs, ctx, n_tok = fit_messages(base, q, full, count_tokens, limit)
        shrunk += ctx is not full
        lens.append(n_tok)
        for h in ctx.hints:
            kinds[_kind(h)] += 1
        n_attempts.append(len(ctx.attempts))
        lines.append(json.dumps({"question_id": qid, "db_id": q.db_id, "round": args.round, "source_run": args.source,
                                 "prompt_version": REPAIR_PROMPT_VERSION, "messages": msgs, "hints": ctx.hints,
                                 "attempts": [{"sql": a.sql, "votes": a.votes, "outcome": a.outcome}
                                              for a in ctx.attempts]}, ensure_ascii=False) + "\n")
        if k % 200 == 0:
            print(f"  {k}/{len(ids)} prepared", flush=True)
    write_atomic(out_dir / "prompts.jsonl", "".join(lines))

    report = [f"Repair round {args.round} ({REPAIR_PROMPT_VERSION}): {len(ids)} questions from {args.source} "
              f"(decision = repair in {decisions_path})",
              f"Attempts shown per question: {dict(sorted(collections.Counter(n_attempts).items()))}",
              "Checks added (questions can have several):"]
    report += [f"  {n:5d}  {k}" for k, n in kinds.most_common()]
    lens.sort()
    report.append(f"Prompt tokens: median {lens[len(lens) // 2]}, max {lens[-1]} (limit {limit} = max_model_len - "
                  f"max_new_tokens); shortened to fit: {shrunk}; still over: {sum(n > limit for n in lens)}")
    report.append(f"Saved {out_dir / 'prompts.jsonl'}")
    (out_dir / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


def token_counter(model: str):
    """Token count of a prompt with Qwen's tokenizer (`pip install tokenizers`, in the dev extras).
    Without it, a conservative estimate of 2.5 characters per token."""
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(model.removesuffix("-AWQ"))
        return lambda msgs: len(tok.encode(chatml(msgs)).ids)
    except Exception as e:  # not installed, or no network
        print(f"Exact token counts unavailable ({type(e).__name__}); estimating from characters", flush=True)
        return lambda msgs: int(len(chatml(msgs)) / 2.5)


def _kind(hint: str) -> str:
    for key, name in [("does not exist", "missing column/table -> similar names"), ("is stored as", "value stored differently"),
                      ("was not found", "value not found"), ("integers on both sides", "integer division"),
                      ("columns: return only", "several columns"), ("NULL", "NULLs in the answer"),
                      ("disagree", "samples disagree"), ("ambiguous", "ambiguous column"),
                      ("failed with", "other error"), ("Notes on the columns", "column notes")]:
        if key in hint:
            return name
    return "other"


def generate(cfg, args) -> int:
    gen = cfg["generation"]
    prompts_path = Path(args.prompts or cfg["paths"]["repair"] / args.run_name / "prompts.jsonl")
    recs = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        recs = recs[: args.limit]
    questions = [Question(r["question_id"], r["db_id"], "", "", "", "") for r in recs]
    builder = StoredPrompts({r["question_id"]: r["messages"] for r in recs})
    extra = {"prompt_version": recs[0]["prompt_version"], "source_run": recs[0]["source_run"], "round": recs[0]["round"],
             "prompts_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest()[:16]}

    backend_name = args.backend or gen["backend"]
    if backend_name == "fake":
        from sqlgate.generation.backends import FakeBackend

        backend = FakeBackend()
    else:
        from sqlgate.generation.backends import VLLMBackend

        print(f"Loading {gen['model']} with vLLM (takes 2-3 min) ...", flush=True)
        backend = VLLMBackend(gen["model"], max_model_len=gen["max_model_len"], seed=cfg["seed"])

    out_root = Path(args.out_root) if args.out_root else cfg["paths"]["generations"]
    status = 0
    try:
        out = generate_run(questions, builder, backend, gen, out_root / args.run_name, base_seed=cfg["seed"],
                           batch_size=args.batch_size, log=lambda m: print(m, flush=True), extra_settings=extra)
        print(f"Done. Output: {out}", flush=True)
    except BaseException:
        traceback.print_exc()
        print("Stopped. Saved batches are kept: run the same command again to continue.", flush=True)
        status = 1
    finally:
        try:
            backend.close()
        except Exception:
            traceback.print_exc()
    if backend_name == "vllm":  # same reason as scripts/04: don't wait on vLLM's own shutdown
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="laptop: diagnose and write repair prompts")
    p.add_argument("--source", default="full_v2", help="generation run whose answers are repaired")
    p.add_argument("--decisions", default=None, help="default: results/gate/<source>/decisions.csv")
    p.add_argument("--run-name", default="repair_r1")
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--ids", type=int, nargs="+", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--show", type=int, default=None, help="print this question's repair prompt and stop")
    g = sub.add_parser("generate", help="GPU: generate repaired queries from the prepared prompts")
    g.add_argument("--run-name", default="repair_r1")
    g.add_argument("--prompts", default=None, help="default: data/repair/<run-name>/prompts.jsonl")
    g.add_argument("--out-root", default=None, help="default: paths.generations")
    g.add_argument("--backend", choices=["vllm", "fake"], default=None)
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    return prepare(cfg, args) if args.cmd == "prepare" else generate(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
