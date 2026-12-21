"""Generate candidate SQL queries with the language model (Step 2).

Typical use on Colab (GPU):
    python scripts/04_generate_candidates.py --run-name pilot100 --sample 100
    python scripts/04_generate_candidates.py --run-name full
    python scripts/04_generate_candidates.py --run-name full --out-root /content/drive/MyDrive/sqlgate/generations

On a laptop (no GPU):
    python scripts/04_generate_candidates.py --dry-run                      # prompt lengths only
    python scripts/04_generate_candidates.py --run-name smoke --ids 721     # specific questions
    python scripts/04_generate_candidates.py --backend fake --run-name test --limit 5

Hosted open-weight model, no GPU (needs TINKER_API_KEY):
    python scripts/04_generate_candidates.py --backend tinker --model Qwen/Qwen3.8-27B:peft:262144:serving \
        --run-name qwen38_27b --sample 20

Re-running the same command resumes: questions already saved in the run folder are skipped.
"""

from __future__ import annotations

import argparse
import os
import random
import statistics as st
import sys
import traceback
from pathlib import Path

from sqlgate.config import load_config
from sqlgate.data.bird import BirdDataset
from sqlgate.generation.generator import generate_run
from sqlgate.generation.prompts import PromptBuilder


def chatml(messages: list[dict[str, str]]) -> str:
    """Qwen2.5's chat template, written out (used only to count tokens in --dry-run)."""
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n"


def dry_run(questions, builder: PromptBuilder, model: str, max_model_len: int, max_new_tokens: int) -> None:
    from tokenizers import Tokenizer  # pip install tokenizers (in the dev extras)

    base_model = model.removesuffix("-AWQ")  # same tokenizer as the full-precision model
    tok = Tokenizer.from_pretrained(base_model)
    lens = {q.question_id: len(tok.encode(chatml(builder.messages(q))).ids) for q in questions}
    values = sorted(lens.values())
    print(f"Prompt tokens over {len(values)} questions: median {st.median(values):.0f}, "
          f"90th pct {values[int(0.9 * (len(values) - 1))]}, max {values[-1]}")
    for db in sorted({q.db_id for q in questions}):
        print(f"  schema {db:26s} {len(tok.encode(builder.schema_text(db)).ids):6d} tokens")
    too_long = [qid for qid, n in lens.items() if n + max_new_tokens > max_model_len]
    print(f"Prompts too long for max_model_len={max_model_len} with {max_new_tokens} new tokens: {len(too_long)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-name", default="full", help="output folder name under --out-root")
    parser.add_argument("--out-root", default=None, help="default: paths.generations from the config")
    parser.add_argument("--backend", choices=["vllm", "fake", "tinker", "tinker-sdk"], default=None, help="default: generation.backend")
    parser.add_argument("--limit", type=int, default=None, help="first N questions (by question_id)")
    parser.add_argument("--sample", type=int, default=None, help="random N questions (fixed seed), for pilots")
    parser.add_argument("--ids", type=int, nargs="+", default=None, help="only these question_ids")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="questions per batch (each = 6 requests). A crash loses at most one batch")
    parser.add_argument("--model", default=None, help="override generation.model (recorded in meta.json)")
    parser.add_argument("--reasoning-effort", default="none", help="tinker only; 'keep' = the model's default")
    parser.add_argument("--workers", type=int, default=32, help="tinker only: requests in parallel")
    parser.add_argument("--dry-run", action="store_true", help="only report prompt lengths")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen = cfg["generation"]
    if args.model:
        gen["model"] = args.model
    ds = BirdDataset.from_config(cfg)
    questions = ds.questions(cfg["data"]["max_questions"])
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q.question_id in wanted]
        missing = wanted - {q.question_id for q in questions}
        if missing:
            sys.exit(f"Unknown question_ids: {sorted(missing)}")
    if args.sample:
        questions = sorted(random.Random(cfg["seed"]).sample(questions, args.sample), key=lambda q: q.question_id)
    if args.limit:
        questions = questions[: args.limit]

    builder = PromptBuilder(ds, n_examples=gen["prompt"]["n_examples"], max_value_len=gen["prompt"]["max_value_len"])

    if args.dry_run:
        dry_run(questions, builder, gen["model"], gen["max_model_len"], gen["max_new_tokens"])
        return

    backend_name = args.backend or gen["backend"]
    if backend_name == "tinker-sdk":
        from sqlgate.generation.tinker_sdk_backend import TinkerSDKBackend

        backend = TinkerSDKBackend(gen["model"])
    elif backend_name == "tinker":
        from sqlgate.generation.tinker_backend import TinkerBackend

        backend = TinkerBackend(gen["model"], None if args.reasoning_effort == "keep" else args.reasoning_effort,
                                workers=args.workers)
    elif backend_name == "fake":
        from sqlgate.generation.backends import FakeBackend

        backend = FakeBackend()
    else:
        from sqlgate.generation.backends import VLLMBackend

        print(f"Loading {gen['model']} with vLLM (takes 2-3 min) ...", flush=True)
        backend = VLLMBackend(gen["model"], max_model_len=gen["max_model_len"], seed=cfg["seed"])

    out_root = Path(args.out_root) if args.out_root else cfg["paths"]["generations"]
    status = 0
    try:
        out_path = generate_run(questions, builder, backend, gen, out_root / args.run_name,
                                base_seed=cfg["seed"], batch_size=args.batch_size,
                                log=lambda msg: print(msg, flush=True),
                                extra_settings={"backend": backend_name} if backend_name.startswith("tinker") else None)
        print(f"Done. Output: {out_path}", flush=True)
    except BaseException:  # includes Ctrl-C / notebook interrupt
        traceback.print_exc()
        print("Stopped. Saved batches are kept: run the same command again to continue.", flush=True)
        status = 1
    finally:
        if hasattr(backend, "usage"):
            import json

            usage_path = out_root / args.run_name / "usage.jsonl"
            with open(usage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(backend.usage) + "\n")
            print(f"API usage this session: {backend.usage}", flush=True)
        try:
            backend.close()
        except Exception:
            traceback.print_exc()

    if backend_name == "vllm":
        # Everything is saved and closed. Exit now, on success *and* on failure, instead of waiting
        # on vLLM's own shutdown, which in the pilot never finished and kept the notebook cell running.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(status)
    return status


if __name__ == "__main__":
    sys.exit(main())
