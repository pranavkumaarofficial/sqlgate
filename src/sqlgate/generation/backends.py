"""Model backends: the one piece of code that talks to the language model.

A backend takes a batch of requests (chat messages + sampling settings) and returns, for each request,
the generated text with per-token log-probabilities.

  VLLMBackend - the real model on a GPU (Colab T4). Imports vllm only when created.
  FakeBackend - canned answers with made-up probabilities, so the rest of the pipeline can be
                tested on a laptop without a GPU.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Request:
    messages: list[dict[str, str]]
    temperature: float
    top_p: float
    max_tokens: int
    seed: int
    top_k_logprobs: int = 0  # also return the k most likely tokens' log-probs at each step (0 = off)


@dataclass
class RawOutput:
    text: str
    tokens: list[str] = field(default_factory=list)       # decoded text of each generated token
    logprobs: list[float] = field(default_factory=list)   # log-probability of each chosen token
    ranks: list[int] = field(default_factory=list)        # 1 = the model's top choice at that step
    top_logprobs: list[list[float]] = field(default_factory=list)  # per step: the k highest log-probs, descending
    finish_reason: str = "stop"                           # "stop" or "length" (hit max_tokens)


class Backend(Protocol):
    name: str

    def generate(self, requests: list[Request]) -> list[RawOutput]: ...

    def info(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


# ---------- real model ----------


class VLLMBackend:
    """vLLM on a CUDA GPU. Settings chosen for a T4: float16 (no bf16), prefix caching on."""

    name = "vllm"

    def __init__(self, model: str, max_model_len: int, seed: int = 42, gpu_memory_utilization: float = 0.90):
        import os

        # vLLM prints hundreds of INFO lines. Keep warnings and errors only (set before vllm is imported).
        os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
        from vllm import LLM  # imported here so the package works without vllm installed

        self.model = model
        self.llm = LLM(
            model=model,
            dtype="half",
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
        )

    def generate(self, requests: list[Request]) -> list[RawOutput]:
        from vllm import SamplingParams

        params = [
            SamplingParams(
                n=1,
                temperature=r.temperature,
                top_p=r.top_p if r.temperature > 0 else 1.0,
                max_tokens=r.max_tokens,
                seed=r.seed,
                # vLLM returns the chosen token's log-prob plus the top-k alternatives at each step.
                # These are the model's raw log-probs (before temperature / top-p), so samples drawn
                # at temperature 0.8 and the greedy query are scored on the same scale.
                logprobs=max(1, r.top_k_logprobs),
            )
            for r in requests
        ]
        results = self.llm.chat([r.messages for r in requests], sampling_params=params, use_tqdm=False)
        outputs = []
        for res, req in zip(results, requests):
            out = res.outputs[0]
            k = req.top_k_logprobs
            tokens, logprobs, ranks, tops = [], [], [], []
            for step, token_id in enumerate(out.token_ids):
                entries = out.logprobs[step]
                lp = entries[token_id]
                tokens.append(lp.decoded_token or "")
                logprobs.append(float(lp.logprob))
                ranks.append(int(lp.rank) if lp.rank is not None else -1)
                if k:
                    # entries = top-k plus the chosen token when it is outside the top k: keep the k best
                    top = sorted((float(e.logprob) for e in entries.values()), reverse=True)[:k]
                    if len(top) < k:
                        # Fail on the first batch instead of producing a whole run without these numbers.
                        raise RuntimeError(f"vLLM returned {len(top)} log-probs per step, expected {k}")
                    tops.append(top)
            outputs.append(
                RawOutput(text=out.text, tokens=tokens, logprobs=logprobs, ranks=ranks, top_logprobs=tops,
                          finish_reason=out.finish_reason or "stop")
            )
        return outputs

    def info(self) -> dict[str, Any]:
        import torch
        import vllm

        return {
            "backend": self.name,
            "model": self.model,
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    def close(self) -> None:
        """Shut vLLM down, including its background engine process.

        In the pilot, that process outlived the script and kept the notebook cell running after
        all work was saved. So: ask vLLM to shut down, then stop any child process still alive.
        """
        import multiprocessing

        engine = getattr(self.llm, "llm_engine", None)
        for obj in (engine, getattr(engine, "engine_core", None)):
            shutdown = getattr(obj, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
        for child in multiprocessing.active_children():
            child.terminate()
            child.join(timeout=10)
            if child.is_alive():
                child.kill()


# ---------- fake model for tests ----------


class FakeBackend:
    """Deterministic stand-in for the model. The answer depends on (prompt, seed), so different
    seeds give different 'samples' and the same seed always gives the same output."""

    name = "fake"

    def __init__(self, fail_after_calls: int | None = None):
        self.calls = 0
        self.fail_after_calls = fail_after_calls  # simulate a Colab disconnect

    def generate(self, requests: list[Request]) -> list[RawOutput]:
        if self.fail_after_calls is not None and self.calls >= self.fail_after_calls:
            raise RuntimeError("simulated disconnect")
        self.calls += 1
        outs = []
        for r in requests:
            digest = hashlib.sha256(f"{r.messages[-1]['content']}|{r.seed}|{r.temperature}".encode()).digest()
            k = 0 if r.temperature == 0 else digest[0] % 3
            sql = ["SELECT COUNT(*) FROM t", "SELECT COUNT(id) FROM t", "SELECT * FROM t"][k]
            tokens = ["```sql\n", *sql.split(" "), "\n```"]
            tokens = [tokens[0]] + [t + " " for t in tokens[1:-2]] + tokens[-2:]
            logprobs = [round(-((digest[i % len(digest)] % 50) / 100), 4) for i in range(len(tokens))]
            ranks = [1 if lp > -0.3 else 2 for lp in logprobs]
            # top-k consistent with the rank: the chosen token is first, or second behind a better one
            tops = [([lp] if rank == 1 else [round(lp + 0.1, 4), lp])
                    + [round(lp - j - 1, 4) for j in range(r.top_k_logprobs)]
                    for lp, rank in zip(logprobs, ranks)]
            tops = [t[: r.top_k_logprobs] for t in tops] if r.top_k_logprobs else []
            outs.append(RawOutput(text="".join(tokens), tokens=tokens, logprobs=logprobs, ranks=ranks,
                                  top_logprobs=tops))
        return outs

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": "fake"}

    def close(self) -> None:
        pass
