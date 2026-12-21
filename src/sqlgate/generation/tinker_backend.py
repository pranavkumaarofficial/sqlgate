"""Hosted open-weight models through Tinker's OpenAI-compatible API (no local GPU).

The model is called with the same prompts and sampling settings as the vLLM backend: temperature,
top-p, a seed, a token limit, and the top-k log-probabilities of every generated token. Reasoning is
switched off (`reasoning_effort`), so the reply is the SQL and its token probabilities describe it.

Differences from vLLM, recorded in each run's meta.json:
  - Log-probabilities come from the API. Whether they are taken before or after temperature is not
    documented, so confidence features are only compared within one backend.
  - The end-of-turn token is dropped from the returned tokens, as vLLM does.
  - `ranks` is the chosen token's position among the returned top-k (k + 1 if it is not among them).

Needs the environment variable TINKER_API_KEY. Uses only the standard library.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlgate.generation.backends import RawOutput, Request

BASE_URL = "https://serving.thinkingmachines.dev/prod/oai/api/v1"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _pieces_from_bytes(chunks: list[bytes]) -> list[str]:
    """One string per token that join to the decoded bytes, also when a character spans tokens."""
    pieces, done = [], b""
    pending = b""
    for c in chunks:
        pending += c
        try:
            pieces.append(pending.decode("utf-8"))
            done += pending
            pending = b""
        except UnicodeDecodeError:
            pieces.append("")  # incomplete character: its text goes to a later token
    if pending:
        pieces[-1] += pending.decode("utf-8", errors="replace")
    return pieces


class TinkerBackend:
    name = "tinker"

    def __init__(self, model: str, reasoning_effort: str | None = "none", workers: int = 32,
                 max_retries: int = 8, timeout: float = 300.0, base_url: str = BASE_URL):
        key = os.environ.get("TINKER_API_KEY")
        if not key:
            raise RuntimeError("Set the environment variable TINKER_API_KEY")
        self._key, self.model, self.reasoning_effort = key, model, reasoning_effort
        self.workers, self.max_retries, self.timeout, self.base_url = workers, max_retries, timeout, base_url
        self._lock = threading.Lock()
        self.usage = {"requests": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
                      "retries": 0}

    # ---------- one request ----------

    def _body(self, r: Request) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": r.messages,
            "temperature": r.temperature,
            "top_p": r.top_p if r.temperature > 0 else 1.0,
            "seed": r.seed,
            "max_tokens": r.max_tokens,
            "logprobs": True,
            "top_logprobs": max(1, r.top_k_logprobs),
        }
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, method="POST", headers={
                "Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:500]
                if e.code not in RETRY_STATUS or attempt == self.max_retries:
                    raise RuntimeError(f"Tinker API {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"Tinker API unreachable: {e}") from None
            with self._lock:
                self.usage["retries"] += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
        raise AssertionError("unreachable")

    def _one(self, r: Request) -> RawOutput:
        res = self._post(self._body(r))
        choice = res["choices"][0]
        u = res.get("usage") or {}
        with self._lock:
            self.usage["requests"] += 1
            self.usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += u.get("completion_tokens", 0)
            self.usage["cached_prompt_tokens"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        if choice["message"].get("reasoning_content"):
            raise RuntimeError("the model reasoned although reasoning_effort is off; use another setting")
        k = r.top_k_logprobs
        tokens, logprobs, ranks, tops = [], [], [], []
        steps = (choice.get("logprobs") or {}).get("content") or []
        for step in steps:
            tokens.append(step["token"])
            logprobs.append(float(step["logprob"]))
            alts = step.get("top_logprobs") or []
            ranks.append(next((i + 1 for i, a in enumerate(alts) if a["token"] == step["token"]), len(alts) + 1))
            if k:
                top = sorted((float(a["logprob"]) for a in alts), reverse=True)[:k]
                if len(top) < k:
                    raise RuntimeError(f"Tinker returned {len(top)} log-probs per step, expected {k}")
                tops.append(top)
        # The API also returns the end-of-turn token (e.g. <|im_end|>), which is not part of the text. vLLM
        # leaves it out; drop it so that the tokens join back to exactly the reply.
        text = choice["message"].get("content") or ""
        while tokens and "".join(tokens) != text and "".join(tokens[:-1]) == text[: len("".join(tokens[:-1]))]:
            for seq in (tokens, logprobs, ranks, tops):
                if seq:
                    seq.pop()
        if "".join(tokens) != text and all(s.get("bytes") is not None for s in steps[: len(tokens)]):
            tokens = _pieces_from_bytes([bytes(s["bytes"]) for s in steps[: len(tokens)]])
        if "".join(tokens) != text:  # kept, and counted: the confidence features then use all tokens
            with self._lock:
                self.usage["token_text_mismatch"] = self.usage.get("token_text_mismatch", 0) + 1
        finish = "length" if choice.get("finish_reason") == "length" else "stop"
        return RawOutput(text=text, tokens=tokens, logprobs=logprobs,
                         ranks=ranks, top_logprobs=tops, finish_reason=finish)

    # ---------- Backend interface ----------

    def generate(self, requests: list[Request]) -> list[RawOutput]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self._one, requests))

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": self.model, "api": self.base_url,
                "reasoning_effort": self.reasoning_effort, "logprobs_source": "API (temperature handling not documented)"}

    def close(self) -> None:
        pass
