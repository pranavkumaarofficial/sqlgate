"""Open-weight models through Tinker's sampling SDK, for models the OpenAI-compatible API cannot sample.

The prompt is built with the model's own chat template (from its tokenizer), with thinking switched off:
  - Qwen3.5 / Qwen3.6 and similar: `enable_thinking=False` (the template writes an empty think block).
  - gpt-oss: the reply starts with an analysis channel. The prompt is pre-filled with an empty analysis
    message and the start of the final channel, so the model writes the answer directly.
Each sample is its own request with its own seed, as in the vLLM backend. The tokens are decoded so that
they join to exactly the reply text; the closing special token (end of turn) is dropped, as vLLM does.

Needs `pip install tinker jinja2` (Python 3.11+) and TINKER_API_KEY.
"""

from __future__ import annotations

from typing import Any

from sqlgate.generation.backends import RawOutput, Request

GPT_OSS_PREFILL = "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"


class TinkerSDKBackend:
    name = "tinker-sdk"

    def __init__(self, model: str, max_retries: int = 6):
        import tinker

        self.model, self.max_retries = model, max_retries
        self._types = tinker.types
        self.client = tinker.ServiceClient().create_sampling_client(base_model=model)
        self.tok = self.client.get_tokenizer()
        self.special = set(self.tok.all_special_ids)
        self.usage = {"requests": 0, "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
                      "retries": 0}

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        if "gpt-oss" in self.model:
            text = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                reasoning_effort="low") + GPT_OSS_PREFILL
            return self.tok.encode(text, add_special_tokens=False)
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        return list(ids if isinstance(ids, list) else ids["input_ids"])

    def _decode_pieces(self, ids: list[int]) -> list[str]:
        """One string per token such that the strings join to decode(ids), even inside multi-byte characters."""
        pieces, prev = [], ""
        for i in range(len(ids)):
            cur = self.tok.decode(ids[: i + 1])
            if cur.endswith("\ufffd"):  # a character still incomplete: give it to a later token
                pieces.append("")
                continue
            pieces.append(cur[len(prev):] if cur.startswith(prev) else cur)
            prev = cur
        return pieces

    def _to_raw(self, seq: Any, k: int, max_tokens: int) -> RawOutput:
        ids, lps = list(seq.tokens), [float(x) for x in seq.logprobs]
        topk = seq.topk_logprobs or [[] for _ in ids]
        while ids and ids[-1] in self.special:  # end-of-turn token(s)
            ids, lps, topk = ids[:-1], lps[:-1], topk[:-1]
        tokens = self._decode_pieces(ids)
        text = self.tok.decode(ids)
        if "".join(tokens) != text:
            raise RuntimeError("decoded tokens do not join to the reply text")
        ranks = [next((j + 1 for j, (tid, _) in enumerate(alts) if tid == t), len(alts) + 1) for t, alts in zip(ids, topk)]
        tops = [sorted((float(lp) for _, lp in alts), reverse=True)[:k] for alts in topk] if k else []
        if k and any(len(t) < k for t in tops):
            raise RuntimeError(f"fewer than {k} log-probs per step")
        finish = "length" if len(seq.tokens) >= max_tokens and seq.stop_reason != "stop" else "stop"
        return RawOutput(text=text, tokens=tokens, logprobs=lps, ranks=ranks, top_logprobs=tops, finish_reason=finish)

    def generate(self, requests: list[Request]) -> list[RawOutput]:
        T = self._types
        prompts = {}
        futures = []
        for r in requests:
            key = id(r.messages)
            if key not in prompts:
                prompts[key] = self.prompt_ids(r.messages)
            params = T.SamplingParams(max_tokens=r.max_tokens, seed=r.seed, temperature=r.temperature,
                                      top_p=r.top_p if r.temperature > 0 else 1.0)
            futures.append((r, prompts[key], params))
        submitted = [(r, p, self.client.sample(prompt=T.ModelInput.from_ints(p), num_samples=1, sampling_params=params,
                                               topk_sample_logprobs=max(1, r.top_k_logprobs))) for r, p, params in futures]
        out = []
        for r, p, fut in submitted:
            for attempt in range(self.max_retries + 1):
                try:
                    res = fut.result()
                    break
                except Exception:
                    if attempt == self.max_retries:
                        raise
                    self.usage["retries"] += 1
                    fut = self.client.sample(prompt=T.ModelInput.from_ints(p), num_samples=1,
                                             sampling_params=T.SamplingParams(max_tokens=r.max_tokens, seed=r.seed,
                                                                              temperature=r.temperature,
                                                                              top_p=r.top_p if r.temperature > 0 else 1.0),
                                             topk_sample_logprobs=max(1, r.top_k_logprobs))
            seq = res.sequences[0]
            self.usage["requests"] += 1
            self.usage["prompt_tokens"] += len(p)
            self.usage["cached_prompt_tokens"] += int(getattr(res, "prompt_cache_hit_tokens", 0) or 0)
            self.usage["completion_tokens"] += len(seq.tokens)
            out.append(self._to_raw(seq, r.top_k_logprobs, r.max_tokens))
        return out

    def info(self) -> dict[str, Any]:
        import tinker

        return {"backend": self.name, "model": self.model, "tinker_version": getattr(tinker, "__version__", "?"),
                "thinking": "gpt-oss: empty analysis pre-filled" if "gpt-oss" in self.model else "enable_thinking=False",
                "logprobs_source": "Tinker SDK"}

    def close(self) -> None:
        pass
