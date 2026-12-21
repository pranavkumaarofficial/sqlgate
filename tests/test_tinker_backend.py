"""The Tinker backend's parsing of API replies, offline (no network, no key needed)."""

import pytest

from sqlgate.generation.backends import Request
from sqlgate.generation.tinker_backend import TinkerBackend, _pieces_from_bytes


def step(tok, lp, alts, b=None):
    return {"token": tok, "logprob": lp, "bytes": list(b if b is not None else tok.encode()),
            "top_logprobs": [{"token": t, "logprob": v} for t, v in alts]}


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("TINKER_API_KEY", "test")
    return TinkerBackend("some/model:serving")


def test_reply_parsed_and_end_token_dropped(backend, monkeypatch):
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": "```sql\nSELECT 1\n```"},
                          "logprobs": {"content": [
                              step("```sql\n", -0.1, [("```sql\n", -0.1), ("SELECT", -3.0)]),
                              step("SELECT 1", -0.5, [("SELECT 2", -0.4), ("SELECT 1", -0.5)]),
                              step("\n```", -0.01, [("\n```", -0.01), ("x", -5.0)]),
                              step("<|im_end|>", -0.001, [("<|im_end|>", -0.001), ("y", -9.0)])]}}],
             "usage": {"prompt_tokens": 100, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 60}}}
    monkeypatch.setattr(backend, "_post", lambda body: reply)
    out = backend.generate([Request([{"role": "user", "content": "q"}], 0.8, 0.95, 512, 1, top_k_logprobs=2)])[0]
    assert "".join(out.tokens) == out.text and len(out.tokens) == 3
    assert out.ranks == [1, 2, 1] and out.top_logprobs[1] == [-0.4, -0.5]
    assert backend.usage["cached_prompt_tokens"] == 60 and backend.usage["completion_tokens"] == 4


def test_request_body_matches_settings(backend):
    body = backend._body(Request([{"role": "user", "content": "q"}], 0.0, 0.95, 512, 7, top_k_logprobs=5))
    assert body["top_p"] == 1.0 and body["temperature"] == 0.0 and body["seed"] == 7
    assert body["top_logprobs"] == 5 and body["reasoning_effort"] == "none" and body["logprobs"] is True


def test_reasoning_is_refused(backend, monkeypatch):
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": "x", "reasoning_content": "thinking"},
                          "logprobs": {"content": []}}]}
    monkeypatch.setattr(backend, "_post", lambda body: reply)
    with pytest.raises(RuntimeError, match="reasoned"):
        backend.generate([Request([{"role": "user", "content": "q"}], 0.8, 0.95, 512, 1)])


def test_pieces_from_bytes_keeps_split_characters():
    e = "é".encode()  # two bytes
    pieces = _pieces_from_bytes([b"caf", e[:1], e[1:], b"!"])
    assert "".join(pieces) == "café!" and len(pieces) == 4
