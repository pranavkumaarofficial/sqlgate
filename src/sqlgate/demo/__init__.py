"""Replay of saved model outputs on one small database: no GPU, no download (see data/README.md)."""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlgate.decision.portable import PortableGate
from sqlgate.pipeline import Answer, answer_question

DATA = Path(__file__).resolve().parent / "data"
DB_PATH = DATA / "superhero.sqlite"


@lru_cache(maxsize=None)
def questions() -> dict[int, dict[str, Any]]:
    """question_id -> question, evidence, saved generation, recorded run times."""
    with gzip.open(DATA / "replay.json.gz", "rt", encoding="utf-8") as f:
        return {r["question_id"]: r for r in json.load(f)}


@lru_cache(maxsize=None)
def labels() -> dict[int, int]:
    """question_id -> 1 if the majority answer is correct. Only for showing the outcome afterwards."""
    return {int(k): v for k, v in json.loads((DATA / "labels.json").read_text(encoding="utf-8")).items()}


@lru_cache(maxsize=None)
def gate() -> PortableGate:
    return PortableGate.load(DATA)


def replay(question_id: int) -> Answer:
    r = questions()[question_id]
    return answer_question(r["question"], r["evidence"], DB_PATH, r["generation"], gate(),
                           recorded_elapsed=r["elapsed"])
