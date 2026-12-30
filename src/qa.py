"""Cited Q&A over the spec (F4): answers only from retrieved clauses, otherwise the refusal string."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ValidationError

from src.extract import clause_number, format_clauses
from src.llm import Usage
from src.models import Chunk
from src.prompts import QA_PROMPT
from src.retrieve import EmbedLLM, HybridIndex

REFUSAL = "Not found in this spec."


class QALLM(EmbedLLM, Protocol):
    def generate_json(self, prompt: str, schema: dict) -> tuple[str, Usage]: ...


class _Citation(BaseModel):
    clause_id: str
    page: int


class _QAResult(BaseModel):
    found: bool
    answer: str
    citations: list[_Citation]


@dataclass
class QAAnswer:
    question: str
    text: str
    found: bool
    citations: list[tuple[str, int]] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


def _format(chunks: list[Chunk]) -> str:
    clause_chunks = [c for c in chunks if c.clause_id]
    return format_clauses(clause_chunks) if clause_chunks else "(no clauses retrieved)"


def answer_question(llm: QALLM, index: HybridIndex, question: str) -> QAAnswer:
    """Retrieve the top 5 chunks and answer from them only (D20)."""
    chunks, usage = index.search(llm, question)
    text, call_usage = llm.generate_json(QA_PROMPT.format(question=question, clauses=_format(chunks)),
                                         _QAResult.model_json_schema())
    usage = usage + call_usage

    def refuse() -> QAAnswer:
        return QAAnswer(question, REFUSAL, False, [], chunks, usage)

    try:
        result = _QAResult.model_validate_json(text)
    except ValidationError:
        return refuse()
    pages = {c.clause_id: c.page for c in chunks if c.clause_id}
    cited = [clause_number(c.clause_id) for c in result.citations]
    if not result.found or not cited or any(c not in pages for c in cited):
        return refuse()
    citations = list(dict.fromkeys((c, pages[c]) for c in cited))
    return QAAnswer(question, result.answer.strip(), True, citations, chunks, usage)
