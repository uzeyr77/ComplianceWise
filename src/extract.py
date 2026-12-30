"""Requirement extraction (F2): spec chunks to validated, quote-checked Requirement objects."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError, model_validator

from src.ingest import quote_in
from src.llm import LLMError, Usage
from src.models import Chunk, Operator, Requirement
from src.prompts import EXTRACT_PROMPT, EXTRACT_RETRY_NOTE

log = logging.getLogger(__name__)


class JsonLLM(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> tuple[str, Usage]: ...


# ---------- schemas the LLM sees ----------

class _UnionItem(BaseModel):
    clause_id: str
    parameter: str
    operator: Operator
    value: float | str | list[str]
    unit: str | None
    source_quote: str
    confidence: Literal["high", "low"]
    confidence_note: str | None = None
    condition: str | None = None

    def merged_value(self) -> float | str | list[str]:
        return self.value


class _SplitItem(BaseModel):
    """D9 fallback: three optional value fields instead of a union."""

    clause_id: str
    parameter: str
    operator: Operator
    value_number: float | None = None
    value_text: str | None = None
    value_list: list[str] | None = None
    unit: str | None
    source_quote: str
    confidence: Literal["high", "low"]
    confidence_note: str | None = None
    condition: str | None = None

    @model_validator(mode="after")
    def _one_value(self) -> _SplitItem:
        if self.value_number is None and self.value_text is None and not self.value_list:
            raise ValueError("one of value_number, value_text or value_list is required")
        return self

    def merged_value(self) -> float | str | list[str]:
        if self.value_list:
            return self.value_list
        return self.value_number if self.value_number is not None else self.value_text or ""


class _UnionResult(BaseModel):
    requirements: list[_UnionItem]


class _SplitResult(BaseModel):
    requirements: list[_SplitItem]


@dataclass
class ExtractionResult:
    """Requirements plus what was dropped or skipped, and LLM usage."""

    requirements: list[Requirement] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    skipped_sections: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    schema_mode: str = "union"


# ---------- helpers ----------

def group_sections(chunks: list[Chunk]) -> list[tuple[str, list[Chunk]]]:
    """Group clause chunks by section title, in document order. Fallback chunks are skipped."""
    groups: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.clause_id is None:
            continue
        groups.setdefault(chunk.section_title, []).append(chunk)
    return list(groups.items())


def _body(chunk: Chunk) -> str:
    """Chunk text without the prepended section heading."""
    prefix = f"{chunk.section_title}\n"
    return chunk.text[len(prefix):] if chunk.section_title and chunk.text.startswith(prefix) else chunk.text


def format_clauses(chunks: list[Chunk]) -> str:
    """Render chunks as '[clause 3.1 | page 2]' blocks for the prompt."""
    return "\n\n".join(f"[clause {c.clause_id} | page {c.page}]\n{_body(c)}" for c in chunks)


CLAUSE_NUMBER_RE = re.compile(r"\d+(?:\.\d+){0,2}")


def clause_number(text: str) -> str:
    """The clause number in a model-written ID: 'clause 5.1 | page 2' -> '5.1'.

    The ID must still match a clause in the section, so this cannot invent one."""
    match = CLAUSE_NUMBER_RE.search(text)
    return match.group(0) if match else text.strip()


def _coerce_value(operator: str, value: float | str | list[str]) -> float | str | list[str]:
    if operator in ("one_of", "includes") and isinstance(value, str):
        return [value]
    return value


def to_requirements(items: list[_UnionItem] | list[_SplitItem], chunks: list[Chunk]
                    ) -> tuple[list[Requirement], list[str]]:
    """Turn LLM items into Requirements; drop unknown clauses and unmatched quotes (FR2.5)."""
    texts: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        texts[chunk.clause_id].append(chunk)
    counters: dict[str, int] = defaultdict(int)
    requirements, dropped = [], []
    for item in items:
        clause_id = clause_number(item.clause_id)
        parts = texts.get(clause_id)
        if not parts:
            dropped.append(f"{item.clause_id}: clause not in this section")
            continue
        if not quote_in(item.source_quote, "\n".join(c.text for c in parts)):
            dropped.append(f"{clause_id}: source_quote not found in clause text")
            continue
        counters[clause_id] += 1
        requirements.append(Requirement(
            req_id=f"{clause_id}#{counters[clause_id]}", clause_id=clause_id,
            parameter=item.parameter, operator=item.operator,
            value=_coerce_value(item.operator, item.merged_value()), unit=item.unit,
            page=parts[0].page, source_quote=item.source_quote, confidence=item.confidence,
            confidence_note=item.confidence_note if item.confidence == "low" else None,
            condition=(item.condition or "").strip() or None))
    return requirements, dropped


# ---------- extraction ----------

def _ask(llm: JsonLLM, prompt: str, schema: type[_UnionResult] | type[_SplitResult]
         ) -> tuple[_UnionResult | _SplitResult | None, Usage, str]:
    """One call plus one retry with the validation error (FR2.4)."""
    usage, current, error = Usage(), prompt, ""
    for _ in range(2):
        text, call_usage = llm.generate_json(current, schema.model_json_schema())
        usage = usage + call_usage
        try:
            return schema.model_validate_json(text), usage, ""
        except ValidationError as exc:
            error = str(exc)[:2000]
            current = prompt + EXTRACT_RETRY_NOTE.format(error=error)
    return None, usage, error


def extract_section(llm: JsonLLM, section_title: str, chunks: list[Chunk], split_schema: bool
                    ) -> tuple[list[Requirement], list[str], Usage, bool]:
    """Extract one section. Returns (requirements, dropped, usage, validated_ok)."""
    prompt = EXTRACT_PROMPT.format(section_title=section_title or "(none)",
                                   clauses=format_clauses(chunks))
    parsed, usage, error = _ask(llm, prompt, _SplitResult if split_schema else _UnionResult)
    if parsed is None:
        log.error("Section %r skipped after retry: %s", section_title, error.splitlines()[0])
        return [], [], usage, False
    requirements, dropped = to_requirements(parsed.requirements, chunks)
    return requirements, dropped, usage, True


def extract_requirements(llm: JsonLLM, chunks: list[Chunk]) -> ExtractionResult:
    """Extract requirements section by section (FR2.1), one LLM call per section."""
    result = ExtractionResult()
    for title, section_chunks in group_sections(chunks):
        try:
            reqs, dropped, usage, ok = extract_section(llm, title, section_chunks,
                                                       result.schema_mode == "split")
        except LLMError as exc:
            if exc.code != 400 or result.schema_mode == "split":
                raise
            log.warning("Gemini rejected the union response schema (%s); using the split schema (D9).", exc)
            result.schema_mode = "split"
            reqs, dropped, usage, ok = extract_section(llm, title, section_chunks, True)
        result.requirements.extend(reqs)
        result.dropped.extend(dropped)
        result.usage = result.usage + usage
        if not ok:
            result.skipped_sections.append(title)
    for reason in result.dropped:
        log.warning("Dropped requirement: %s", reason)
    return result
