"""Pydantic data models shared by every pipeline stage."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Operator = Literal[">=", "<=", "==", "one_of", "includes", "text"]


class Page(BaseModel):
    """Text of one PDF page, with its 1-based page number."""

    page: int
    text: str


class Chunk(BaseModel):
    """A clause-level (or fallback paragraph-level) piece of a document."""

    doc_id: str  # e.g. "spec_P-3101"
    clause_id: str | None  # "5.2", None for fallback chunks
    section_title: str  # "SECTION 5 - MOTOR"
    page: int
    text: str


class Requirement(BaseModel):
    """One checkable requirement from a spec clause. A clause may yield several (D7)."""

    req_id: str  # "5.2#1": clause ID plus 1-based index within the clause
    clause_id: str
    parameter: str  # "Motor rating"
    operator: Operator
    value: float | str | list[str]
    unit: str | None  # "kW"
    page: int
    source_quote: str  # exact text from the spec
    confidence: Literal["high", "low"] = "high"
    confidence_note: str | None = None  # why the model was unsure, when confidence is low
    condition: str | None = None  # measurement condition of the limit: "at 1 m", "at 40 °C"


Status = Literal["COMPLIES", "DEVIATES", "NOT_STATED", "NEEDS_REVIEW"]


class Offer(BaseModel):
    """What the LLM reads from a datasheet for one requirement. It never holds a verdict."""

    req_id: str
    clause_id: str
    vendor: str
    offered_value: float | str | None
    offered_unit: str | None
    evidence_quote: str | None
    page: int | None  # page the LLM stated
    confidence: Literal["high", "low"]
    confidence_note: str | None = None  # why the model was unsure, when confidence is low
    condition: str | None = None  # measurement condition the datasheet states with the value


class Verdict(BaseModel):
    """Decided in Python from the requirement and the offer (FR3.2)."""

    req_id: str
    clause_id: str
    vendor: str
    status: Status
    reason: str  # "150 HP = 111.9 kW > 110 kW (required <= 110 kW)"
    offer: Offer
    evidence_page: int | None = None  # page where Python actually found the quote (D13)


class ClauseVerdict(BaseModel):
    """Sub-requirement verdicts rolled up to one clause verdict per vendor (D19)."""

    clause_id: str
    vendor: str
    status: Status
    verdicts: list[Verdict]


class Datasheet(BaseModel):
    """A vendor datasheet kept as whole pages (FR1.6)."""

    vendor: str
    file_hash: str
    pages: list[Page]
