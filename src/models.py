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


class Datasheet(BaseModel):
    """A vendor datasheet kept as whole pages (FR1.6)."""

    vendor: str
    file_hash: str
    pages: list[Page]
