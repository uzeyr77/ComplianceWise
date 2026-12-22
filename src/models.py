"""Pydantic data models shared by every pipeline stage."""

from __future__ import annotations

from pydantic import BaseModel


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


class Datasheet(BaseModel):
    """A vendor datasheet kept as whole pages (FR1.6)."""

    vendor: str
    file_hash: str
    pages: list[Page]
