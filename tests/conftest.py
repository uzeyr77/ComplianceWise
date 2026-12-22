"""Shared test helpers: build small text PDFs on the fly with PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a text PDF with one page per string (an empty string gives a blank page)."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((50, 60), text, fontsize=9)
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def make_pdf(tmp_path: Path):
    """Factory fixture: make_pdf('name.pdf', ['page 1 text', 'page 2 text'])."""
    def _make(name: str, pages: list[str]) -> Path:
        return write_pdf(tmp_path / name, pages)
    return _make
