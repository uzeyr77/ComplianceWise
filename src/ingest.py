"""PDF ingestion (F1): page text extraction, clause chunking and datasheet loading.

Debug command: ``python -m src.ingest <file.pdf> [--datasheet]`` prints the raw
page text and the resulting chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import re
import sys
from pathlib import Path

import pymupdf

from src.models import Chunk, Datasheet, Page

log = logging.getLogger(__name__)

MAX_TOKENS = 450
CHARS_PER_TOKEN = 4  # D6: token estimate, no tokenizer dependency
DATASHEET_LINE_CHUNK_PAGES = 5  # FR1.6

SECTION_RE = re.compile(r"^\s*SECTION\s+(\d+)\b.*$", re.IGNORECASE)
# A clause number at line start, followed by whitespace and an upper-case word.
CLAUSE_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,2})\.?\s+(?=[A-Z])")
LONE_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,2})\.?\s*$")
SUBITEM_RE = re.compile(r"^\s*(\(?[a-z]\)|\(?[ivx]+\)|\(?\d+\)|[-•–*])\s+")
PAGE_FURNITURE_RE = re.compile(r"^\s*(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+)\s*$", re.IGNORECASE)

Line = tuple[int, str]  # (page number, line text)


# ---------- text helpers ----------

def estimate_tokens(text: str) -> int:
    """Estimate tokens as characters / 4 (D6)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


_TYPO = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                       "–": "-", "—": "-", " ": " "})


def normalise_for_match(text: str) -> str:
    """Normalise text for quote matching (D12): dot leaders and whitespace collapse to one space.

    Typographic quotes, dashes and non-breaking spaces are also mapped to plain ASCII,
    because PDF exports from Word use them while the model tends to write plain ones.
    """
    text = text.translate(_TYPO)
    text = re.sub(r"(?:\.{2,}|…)[.…]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_in(quote: str | None, text: str) -> bool:
    """True if the normalised quote is a non-empty substring of the normalised text."""
    if not quote:
        return False
    q = normalise_for_match(quote)
    return bool(q) and q in normalise_for_match(text)


def file_hash(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- page extraction ----------

def extract_pages(path: str | Path) -> list[Page]:
    """Extract text per page with its 1-based page number; skip and report empty pages (FR1.1)."""
    pages: list[Page] = []
    with pymupdf.open(str(path)) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text()
            if not text.strip():
                log.warning("Page %d of %s has no extractable text; skipped.", number, Path(path).name)
                continue
            pages.append(Page(page=number, text=text))
    return pages


def page_lines(pages: list[Page]) -> list[Line]:
    """Join pages into one list of (page, line), dropping page-number furniture lines."""
    lines: list[Line] = []
    for page in pages:
        for raw in page.text.splitlines():
            line = raw.rstrip()
            if PAGE_FURNITURE_RE.match(line):
                continue
            lines.append((page.page, line))
        lines.append((page.page, ""))  # page break acts as a paragraph break
    return lines


def merge_lone_numbers(lines: list[Line]) -> list[Line]:
    """Join a clause number that sits alone on its line with the next non-empty line."""
    merged: list[Line] = []
    i = 0
    while i < len(lines):
        page, text = lines[i]
        match = LONE_NUMBER_RE.match(text)
        if match:
            j = i + 1
            while j < len(lines) and not lines[j][1].strip():
                j += 1
            if j < len(lines) and lines[j][1].lstrip()[:1].isupper():
                merged.append((page, f"{match.group(1)}  {lines[j][1].strip()}"))
                i = j + 1
                continue
        merged.append((page, text))
        i += 1
    return merged


# ---------- spec chunking ----------

def _is_clause_start(text: str, section_num: str | None) -> str | None:
    """Return the clause ID if the line starts a clause of the current section."""
    match = CLAUSE_RE.match(text)
    if not match:
        return None
    clause_id = match.group(1)
    if section_num is not None and clause_id.split(".")[0] != section_num:
        return None  # e.g. "2.5 MW ..." inside section 5 is not a clause
    return clause_id


def split_clauses(lines: list[Line]) -> list[tuple[str, str, list[Line]]]:
    """Group lines into (clause_id, section_title, lines) using headings and clause numbers."""
    clauses: list[tuple[str, str, list[Line]]] = []
    section_title, section_num = "", None
    current: list[Line] | None = None
    for page, text in lines:
        heading = SECTION_RE.match(text)
        if heading:
            section_title = re.sub(r"\s+", " ", text.strip())
            section_num = heading.group(1)
            current = None
            continue
        clause_id = _is_clause_start(text, section_num)
        if clause_id:
            current = [(page, text.strip())]
            clauses.append((clause_id, section_title, current))
        elif current is not None:
            current.append((page, text.strip()))
    return clauses


def _text(lines: list[Line]) -> str:
    return "\n".join(text for _, text in lines).strip()


def _units(lines: list[Line]) -> list[list[Line]]:
    """Split clause lines into sub-items if any, else paragraphs (FR1.4)."""
    starts = [i for i, (_, t) in enumerate(lines) if i > 0 and SUBITEM_RE.match(t)]
    if starts:
        bounds = [0, *starts, len(lines)]
        return [lines[a:b] for a, b in zip(bounds, bounds[1:])]
    units, current = [], []
    for line in lines:
        if line[1].strip():
            current.append(line)
        elif current:
            units.append(current)
            current = []
    if current:
        units.append(current)
    return units


def _pack(units: list[list[Line]], budget_chars: int) -> list[list[Line]]:
    """Greedily pack units into parts under the budget; oversize units are split by line."""
    flat: list[list[Line]] = []
    for unit in units:
        flat.extend([[line] for line in unit] if len(_text(unit)) > budget_chars else [unit])
    parts: list[list[Line]] = []
    for unit in flat:
        if parts and len(_text(parts[-1] + unit)) <= budget_chars:
            parts[-1] = parts[-1] + unit
        else:
            parts.append(list(unit))
    return parts


def split_long(clause_id: str, section_title: str, lines: list[Line], doc_id: str) -> list[Chunk]:
    """Make one chunk per clause, or ordered parts with the same clause ID if over 450 tokens."""
    if estimate_tokens(f"{section_title}\n{_text(lines)}") <= MAX_TOKENS:
        parts = [lines]
    else:
        budget = (MAX_TOKENS * CHARS_PER_TOKEN) - len(section_title) - 1
        parts = _pack(_units(lines), budget)
    chunks = []
    for part in parts:
        filled = [(p, t) for p, t in part if t.strip()]
        if filled:
            chunks.append(Chunk(doc_id=doc_id, clause_id=clause_id, section_title=section_title,
                                page=filled[0][0], text=f"{section_title}\n{_text(part)}".strip()))
    return chunks


def chunk_fallback(pages: list[Page], doc_id: str) -> list[Chunk]:
    """Paragraph chunks with a one-paragraph overlap and no clause ID (FR1.5)."""
    paras: list[tuple[int, str]] = []
    for page in pages:
        for block in re.split(r"\n\s*\n", page.text):
            if block.strip():
                paras.append((page.page, block.strip()))
    budget = MAX_TOKENS * CHARS_PER_TOKEN
    chunks: list[Chunk] = []
    start = 0  # first paragraph not yet in any chunk
    while start < len(paras):
        first = max(start - 1, 0)  # repeat the previous chunk's last paragraph
        j, size = start, len(paras[first][1]) if start else 0
        while j < len(paras) and (j == start or size + len(paras[j][1]) <= budget):
            size += len(paras[j][1])
            j += 1
        group = paras[first:j]
        chunks.append(Chunk(doc_id=doc_id, clause_id=None, section_title="",
                            page=group[0][0], text="\n\n".join(t for _, t in group)))
        start = j
    return chunks


def chunk_spec(pages: list[Page], doc_id: str) -> list[Chunk]:
    """Split spec pages into clause chunks; fall back to paragraphs if there are no clauses."""
    clauses = split_clauses(merge_lone_numbers(page_lines(pages)))
    if not clauses:
        log.warning("No clause numbers found in %s; using paragraph fallback.", doc_id)
        return chunk_fallback(pages, doc_id)
    chunks: list[Chunk] = []
    for clause_id, section_title, lines in clauses:
        chunks.extend(split_long(clause_id, section_title, lines, doc_id))
    return chunks


def load_spec(path: str | Path) -> list[Chunk]:
    """Read a spec PDF and return its chunks, with doc_id 'spec_<file stem>'."""
    return chunk_spec(extract_pages(path), f"spec_{Path(path).stem}")


# ---------- datasheets ----------

def vendor_from_filename(path: str | Path) -> str:
    """Vendor name from the file name: 'Vendor_A.pdf' -> 'Vendor A'."""
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", Path(path).stem)).strip()


def load_datasheet(path: str | Path, vendor: str | None = None) -> Datasheet:
    """Load a datasheet as full page text (FR1.6)."""
    return Datasheet(vendor=vendor or vendor_from_filename(path),
                     file_hash=file_hash(path), pages=extract_pages(path))


def chunk_datasheet(sheet: Datasheet) -> list[Chunk]:
    """One chunk per page; one per line only if the datasheet is over 5 pages (FR1.6)."""
    doc_id = f"datasheet_{sheet.vendor}"
    if len(sheet.pages) <= DATASHEET_LINE_CHUNK_PAGES:
        return [Chunk(doc_id=doc_id, clause_id=None, section_title="", page=p.page, text=p.text)
                for p in sheet.pages]
    return [Chunk(doc_id=doc_id, clause_id=None, section_title="", page=p.page, text=line.strip())
            for p in sheet.pages for line in p.text.splitlines() if line.strip()]


# ---------- debug command ----------

def main(argv: list[str] | None = None) -> None:
    """Print raw page text and the resulting chunks for one PDF."""
    parser = argparse.ArgumentParser(description="Show raw PDF text and chunks.")
    parser.add_argument("pdf")
    parser.add_argument("--datasheet", action="store_true", help="treat the file as a datasheet")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO)
    pages = extract_pages(args.pdf)
    for page in pages:
        print(f"===== RAW PAGE {page.page} =====\n{page.text}")
    if args.datasheet:
        chunks = chunk_datasheet(load_datasheet(args.pdf))
    else:
        chunks = chunk_spec(pages, f"spec_{Path(args.pdf).stem}")
    print(f"===== {len(chunks)} CHUNKS =====")
    for c in chunks:
        first = c.text.split("\n", 1)[-1].replace("\n", " ")[:80]
        print(f"{c.clause_id or '-':<8} | {c.section_title[:30]:<30} | p{c.page:<3} | {first}")


if __name__ == "__main__":
    main()
