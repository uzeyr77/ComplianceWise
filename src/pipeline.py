"""End-to-end run shared by the UI and the evaluation harness: ingest, extract, check, roll up."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from src.check import JsonLLM, check_vendor, roll_up
from src.extract import ExtractionResult, extract_requirements
from src.ingest import file_hash, load_datasheet, load_spec
from src.llm import Usage
from src.models import Chunk, ClauseVerdict, Datasheet, Verdict


@dataclass
class PipelineResult:
    spec_path: Path
    spec_hash: str
    chunks: list[Chunk]
    extraction: ExtractionResult
    sheets: list[Datasheet]
    verdicts: list[Verdict]
    clause_verdicts: list[ClauseVerdict]
    usage: Usage = field(default_factory=Usage)
    seconds: float = 0.0


def run_pipeline(llm: JsonLLM, spec_path: Path, datasheet_paths: list[Path],
                 vendor_names: list[str] | None = None) -> PipelineResult:
    """Run the whole check. Vendors are checked one after another (free-tier rate limits, D21)."""
    started = time.monotonic()
    chunks = load_spec(spec_path)
    extraction = extract_requirements(llm, chunks)
    names = vendor_names or [None] * len(datasheet_paths)
    sheets = [load_datasheet(path, name) for path, name in zip(datasheet_paths, names)]
    verdicts: list[Verdict] = []
    usage = extraction.usage
    for sheet in sheets:
        sheet_verdicts, sheet_usage = check_vendor(llm, extraction.requirements, sheet)
        verdicts.extend(sheet_verdicts)
        usage = usage + sheet_usage
    return PipelineResult(spec_path=Path(spec_path), spec_hash=file_hash(spec_path), chunks=chunks,
                          extraction=extraction, sheets=sheets, verdicts=verdicts,
                          clause_verdicts=roll_up(verdicts), usage=usage,
                          seconds=round(time.monotonic() - started, 1))
