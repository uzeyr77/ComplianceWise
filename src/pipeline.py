"""End-to-end run shared by the UI and the evaluation harness: ingest, extract, check, roll up."""

from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.check import JsonLLM, check_vendor, roll_up
from src.extract import ExtractionResult, extract_requirements
from src.ingest import file_hash, load_datasheet, load_spec
from src.llm import Usage
from src.models import Chunk, ClauseVerdict, Datasheet, Verdict
from src.runlog import RUNS_DIR, run_record, write_record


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


CSV_COLUMNS = ["clause_id", "req_id", "parameter", "operator", "required_value", "required_unit", "required_condition",
               "spec_page", "spec_quote", "spec_confidence", "spec_confidence_note", "vendor", "status", "clause_status", "reason",
               "offered_value", "offered_unit", "offered_condition", "evidence_quote", "evidence_page",
               "offer_confidence", "offer_confidence_note"]


def matrix_rows(result: PipelineResult) -> list[dict[str, object]]:
    """One row per sub-requirement and vendor, plus the rolled-up clause status (D23)."""
    reqs = {r.req_id: r for r in result.extraction.requirements}
    clause_status = {(c.clause_id, c.vendor): c.status for c in result.clause_verdicts}
    rows = []
    for v in result.verdicts:
        r = reqs[v.req_id]
        rows.append({
            "clause_id": v.clause_id, "req_id": v.req_id, "parameter": r.parameter,
            "operator": r.operator,
            "required_value": "; ".join(r.value) if isinstance(r.value, list) else r.value,
            "required_unit": r.unit or "", "required_condition": r.condition or "", "spec_page": r.page, "spec_quote": r.source_quote,
            "spec_confidence": r.confidence, "spec_confidence_note": r.confidence_note or "",
            "vendor": v.vendor, "status": v.status, "clause_status": clause_status[(v.clause_id, v.vendor)],
            "reason": v.reason, "offered_value": v.offer.offered_value or "",
            "offered_unit": v.offer.offered_unit or "", "offered_condition": v.offer.condition or "", "evidence_quote": v.offer.evidence_quote or "",
            "evidence_page": v.evidence_page or "",
            "offer_confidence": v.offer.confidence if v.offer.offered_value is not None else "",
            "offer_confidence_note": v.offer.confidence_note or "",
        })
    return rows


def matrix_csv(result: PipelineResult) -> str:
    """The matrix as CSV text."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(matrix_rows(result))
    return buffer.getvalue()


def run_pipeline(llm: JsonLLM, spec_path: Path, datasheet_paths: list[Path],
                 vendor_names: list[str] | None = None, runs_dir: Path | None = RUNS_DIR
                 ) -> PipelineResult:
    """Run the whole check and write its run record (unless runs_dir is None).

    Vendors are checked one after another because of free-tier rate limits (D21)."""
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
    result = PipelineResult(spec_path=Path(spec_path), spec_hash=file_hash(spec_path), chunks=chunks,
                            extraction=extraction, sheets=sheets, verdicts=verdicts,
                            clause_verdicts=roll_up(verdicts), usage=usage,
                            seconds=round(time.monotonic() - started, 1))
    if runs_dir is not None:
        write_record("run", run_record(result, getattr(llm, "model", "unknown")), runs_dir)
    return result
