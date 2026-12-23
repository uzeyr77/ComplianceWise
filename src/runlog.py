"""Audit records: each pipeline run and Q&A answer is written as JSON to runs/ (git-ignored)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.prompts import PROMPT_VERSIONS

RUNS_DIR = Path("runs")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def write_record(kind: str, record: dict[str, Any], runs_dir: Path = RUNS_DIR) -> Path:
    """Write one record with timestamp and prompt versions; returns its path."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    path = runs_dir / f"{kind}_{stamp}.json"
    payload = {"kind": kind, "timestamp": stamp, "prompt_versions": PROMPT_VERSIONS, **record}
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return path


def run_record(result: Any, model: str) -> dict[str, Any]:
    """Record for a PipelineResult: input hashes, model, every Offer and Verdict, token counts."""
    return {
        "model": model,
        "inputs": {"spec": {"file": result.spec_path.name, "sha256": result.spec_hash},
                   "datasheets": [{"vendor": s.vendor, "sha256": s.file_hash} for s in result.sheets]},
        "requirements": [r.model_dump() for r in result.extraction.requirements],
        "dropped_requirements": result.extraction.dropped,
        "skipped_sections": result.extraction.skipped_sections,
        "schema_mode": result.extraction.schema_mode,
        "verdicts": [v.model_dump() for v in result.verdicts],
        "clause_verdicts": [{"clause_id": c.clause_id, "vendor": c.vendor, "status": c.status}
                            for c in result.clause_verdicts],
        "usage": {"calls": result.usage.calls, "input_tokens": result.usage.input_tokens,
                  "output_tokens": result.usage.output_tokens},
        "seconds": result.seconds,
    }


def qa_record(answer: Any, model: str, spec_hash: str) -> dict[str, Any]:
    """Record for one QAAnswer."""
    return {
        "model": model, "spec_sha256": spec_hash, "question": answer.question,
        "answer": answer.text, "found": answer.found, "citations": answer.citations,
        "retrieved": [{"clause_id": c.clause_id, "page": c.page} for c in answer.chunks],
        "usage": {"calls": answer.usage.calls, "input_tokens": answer.usage.input_tokens,
                  "output_tokens": answer.usage.output_tokens},
    }
