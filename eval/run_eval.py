"""Run the pipeline on the labelled inputs in data/ and append one row to eval/results.csv.

Usage: ``python -m eval.run_eval --version v1 --note "first run"``
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from eval.score import append_result, extraction_recall, load_verdict_labels, missed_clauses
from src.extract import extract_requirements
from src.ingest import load_spec
from src.llm import LLM
from src.prompts import PROMPT_VERSIONS


def find_inputs(data_dir: Path) -> tuple[Path, list[Path]]:
    """The spec is the PDF whose name starts with 'spec'; every other PDF is a datasheet."""
    pdfs = sorted(data_dir.glob("*.pdf"))
    specs = [p for p in pdfs if p.name.lower().startswith("spec")]
    if len(specs) != 1:
        raise SystemExit(f"Expected exactly one spec*.pdf in {data_dir}, found {len(specs)}.")
    return specs[0], [p for p in pdfs if p != specs[0]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    labels = load_verdict_labels()
    spec_path, _ = find_inputs(args.data)
    llm = LLM.from_env()
    started = time.monotonic()
    extraction = extract_requirements(llm, load_spec(spec_path))
    extracted = {r.clause_id for r in extraction.requirements}
    recall = extraction_recall(extracted, labels)
    append_result({
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": args.version, "system": "pipeline", "note": args.note, "model": llm.model,
        "prompt_versions": ";".join(f"{k}={v}" for k, v in PROMPT_VERSIONS.items()),
        "extraction_recall": recall, "labelled_rows": len(labels),
        "llm_calls": extraction.usage.calls, "input_tokens": extraction.usage.input_tokens,
        "output_tokens": extraction.usage.output_tokens,
        "seconds": round(time.monotonic() - started, 1),
    })
    print(f"Extraction recall: {recall:.1%}" if recall is not None else "No labels.")
    print(f"Missed clauses: {missed_clauses(extracted, labels) or 'none'}")


if __name__ == "__main__":
    main()
