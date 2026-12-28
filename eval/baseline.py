"""Single-prompt baseline: whole spec and all datasheets in one call, scored with score.py (D28).

Usage: ``python -m eval.baseline --version baseline-v1 --note "single prompt"``
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from eval.feature_score import verdict_cases
from eval.report import append_history, write_report
from eval.run_eval import EVAL_DIR, find_inputs, write_failures
from eval.score import append_result, load_verdict_labels, score_verdicts, vendor_key
from src.ingest import extract_pages, load_datasheet
from src.llm import LLM
from src.prompts import BASELINE_PROMPT, BASELINE_VERSION


class _Row(BaseModel):
    clause_id: str
    vendor: str
    verdict: Literal["COMPLIES", "DEVIATES", "NOT_STATED", "NEEDS_REVIEW"]
    reason: str


class _Matrix(BaseModel):
    rows: list[_Row]


def build_prompt(spec_path: Path, sheet_paths: list[Path]) -> str:
    spec = "\n".join(p.text for p in extract_pages(spec_path))
    sheets = [load_datasheet(p) for p in sheet_paths]
    blocks = "\n\n".join(f"Datasheet from vendor \"{s.vendor}\":\n" + "\n".join(p.text for p in s.pages)
                         for s in sheets)
    return BASELINE_PROMPT.format(spec=spec, datasheets=blocks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the single-prompt baseline.")
    parser.add_argument("--version", default=BASELINE_VERSION)
    parser.add_argument("--note", default="single-prompt baseline")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    labels = load_verdict_labels()
    spec_path, sheet_paths = find_inputs(args.data)
    llm = LLM.from_env()
    started = time.monotonic()
    text, usage = llm.generate_json(build_prompt(spec_path, sheet_paths), _Matrix.model_json_schema())
    matrix = _Matrix.model_validate_json(text)
    predicted = {(r.clause_id, vendor_key(r.vendor)): r.verdict for r in matrix.rows}
    scored = score_verdicts(predicted, labels)
    cases = verdict_cases(predicted, labels)
    unlabelled = [f for f in scored.failures if f["expected"] == "UNLABELLED"]
    write_failures(cases, unlabelled, EVAL_DIR / f"failures_{args.version}.csv")
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": args.version, "system": "baseline", "note": args.note, "model": llm.model,
        "prompt_versions": f"baseline={BASELINE_VERSION}",
        "false_complies": scored.false_complies, "verdict_accuracy": scored.accuracy,
        "labelled_rows": len(labels), "llm_calls": usage.calls, "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens, "seconds": round(time.monotonic() - started, 1),
    }
    append_result(row)
    append_history(cases, row)
    write_report()
    print(f"false_complies: {scored.false_complies}  verdict_accuracy: {scored.accuracy}")


if __name__ == "__main__":
    main()
