"""Run the pipeline on the labelled inputs in data/ and append one row to eval/results.csv.

Usage: ``python -m eval.run_eval --version v1 --note "first run" [--consistency]``

Writes ``eval/failures_<version>.csv`` with expected and actual values per failing row.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

from eval.score import (
    LABELS_DIR, Key, QAScore, append_result, citation_correctness, consistency, extraction_recall,
    load_qa_labels, load_verdict_labels, missed_clauses, score_qa, score_verdicts, vendor_key,
    write_failures,
)
from src.llm import LLM, Usage
from src.pipeline import PipelineResult, run_pipeline
from src.prompts import PROMPT_VERSIONS
from src.qa import REFUSAL, answer_question
from src.retrieve import HybridIndex
from src.runlog import qa_record, write_record

EVAL_DIR = Path(__file__).parent
CONSISTENCY_RUNS = 3


def find_inputs(data_dir: Path) -> tuple[Path, list[Path]]:
    """The spec is the PDF whose name starts with 'spec'; every other PDF is a datasheet."""
    pdfs = sorted(data_dir.glob("*.pdf"))
    specs = [p for p in pdfs if p.name.lower().startswith("spec")]
    if len(specs) != 1:
        raise SystemExit(f"Expected exactly one spec*.pdf in {data_dir}, found {len(specs)}.")
    return specs[0], [p for p in pdfs if p != specs[0]]


def predictions(result: PipelineResult) -> dict[Key, str]:
    return {(cv.clause_id, vendor_key(cv.vendor)): cv.status for cv in result.clause_verdicts}


def citation_pairs(result: PipelineResult) -> list[tuple[int | None, int | None]]:
    return [(v.offer.page, v.evidence_page) for v in result.verdicts if v.offer.evidence_quote]


def run_qa(llm: LLM, result: PipelineResult) -> tuple[QAScore | None, Usage]:
    """Answer every question in eval/labels/qa.csv, if it exists, and score the answers."""
    path = LABELS_DIR / "qa.csv"
    if not path.exists():
        logging.warning("No %s; Q&A metrics left blank.", path)
        return None, Usage()
    index, usage = HybridIndex.build(llm, result.chunks, result.spec_hash)
    triples = []
    for label in load_qa_labels(path):
        answer = answer_question(llm, index, label.question)
        write_record("qa", qa_record(answer, llm.model, result.spec_hash))
        usage = usage + answer.usage
        triples.append((label, answer.text, [c for c, _ in answer.citations]))
    return score_qa(triples, REFUSAL), usage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the pipeline against eval/labels.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--consistency", action="store_true", help=f"run {CONSISTENCY_RUNS} passes (D26)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    labels = load_verdict_labels()
    spec_path, sheet_paths = find_inputs(args.data)
    llm = LLM.from_env()
    runs = [run_pipeline(llm, spec_path, sheet_paths)
            for _ in range(CONSISTENCY_RUNS if args.consistency else 1)]
    first = runs[0]
    extracted = {r.clause_id for r in first.extraction.requirements}
    scored = score_verdicts(predictions(first), labels)
    qa_score, qa_usage = run_qa(llm, first)
    write_failures(scored.failures + (qa_score.failures if qa_score else []),
                   EVAL_DIR / f"failures_{args.version}.csv")
    usage = sum((r.usage for r in runs), qa_usage)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": args.version, "system": "pipeline", "note": args.note, "model": llm.model,
        "prompt_versions": ";".join(f"{k}={v}" for k, v in PROMPT_VERSIONS.items()),
        "extraction_recall": extraction_recall(extracted, labels),
        "false_complies": scored.false_complies, "verdict_accuracy": scored.accuracy,
        "citation_correctness": citation_correctness(citation_pairs(first)),
        "consistency": consistency([predictions(r) for r in runs]) if args.consistency else None,
        "qa_refusal": qa_score.refusal if qa_score else None,
        "qa_accuracy": qa_score.accuracy if qa_score else None,
        "labelled_rows": len(labels), "llm_calls": usage.calls,
        "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
        "seconds": round(sum(r.seconds for r in runs), 1),
    }
    append_result(row)
    for key in ("extraction_recall", "false_complies", "verdict_accuracy", "citation_correctness",
                "consistency", "qa_refusal", "qa_accuracy", "llm_calls", "input_tokens", "output_tokens", "seconds"):
        print(f"{key:>22}: {row[key]}")
    print(f"{'missed clauses':>22}: {missed_clauses(extracted, labels) or 'none'}")
    print(f"Failures written to eval/failures_{args.version}.csv")


if __name__ == "__main__":
    main()
