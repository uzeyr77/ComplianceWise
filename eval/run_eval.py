"""Run the pipeline on the labelled inputs in data/ and score every feature.

Usage: ``python -m eval.run_eval --version v1 --note "first run" [--consistency] [--set set2]``

``--set NAME`` uses data/NAME and eval/labels/NAME and writes its results to eval/NAME, so document
sets never mix. Without it the first set is used (data/, eval/labels/, eval/).

One pipeline run is scored on all four features against eval/labels/:
requirements.csv (feature 1), offers.csv (feature 2), verdicts.csv (feature 3) and qa.csv
(feature 4). Only verdicts.csv is required; missing files leave their metrics blank.

Writes: one row to eval/results.csv, one row per labelled case to eval/history.csv,
eval/failures_<version>.csv (failing cases only) and a refreshed eval/report.md.
"""

from __future__ import annotations

import argparse
import csv
import logging
from datetime import datetime, timezone
from pathlib import Path

from eval.feature_score import (
    CaseResult, load_offer_labels, load_requirement_labels, low_confidence_recall, match_requirements,
    offer_cases, pass_rate, qa_cases, requirement_cases, verdict_cases,
)
from eval.report import append_history, write_report
from eval.score import (
    LABELS_DIR, Key, QAScore, append_result, citation_correctness, consistency, extraction_recall,
    load_qa_labels, load_verdict_labels, missed_clauses, score_qa, score_verdicts, vendor_key,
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


def set_dirs(name: str | None) -> tuple[Path, Path, Path]:
    """(data, labels, output) folders of a document set; the first set has no name."""
    if not name:
        return Path("data"), LABELS_DIR, EVAL_DIR
    out = EVAL_DIR / name
    out.mkdir(exist_ok=True)
    return Path("data") / name, LABELS_DIR / name, out


def predictions(result: PipelineResult) -> dict[Key, str]:
    return {(cv.clause_id, vendor_key(cv.vendor)): cv.status for cv in result.clause_verdicts}


def citation_pairs(result: PipelineResult) -> list[tuple[int | None, int | None]]:
    return [(v.offer.page, v.evidence_page) for v in result.verdicts if v.offer.evidence_quote]


def run_qa(llm: LLM, result: PipelineResult, labels_dir: Path = LABELS_DIR) -> tuple[list[tuple], Usage]:
    """Answer every question in qa.csv, if it exists. Returns (label, answer, cited) triples."""
    path = labels_dir / "qa.csv"
    if not path.exists():
        logging.warning("No %s; Q&A metrics left blank.", path)
        return [], Usage()
    index, usage = HybridIndex.build(llm, result.chunks, result.spec_hash)
    triples = []
    for label in load_qa_labels(path):
        answer = answer_question(llm, index, label.question)
        write_record("qa", qa_record(answer, llm.model, result.spec_hash))
        usage = usage + answer.usage
        triples.append((label, answer.text, [c for c, _ in answer.citations]))
    return triples, usage


def feature_cases(result: PipelineResult, labels_dir: Path = LABELS_DIR) -> tuple[list[CaseResult], list[CaseResult]]:
    """Requirement and offer cases, from whichever of the two label files exist."""
    req_path, offer_path = labels_dir / "requirements.csv", labels_dir / "offers.csv"
    if not req_path.exists():
        return [], []
    labels = load_requirement_labels(req_path)
    matched = match_requirements(labels, result.extraction.requirements)
    offers = offer_cases(load_offer_labels(offer_path), matched, result.verdicts) if offer_path.exists() else []
    return requirement_cases(labels, matched), offers


def write_failures(cases: list[CaseResult], unlabelled: list[dict[str, str]], path: Path) -> None:
    """Failing cases from every feature, plus verdicts with no label (listed, not scored)."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature", "case", "expected", "actual"])
        writer.writerows([c.feature, c.case, c.expected, c.actual] for c in cases if not c.passed)
        writer.writerows(["verdict", f"{u['clause_id']} @ {u['vendor']}", "UNLABELLED", u["actual"]]
                         for u in unlabelled)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score the pipeline against eval/labels.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--data", type=Path, help="override the data folder")
    parser.add_argument("--set", dest="set_name", help="document set, e.g. set2")
    parser.add_argument("--consistency", action="store_true", help=f"run {CONSISTENCY_RUNS} passes (D26)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    data_dir, labels_dir, out_dir = set_dirs(args.set_name)
    labels = load_verdict_labels(labels_dir / "verdicts.csv")
    spec_path, sheet_paths = find_inputs(args.data or data_dir)
    llm = LLM.from_env()
    runs = [run_pipeline(llm, spec_path, sheet_paths)
            for _ in range(CONSISTENCY_RUNS if args.consistency else 1)]
    first = runs[0]
    scored = score_verdicts(predictions(first), labels)
    triples, qa_usage = run_qa(llm, first, labels_dir)
    qa_score: QAScore | None = score_qa(triples, REFUSAL) if triples else None
    req_cases, off_cases = feature_cases(first, labels_dir)
    cases = req_cases + off_cases + verdict_cases(predictions(first), labels) + qa_cases(triples, REFUSAL)
    extracted = {r.clause_id for r in first.extraction.requirements}
    usage = sum((r.usage for r in runs), qa_usage)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": args.version, "system": "pipeline", "note": args.note, "model": llm.model,
        "prompt_versions": ";".join(f"{k}={v}" for k, v in PROMPT_VERSIONS.items()),
        "extraction_recall": extraction_recall(extracted, labels),
        "false_complies": scored.false_complies, "verdict_accuracy": scored.accuracy,
        "citation_correctness": citation_correctness(citation_pairs(first)),
        "requirement_accuracy": pass_rate(req_cases),
        "requirement_low_conf_recall": low_confidence_recall(req_cases),
        "offer_accuracy": pass_rate(off_cases), "offer_low_conf_recall": low_confidence_recall(off_cases),
        "consistency": consistency([predictions(r) for r in runs]) if args.consistency else None,
        "qa_refusal": qa_score.refusal if qa_score else None,
        "qa_accuracy": qa_score.accuracy if qa_score else None,
        "labelled_rows": len(labels), "llm_calls": usage.calls,
        "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
        "seconds": round(sum(r.seconds for r in runs), 1),
    }
    append_result(row, out_dir / "results.csv")
    append_history(cases, row, out_dir / "history.csv")
    unlabelled = [f for f in scored.failures if f["expected"] == "UNLABELLED"]
    write_failures(cases, unlabelled, out_dir / f"failures_{args.version}.csv")
    write_report(out_dir)
    for key in ("false_complies", "verdict_accuracy", "extraction_recall", "requirement_accuracy",
                "requirement_low_conf_recall", "offer_accuracy", "offer_low_conf_recall",
                "citation_correctness", "consistency", "qa_refusal", "qa_accuracy",
                "llm_calls", "input_tokens", "output_tokens", "seconds"):
        print(f"{key:>28}: {row[key]}")
    print(f"{'missed clauses':>28}: {missed_clauses(extracted, labels) or 'none'}")
    print(f"Failing cases: {out_dir / f'failures_{args.version}.csv'}   Report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
