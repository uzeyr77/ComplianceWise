"""Shared scoring functions for the pipeline and the baseline. Label files are read, never written."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

LABELS_DIR = Path(__file__).parent / "labels"
RESULTS_CSV = Path(__file__).parent / "results.csv"
STATUSES = {"COMPLIES", "DEVIATES", "NOT_STATED", "NEEDS_REVIEW"}
RESULT_COLUMNS = [
    "timestamp", "version", "system", "note", "model", "prompt_versions",
    "extraction_recall", "false_complies", "verdict_accuracy", "citation_correctness",
    "consistency", "qa_refusal", "qa_accuracy", "labelled_rows",
    "llm_calls", "input_tokens", "output_tokens", "seconds",
]


@dataclass(frozen=True)
class VerdictLabel:
    clause_id: str
    vendor: str
    expected: str
    notes: str


def vendor_key(name: str) -> str:
    """Case- and whitespace-insensitive vendor key, so labels match file-derived names."""
    return " ".join(name.lower().split())


def load_verdict_labels(path: Path = LABELS_DIR / "verdicts.csv") -> list[VerdictLabel]:
    """Load clause_id, vendor, expected_verdict, notes."""
    if not path.exists():
        raise FileNotFoundError(f"Label file not found: {path}")
    labels = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            expected = row["expected_verdict"].strip().upper()
            if expected not in STATUSES:
                raise ValueError(f"Unknown expected_verdict {expected!r} in {path}")
            labels.append(VerdictLabel(row["clause_id"].strip(), row["vendor"].strip(),
                                       expected, (row.get("notes") or "").strip()))
    return labels


def extraction_recall(extracted_clause_ids: set[str], labels: list[VerdictLabel]) -> float | None:
    """Share of labelled clause IDs with at least one extracted requirement (D24)."""
    labelled = {label.clause_id for label in labels}
    if not labelled:
        return None
    return len(labelled & extracted_clause_ids) / len(labelled)


def missed_clauses(extracted_clause_ids: set[str], labels: list[VerdictLabel]) -> list[str]:
    """Labelled clause IDs with no extracted requirement."""
    return sorted({label.clause_id for label in labels} - extracted_clause_ids)


def append_result(row: dict[str, object], path: Path = RESULTS_CSV) -> None:
    """Append one row to results.csv, writing the header if the file is new."""
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({col: _fmt(row.get(col)) for col in RESULT_COLUMNS})


def _fmt(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return value
