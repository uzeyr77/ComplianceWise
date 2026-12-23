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


Key = tuple[str, str]  # (clause_id, vendor_key)


@dataclass
class VerdictScore:
    false_complies: int
    accuracy: float | None
    failures: list[dict[str, str]]


def score_verdicts(predicted: dict[Key, str], labels: list[VerdictLabel]) -> VerdictScore:
    """Score clause-level verdicts. A labelled clause with no prediction counts as wrong (D25);
    predictions with no label are listed as failures but not scored."""
    correct, false_complies, failures = 0, 0, []
    labelled: set[Key] = set()
    for label in labels:
        key = (label.clause_id, vendor_key(label.vendor))
        labelled.add(key)
        actual = predicted.get(key, "MISSING")
        if actual == label.expected:
            correct += 1
            continue
        if actual == "COMPLIES":
            false_complies += 1
        failures.append({"clause_id": label.clause_id, "vendor": label.vendor,
                         "expected": label.expected, "actual": actual, "notes": label.notes})
    for (clause_id, vendor), actual in sorted(predicted.items()):
        if (clause_id, vendor) not in labelled:
            failures.append({"clause_id": clause_id, "vendor": vendor, "expected": "UNLABELLED",
                             "actual": actual, "notes": "not scored"})
    accuracy = correct / len(labels) if labels else None
    return VerdictScore(false_complies, accuracy, failures)


def citation_correctness(stated_and_found: list[tuple[int | None, int | None]]) -> float | None:
    """Share of evidence quotes whose LLM-stated page is the page that holds the quote (D13).

    Each item is (page the LLM stated, page where Python found the quote or None)."""
    if not stated_and_found:
        return None
    return sum(1 for stated, found in stated_and_found if found is not None and stated == found
               ) / len(stated_and_found)


def consistency(runs: list[dict[Key, str]]) -> float | None:
    """Share of keys with the same verdict in every run."""
    if len(runs) < 2:
        return None
    keys = set().union(*runs)
    if not keys:
        return None
    return sum(1 for k in keys if len({run.get(k) for run in runs}) == 1) / len(keys)


NOT_FOUND = "NOT_FOUND"


@dataclass(frozen=True)
class QALabel:
    question: str
    expected_clause: str  # a clause ID, or NOT_FOUND


def load_qa_labels(path: Path = LABELS_DIR / "qa.csv") -> list[QALabel]:
    """Load question, expected_clause."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [QALabel(row["question"].strip(), row["expected_clause"].strip())
                for row in csv.DictReader(f) if row["question"].strip()]


@dataclass
class QAScore:
    refusal: float | None  # unanswerable questions that returned the exact refusal string
    accuracy: float | None  # answerable questions whose citations include the expected clause
    failures: list[dict[str, str]]


def score_qa(results: list[tuple[QALabel, str, list[str]]], refusal_text: str) -> QAScore:
    """Score (label, answer text, cited clause IDs) triples (D27)."""
    unanswerable = [(l, t, c) for l, t, c in results if l.expected_clause.upper() == NOT_FOUND]
    answerable = [(l, t, c) for l, t, c in results if l.expected_clause.upper() != NOT_FOUND]
    failures = []
    refused = 0
    for label, text, _ in unanswerable:
        if text == refusal_text:
            refused += 1
        else:
            failures.append({"clause_id": "QA", "vendor": "", "expected": NOT_FOUND,
                             "actual": text[:200], "notes": label.question})
    cited_ok = 0
    for label, text, cited in answerable:
        if label.expected_clause in cited:
            cited_ok += 1
        else:
            failures.append({"clause_id": "QA", "vendor": "", "expected": label.expected_clause,
                             "actual": ",".join(cited) or text[:200], "notes": label.question})
    return QAScore(refused / len(unanswerable) if unanswerable else None,
                   cited_ok / len(answerable) if answerable else None, failures)


def write_failures(failures: list[dict[str, str]], path: Path) -> None:
    """Write the per-row failure file for manual error analysis."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clause_id", "vendor", "expected", "actual", "notes"])
        writer.writeheader()
        writer.writerows(failures)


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
