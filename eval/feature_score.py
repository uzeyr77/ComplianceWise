"""Per-feature scoring against requirements.csv and offers.csv, plus per-case results for history.

Matching rules (label row -> what the model produced):
- A requirement label is matched within its clause: first to an extracted requirement with the
  same value, then any labels and requirements left in that clause are paired in order. So a
  wrong value still shows up as "value differs", not as "missing".
- An offer label points at a requirement label through ``req_key`` and is scored on the offer
  the model read for that requirement and vendor.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from eval.score import LABELS_DIR, vendor_key
from src.models import Requirement, Verdict
from src.units import UnknownUnit, normalise_text, parse_unit, split_items, to_number

NOT_STATED = "NOT_STATED"
CONFIDENCES = {"high", "low"}


@dataclass(frozen=True)
class RequirementLabel:
    req_key: str
    clause_id: str
    page: int
    operator: str
    value: str
    unit: str
    expected_confidence: str
    notes: str


@dataclass(frozen=True)
class OfferLabel:
    req_key: str
    vendor: str
    value: str  # or NOT_STATED
    unit: str
    page: int | None
    expected_confidence: str
    notes: str


@dataclass(frozen=True)
class CaseResult:
    """One labelled case in one run: what was expected, what came back, and whether it passed."""

    feature: str
    case: str
    expected: str
    actual: str
    passed: bool


# ---------- loading ----------

def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)
                if any((v or "").strip() for v in row.values())]


def _confidence(value: str, path: Path) -> str:
    value = (value or "high").lower()
    if value not in CONFIDENCES:
        raise ValueError(f"expected_confidence must be high or low, got {value!r} in {path}")
    return value


def load_requirement_labels(path: Path = LABELS_DIR / "requirements.csv") -> list[RequirementLabel]:
    """req_key, clause_id, page, operator, value, unit, expected_confidence, notes."""
    labels = [RequirementLabel(r["req_key"], r["clause_id"], int(r["page"]), r["operator"], r["value"],
                               r.get("unit", ""), _confidence(r.get("expected_confidence", ""), path),
                               r.get("notes", "")) for r in _rows(path)]
    keys = [label.req_key for label in labels]
    if len(keys) != len(set(keys)):
        raise ValueError(f"req_key values must be unique in {path}")
    return labels


def load_offer_labels(path: Path = LABELS_DIR / "offers.csv") -> list[OfferLabel]:
    """req_key, vendor, value, unit, page, expected_confidence, notes."""
    return [OfferLabel(r["req_key"], r["vendor"], r["value"], r.get("unit", ""),
                       int(r["page"]) if r.get("page") else None,
                       _confidence(r.get("expected_confidence", ""), path), r.get("notes", ""))
            for r in _rows(path)]


# ---------- comparing values ----------

def values_equal(expected: str, actual: object) -> bool:
    """Numbers numerically, lists as sets of items ('a|b' or 'a, b'), text after normalisation."""
    if actual is None:
        return False
    if isinstance(actual, list):
        actual = "|".join(actual)
    actual = str(actual)
    e_num, a_num = to_number(expected), to_number(actual)
    if e_num is not None and a_num is not None:
        return math.isclose(e_num, a_num, rel_tol=1e-6)
    if normalise_text(expected) == normalise_text(actual):
        return True
    return set(split_items(expected.replace("|", ","))) == set(split_items(actual.replace("|", ",")))


def units_equal(expected: str, actual: str | None) -> bool:
    """Same unit, either way it is written ('m3/h' = 'm³/h'); both empty also counts."""
    expected, actual = (expected or "").strip(), (actual or "").strip()
    if not expected or not actual:
        return not expected and not actual
    try:
        return parse_unit(expected) == parse_unit(actual)
    except UnknownUnit:
        return expected.lower() == actual.lower()


def _show(value: object, unit: str | None = None) -> str:
    if isinstance(value, list):
        value = "|".join(value)
    text = "" if value is None else (f"{value:g}" if isinstance(value, float) else str(value))
    return f"{text} {unit or ''}".strip()


# ---------- feature 1: requirements ----------

def match_requirements(labels: list[RequirementLabel], extracted: list[Requirement]
                       ) -> dict[str, Requirement | None]:
    """Map each label's req_key to the extracted requirement it corresponds to (or None)."""
    matched: dict[str, Requirement | None] = {}
    for clause in dict.fromkeys(label.clause_id for label in labels):
        pool = [r for r in extracted if r.clause_id == clause]
        pending = []
        for label in (l for l in labels if l.clause_id == clause):
            hit = next((r for r in pool if values_equal(label.value, r.value)), None)
            if hit is None:
                pending.append(label)
            else:
                matched[label.req_key] = hit
                pool.remove(hit)
        for label in pending:
            matched[label.req_key] = pool.pop(0) if pool else None
    return matched


def requirement_cases(labels: list[RequirementLabel], matched: dict[str, Requirement | None]
                      ) -> list[CaseResult]:
    """One case per requirement label: operator, value, unit, page and confidence must all match."""
    cases = []
    for label in labels:
        expected = (f"{label.operator} {_show(label.value, label.unit)} p{label.page} "
                    f"conf={label.expected_confidence}")
        req = matched.get(label.req_key)
        if req is None:
            cases.append(CaseResult("requirement", label.req_key, expected, "MISSING", False))
            continue
        actual = f"{req.operator} {_show(req.value, req.unit)} p{req.page} conf={req.confidence}"
        ok = (req.operator == label.operator and values_equal(label.value, req.value)
              and units_equal(label.unit, req.unit) and req.page == label.page
              and req.confidence == label.expected_confidence)
        cases.append(CaseResult("requirement", label.req_key, expected, actual, ok))
    return cases


# ---------- feature 2: offers ----------

def offer_cases(labels: list[OfferLabel], matched: dict[str, Requirement | None],
                verdicts: list[Verdict]) -> list[CaseResult]:
    """One case per offer label: value, unit, page (where the quote is) and confidence."""
    by_key = {(v.req_id, vendor_key(v.vendor)): v for v in verdicts}
    cases = []
    for label in labels:
        name = f"{label.req_key} @ {label.vendor}"
        stated = label.value.upper() != NOT_STATED
        expected = (f"{_show(label.value, label.unit)} p{label.page} conf={label.expected_confidence}"
                    if stated else NOT_STATED)
        req = matched.get(label.req_key)
        verdict = by_key.get((req.req_id, vendor_key(label.vendor))) if req else None
        if verdict is None:
            cases.append(CaseResult("offer", name, expected, "MISSING", False))
            continue
        offer = verdict.offer
        if offer.offered_value is None or not str(offer.offered_value).strip():
            cases.append(CaseResult("offer", name, expected, NOT_STATED, not stated))
            continue
        page = verdict.evidence_page or offer.page
        actual = f"{_show(offer.offered_value, offer.offered_unit)} p{page} conf={offer.confidence}"
        ok = (stated and values_equal(label.value, offer.offered_value)
              and units_equal(label.unit, offer.offered_unit) and page == label.page
              and offer.confidence == label.expected_confidence)
        cases.append(CaseResult("offer", name, expected, actual, ok))
    return cases


# ---------- features 3 and 4: verdicts and Q&A, per case for the history ----------

def verdict_cases(predicted: dict[tuple[str, str], str], labels: list) -> list[CaseResult]:
    """One case per verdict label (clause and vendor)."""
    return [CaseResult("verdict", f"{l.clause_id} @ {l.vendor}", l.expected,
                       predicted.get((l.clause_id, vendor_key(l.vendor)), "MISSING"),
                       predicted.get((l.clause_id, vendor_key(l.vendor))) == l.expected)
            for l in labels]


def qa_cases(results: list[tuple], refusal_text: str) -> list[CaseResult]:
    """One case per question: (label, answer text, cited clause IDs) triples."""
    cases = []
    for label, text, cited in results:
        if label.expected_clause.upper() == NOT_FOUND_QA:
            cases.append(CaseResult("qa", label.question, "refusal", "refusal" if text == refusal_text
                                    else text[:120], text == refusal_text))
        else:
            cases.append(CaseResult("qa", label.question, f"cites {label.expected_clause}",
                                    f"cites {','.join(cited)}" if cited else "refusal",
                                    label.expected_clause in cited))
    return cases


NOT_FOUND_QA = "NOT_FOUND"


# ---------- metrics ----------

def pass_rate(cases: list[CaseResult]) -> float | None:
    return sum(c.passed for c in cases) / len(cases) if cases else None


def low_confidence_recall(cases: list[CaseResult]) -> float | None:
    """Of the cases labelled low confidence, the share the model also flagged as low."""
    low = [c for c in cases if "conf=low" in c.expected]
    return sum("conf=low" in c.actual for c in low) / len(low) if low else None
