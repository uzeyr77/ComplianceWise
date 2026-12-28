"""Feature 3: comparing a requirement with a datasheet offer gives the right verdict.

Every row of tests/cases/comparison.csv is one test case. To add a case, add a row:
- required_value: use | to separate a list (one_of, includes).
- quote_in_datasheet: "yes" puts the evidence quote in the datasheet text; "no" leaves it out.
- expected_reason_contains: text that must appear in the verdict's reason.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.check import decide_verdict
from src.models import Offer, Page, Requirement
from src.units import to_number

CASES = Path(__file__).parent / "cases" / "comparison.csv"


def load_cases() -> list[dict[str, str]]:
    with CASES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build(case: dict[str, str]) -> tuple[Requirement, Offer, list[Page]]:
    """Turn one CSV row into a requirement, an offer and a one-page datasheet."""
    op = case["operator"]
    raw = case["required_value"]
    value = raw.split("|") if op in ("one_of", "includes") else (to_number(raw) if to_number(raw) is not None else raw)
    req = Requirement(req_id="1.1#1", clause_id="1.1", parameter="Parameter", operator=op, value=value,
                      unit=case["required_unit"] or None, page=1, source_quote="q",
                      confidence=case["spec_confidence"] or "high", confidence_note="unclear limit")
    offered = case["offered_value"] or None
    quote = f"Rated {offered} {case['offered_unit']}".strip() if offered else None
    offer = Offer(req_id="1.1#1", clause_id="1.1", vendor="Vendor A", offered_value=offered,
                  offered_unit=case["offered_unit"] or None, evidence_quote=quote, page=1,
                  confidence=case["offer_confidence"] or "high")
    sheet_text = f"VENDOR A DATASHEET\n{quote}\n" if quote and case["quote_in_datasheet"] == "yes" else "VENDOR A DATASHEET\n"
    return req, offer, [Page(page=1, text=sheet_text)]


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["case"])
def test_comparison_case(case: dict[str, str]) -> None:
    req, offer, pages = build(case)
    verdict = decide_verdict(req, offer, pages)
    assert verdict.status == case["expected_status"], verdict.reason
    assert case["expected_reason_contains"] in verdict.reason
