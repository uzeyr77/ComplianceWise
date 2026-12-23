"""Tests for the verdict rules, offer reading and clause roll-up (M3)."""

from __future__ import annotations

from src.check import check_vendor, decide_verdict, roll_up
from src.models import Datasheet, Offer, Page, Requirement, Verdict
from tests.fakes import FakeLLM

SHEET = Datasheet(vendor="Vendor A", file_hash="h", pages=[
    Page(page=1, text="VENDOR A - Model SX-200\nRated capacity ...... 480 m3/h @ 33 m\n"
                      "Motor ............... 150 HP, TEFC, IP56\n"),
    Page(page=2, text="Certifications ...... UL, CE\nShaft sleeve ........ 304 SS\n"),
])


def req(rid, op, value, unit=None, parameter="Param"):
    return Requirement(req_id=rid, clause_id=rid.split("#")[0], parameter=parameter, operator=op,
                       value=value, unit=unit, page=1, source_quote="q")


def offer(value, unit=None, quote=None, page=1, confidence="high", rid="5.1#1"):
    return Offer(req_id=rid, clause_id=rid.split("#")[0], vendor="Vendor A", offered_value=value,
                 offered_unit=unit, evidence_quote=quote, page=page, confidence=confidence)


MOTOR = req("5.1#1", "<=", 110, "kW", "Motor rating")


def test_no_value_is_not_stated():
    v = decide_verdict(MOTOR, offer(None), SHEET.pages)
    assert v.status == "NOT_STATED" and "motor rating" in v.reason


def test_fabricated_quote_needs_review():
    v = decide_verdict(MOTOR, offer("100", "kW", "Motor 100 kW"), SHEET.pages)
    assert v.status == "NEEDS_REVIEW" and "not found" in v.reason


def test_missing_quote_needs_review():
    assert decide_verdict(MOTOR, offer("100", "kW", None), SHEET.pages).status == "NEEDS_REVIEW"


def test_low_confidence_needs_review():
    v = decide_verdict(MOTOR, offer("150", "HP", "Motor 150 HP", confidence="low"), SHEET.pages)
    assert v.status == "NEEDS_REVIEW"


def test_text_operator_needs_review_but_keeps_evidence():
    duty = req("3.1#1", "text", "450 m3/h at 32 m TDH")
    v = decide_verdict(duty, offer("480 m3/h @ 33 m", quote="Rated capacity 480 m3/h @ 33 m",
                                   rid="3.1#1"), SHEET.pages)
    assert v.status == "NEEDS_REVIEW" and v.evidence_page == 1


def test_unknown_unit_needs_review():
    v = decide_verdict(MOTOR, offer("150", "zorks", "150 HP"), SHEET.pages)
    assert v.status == "NEEDS_REVIEW"


def test_deviates_and_complies():
    v = decide_verdict(MOTOR, offer("150", "HP", "150 HP"), SHEET.pages)
    assert v.status == "DEVIATES" and v.reason.startswith("150 HP = 111.9 kW > 110 kW")
    ip = req("5.2#2", ">=", "IP55")
    assert decide_verdict(ip, offer("IP56", quote="IP56", rid="5.2#2"), SHEET.pages).status == "COMPLIES"


def test_wrong_page_is_corrected_but_kept_for_scoring():
    v = decide_verdict(req("4.2#1", "==", "316 stainless steel"),
                       offer("304 SS", quote="Shaft sleeve 304 SS", page=1, rid="4.2#1"), SHEET.pages)
    assert v.status == "DEVIATES" and v.evidence_page == 2 and v.offer.page == 1


def verdict(clause, status, rid=None):
    o = offer(None, rid=rid or f"{clause}#1")
    return Verdict(req_id=o.req_id, clause_id=clause, vendor="Vendor A", status=status, reason="", offer=o)


def test_roll_up_most_cautious_wins():
    cases = [
        (["COMPLIES", "COMPLIES"], "COMPLIES"),
        (["COMPLIES", "NOT_STATED"], "NOT_STATED"),
        (["NOT_STATED", "NEEDS_REVIEW"], "NEEDS_REVIEW"),
        (["NEEDS_REVIEW", "DEVIATES", "COMPLIES"], "DEVIATES"),
    ]
    for statuses, expected in cases:
        rolled = roll_up([verdict("5.2", s, f"5.2#{i}") for i, s in enumerate(statuses, 1)])
        assert len(rolled) == 1 and rolled[0].status == expected
        assert len(rolled[0].verdicts) == len(statuses)


def test_check_vendor_end_to_end_with_fake_llm():
    reqs = [MOTOR, req("5.3#1", "includes", ["CSA"], parameter="Certification"),
            req("4.2#1", "==", "316 stainless steel"), req("6.1#1", "<=", 85, "dB(A)")]
    offers = {"offers": [
        {"req_id": "5.1#1", "offered_value": "150", "offered_unit": "HP",
         "evidence_quote": "Motor ............... 150 HP", "page": 1, "confidence": "high"},
        {"req_id": "5.3#1", "offered_value": "UL, CE", "offered_unit": None,
         "evidence_quote": "Certifications ...... UL, CE", "page": 2, "confidence": "high"},
        {"req_id": "4.2#1", "offered_value": "304 SS", "offered_unit": None,
         "evidence_quote": "Shaft sleeve 304 SS", "page": 2, "confidence": "high"},
    ]}
    llm = FakeLLM([offers])
    verdicts, usage = check_vendor(llm, reqs, SHEET)
    assert len(llm.prompts) == 1 and usage.calls == 1
    assert "--- PAGE 2 ---" in llm.prompts[0] and '"req_id": "5.3#1"' in llm.prompts[0]
    assert [v.status for v in verdicts] == ["DEVIATES", "DEVIATES", "DEVIATES", "NEEDS_REVIEW"]
    assert "no offer" in verdicts[3].reason


def test_invalid_output_twice_makes_everything_needs_review():
    verdicts, _ = check_vendor(FakeLLM(["{}", "[]"]), [MOTOR], SHEET)
    assert [v.status for v in verdicts] == ["NEEDS_REVIEW"]
