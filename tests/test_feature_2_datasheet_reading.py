"""Feature 2: a vendor datasheet is read into offers: value, unit, quote, page and confidence.

Each test feeds a small datasheet through ``read_datasheet`` with a scripted model answer and
asserts what is kept. No verdict is decided here; that is feature 3.
"""

from __future__ import annotations

from src.check import check_vendor, read_datasheet
from src.models import Datasheet, Page, Requirement
from tests.fakes import FakeLLM

SHEET = Datasheet(vendor="Vendor A", file_hash="h", pages=[
    Page(page=1, text="VENDOR A - Model SX-200 Slurry Pump\nRated capacity ...... 480 m3/h @ 33 m\n"
                      "Operating speed ..... 850 rpm\nMotor ............... 150 HP, TEFC, IP56\n"),
    Page(page=2, text="Shaft sleeve ........ 304 SS\nCertifications ...... UL, CE\nEfficiency .......... 72\n"),
])


def requirement(rid, parameter, op, value, unit=None):
    return Requirement(req_id=rid, clause_id=rid.split("#")[0], parameter=parameter, operator=op,
                       value=value, unit=unit, page=1, source_quote="q")


REQS = [requirement("3.3#1", "Pump speed", "<=", 900, "rpm"),
        requirement("5.1#1", "Motor rating", "<=", 110, "kW"),
        requirement("3.2#1", "Pump efficiency", ">=", 70, "%"),
        requirement("6.1#1", "Paint system", "==", "epoxy")]


def offer(rid, value, unit, quote, page, confidence="high", note=None):
    return {"req_id": rid, "offered_value": value, "offered_unit": unit, "evidence_quote": quote,
            "page": page, "confidence": confidence, "confidence_note": note}


ANSWER = {"offers": [
    offer("3.3#1", "850", "rpm", "Operating speed ..... 850 rpm", 1),
    offer("5.1#1", "150", "HP", "Motor ............... 150 HP", 1),
    offer("3.2#1", "72", None, "Efficiency .......... 72", 2, "low", "No unit next to 72."),
    offer("6.1#1", None, None, None, None),
]}


def test_value_unit_quote_and_page_are_kept_as_read():
    reading = read_datasheet(FakeLLM([ANSWER]), REQS, SHEET)
    speed, motor = reading.offers["3.3#1"], reading.offers["5.1#1"]
    assert (speed.offered_value, speed.offered_unit, speed.page) == ("850", "rpm", 1)
    assert (motor.offered_value, motor.offered_unit) == ("150", "HP")  # not converted
    assert motor.vendor == "Vendor A" and motor.clause_id == "5.1"


def test_low_confidence_reading_is_kept_with_its_reason():
    eff = read_datasheet(FakeLLM([ANSWER]), REQS, SHEET).offers["3.2#1"]
    assert eff.confidence == "low" and eff.confidence_note == "No unit next to 72."


def test_not_stated_value_comes_back_empty():
    paint = read_datasheet(FakeLLM([ANSWER]), REQS, SHEET).offers["6.1#1"]
    assert paint.offered_value is None and paint.evidence_quote is None


def test_one_call_per_datasheet_with_page_markers_and_units():
    llm = FakeLLM([ANSWER])
    read_datasheet(llm, REQS, SHEET)
    assert len(llm.prompts) == 1
    assert "--- PAGE 1 ---" in llm.prompts[0] and "--- PAGE 2 ---" in llm.prompts[0]
    assert '"unit": "kW"' in llm.prompts[0]


def test_unknown_and_duplicate_offers_are_ignored():
    answer = {"offers": [offer("3.3#1", "850", "rpm", "Operating speed 850 rpm", 1),
                         offer("3.3#1", "999", "rpm", "x", 1),
                         offer("9.9#1", "1", None, "x", 1)]}
    reading = read_datasheet(FakeLLM([answer]), REQS, SHEET)
    assert list(reading.offers) == ["3.3#1"] and reading.offers["3.3#1"].offered_value == "850"


def test_unusable_model_output_is_reported():
    reading = read_datasheet(FakeLLM(["{}", "not json"]), REQS, SHEET)
    assert reading.offers == {} and reading.problem == "model output invalid after retry"


def test_wrong_page_is_corrected_to_where_the_quote_is():
    answer = {"offers": [offer("3.3#1", "304 SS", None, "Shaft sleeve 304 SS", 1)]}
    req = [requirement("3.3#1", "Shaft sleeve", "==", "316 SS")]
    verdict = check_vendor(FakeLLM([answer]), req, SHEET)[0][0]
    assert verdict.offer.page == 1 and verdict.evidence_page == 2


def test_requirement_without_an_offer_needs_review():
    answer = {"offers": [offer("3.3#1", "850", "rpm", "Operating speed 850 rpm", 1)]}
    verdicts, _ = check_vendor(FakeLLM([answer]), REQS[:2], SHEET)
    assert verdicts[1].status == "NEEDS_REVIEW" and "no offer" in verdicts[1].reason
