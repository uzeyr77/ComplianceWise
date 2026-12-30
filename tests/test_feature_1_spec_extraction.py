"""Feature 1: a spec (or a piece of one) becomes requirements with clause, page, unit and confidence.

Each test feeds a small spec text through the real chunker, scripts what the model answers,
and asserts what the pipeline keeps. The model never gives page numbers: pages always come
from where the chunker found the clause, so they cannot be invented.
"""

from __future__ import annotations

from src.extract import extract_requirements
from src.ingest import chunk_spec
from src.models import Page
from tests.fakes import FakeLLM

SPEC_PAGE_1 = """PUMP SPECIFICATION P-3101
SECTION 3 - PERFORMANCE REQUIREMENTS
3.1  Design flow rate shall be 450 m3/h at 32 m TDH.
3.2  Minimum pump efficiency at the design point shall be 70 %.
3.3  Maximum pump speed shall not exceed 900 rpm.
SECTION 5 - MOTOR
5.1  Motor rating shall not exceed 110 kW. The motor shall be
"""
SPEC_PAGE_2 = """suitable for continuous duty.
5.2  Enclosure: TEFC, minimum IP55.
5.3  Noise shall be low.
"""


def req(clause, parameter, op, value, unit, quote, confidence="high", note=None):
    item = {"clause_id": clause, "parameter": parameter, "operator": op, "value": value,
            "unit": unit, "source_quote": quote, "confidence": confidence}
    if note is not None:
        item["confidence_note"] = note
    return item


def extract(*answers):
    chunks = chunk_spec([Page(page=1, text=SPEC_PAGE_1), Page(page=2, text=SPEC_PAGE_2)], "spec")
    return extract_requirements(FakeLLM(list(answers)), chunks)


SECTION_3 = {"requirements": [
    req("3.1", "Duty point", "text", "450 m3/h at 32 m TDH", None,
        "Design flow rate shall be 450 m3/h at 32 m TDH."),
    req("3.2", "Pump efficiency", ">=", 70, "%", "Minimum pump efficiency at the design point shall be 70 %."),
    req("3.3", "Pump speed", "<=", 900, "rpm", "Maximum pump speed shall not exceed 900 rpm."),
]}
SECTION_5 = {"requirements": [
    req("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW."),
    req("5.2", "Enclosure", "==", "TEFC", None, "Enclosure: TEFC"),
    req("5.2", "Ingress protection", ">=", "IP55", None, "minimum IP55"),
    req("5.3", "Noise", "text", "Noise shall be low.", None, "Noise shall be low.",
        confidence="low", note="No noise limit or unit is given."),
]}


def by_id(result):
    return {r.req_id: r for r in result.requirements}


def test_every_requirement_has_clause_page_and_unit_as_written():
    reqs = by_id(extract(SECTION_3, SECTION_5))
    assert (reqs["3.2#1"].page, reqs["3.2#1"].unit, reqs["3.2#1"].value) == (1, "%", 70.0)
    assert (reqs["3.3#1"].page, reqs["3.3#1"].unit, reqs["3.3#1"].operator) == (1, "rpm", "<=")
    assert (reqs["5.2#1"].page, reqs["5.2#2"].page) == (2, 2)


def test_clause_crossing_page_break_cites_its_start_page():
    assert by_id(extract(SECTION_3, SECTION_5))["5.1#1"].page == 1


def test_clause_with_two_requirements_gives_two_rows():
    reqs = extract(SECTION_3, SECTION_5).requirements
    clause_5_2 = [r for r in reqs if r.clause_id == "5.2"]
    assert [(r.req_id, r.operator, r.value) for r in clause_5_2] == [("5.2#1", "==", "TEFC"), ("5.2#2", ">=", "IP55")]


def test_low_confidence_is_kept_with_its_reason():
    noise = by_id(extract(SECTION_3, SECTION_5))["5.3#1"]
    assert noise.confidence == "low"
    assert noise.confidence_note == "No noise limit or unit is given."


def test_high_confidence_drops_any_note():
    answer = {"requirements": [req("3.3", "Pump speed", "<=", 900, "rpm",
                                   "Maximum pump speed shall not exceed 900 rpm.", note="ignore me")]}
    speed = extract(answer, {"requirements": []}).requirements[0]
    assert speed.confidence == "high" and speed.confidence_note is None


def test_answer_without_confidence_is_rejected_and_retried():
    no_confidence = {"requirements": [{k: v for k, v in SECTION_3["requirements"][2].items() if k != "confidence"}]}
    llm = FakeLLM([no_confidence, SECTION_3, SECTION_5])
    chunks = chunk_spec([Page(page=1, text=SPEC_PAGE_1), Page(page=2, text=SPEC_PAGE_2)], "spec")
    result = extract_requirements(llm, chunks)
    assert "confidence" in llm.prompts[1] and "failed validation" in llm.prompts[1]
    assert len(result.requirements) == 7


def test_requirement_with_made_up_quote_is_dropped():
    made_up = {"requirements": [req("3.3", "Pump speed", "<=", 850, "rpm", "Pump speed shall not exceed 850 rpm.")]}
    result = extract(made_up, SECTION_5)
    assert "3.3#1" not in by_id(result)
    assert any("3.3" in d and "source_quote" in d for d in result.dropped)


def test_unit_is_never_converted_or_changed():
    answer = {"requirements": [req("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW.")]}
    motor = extract({"requirements": []}, answer).requirements[0]
    assert (motor.value, motor.unit) == (110.0, "kW")
