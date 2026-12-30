"""Tests for requirement extraction with a scripted LLM (M2)."""

from __future__ import annotations

from src.extract import extract_requirements, format_clauses, group_sections
from src.llm import LLMError
from src.models import Chunk
from tests.fakes import FakeLLM

M = "SECTION 5 - MOTOR"
CHUNKS = [
    Chunk(doc_id="s", clause_id="5.1", section_title=M, page=2,
          text=f"{M}\n5.1  Motor rating shall not exceed 110 kW."),
    Chunk(doc_id="s", clause_id="5.2", section_title=M, page=2,
          text=f"{M}\n5.2  Enclosure: TEFC, minimum IP55."),
]


def item(clause_id, parameter, operator, value, unit, quote, confidence="high"):
    return {"clause_id": clause_id, "parameter": parameter, "operator": operator,
            "value": value, "unit": unit, "source_quote": quote, "confidence": confidence}


GOOD = {"requirements": [
    item("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW."),
    item("5.2", "Enclosure", "==", "TEFC", None, "Enclosure: TEFC"),
    item("5.2", "Ingress protection", ">=", "IP55", None, "minimum IP55"),
]}


def test_one_call_per_section_and_multi_requirement_clause():
    llm = FakeLLM([GOOD])
    result = extract_requirements(llm, CHUNKS)
    assert len(llm.prompts) == 1
    assert [r.req_id for r in result.requirements] == ["5.1#1", "5.2#1", "5.2#2"]
    assert result.requirements[0].value == 110.0 and result.requirements[0].page == 2
    assert "[clause 5.2 | page 2]" in llm.prompts[0]
    assert "SECTION 5 - MOTOR" in llm.prompts[0]


def test_decorated_clause_id_is_reduced_to_number():
    data = {"requirements": [item("clause 5.1 | page 2", "Motor rating", "<=", 110, "kW",
                                  "Motor rating shall not exceed 110 kW.")]}
    reqs = extract_requirements(FakeLLM([data]), CHUNKS).requirements
    assert [(r.clause_id, r.req_id) for r in reqs] == [("5.1", "5.1#1")]


def test_fabricated_quote_is_dropped():
    bad = {"requirements": [item("5.1", "Motor rating", "<=", 110, "kW", "Motor shall not exceed 110 kW")]}
    result = extract_requirements(FakeLLM([bad]), CHUNKS)
    assert result.requirements == []
    assert "source_quote not found" in result.dropped[0]


def test_unknown_clause_is_dropped():
    bad = {"requirements": [item("9.9", "X", "==", "Y", None, "Motor rating")]}
    assert "not in this section" in extract_requirements(FakeLLM([bad]), CHUNKS).dropped[0]


def test_validation_retry_includes_error_then_succeeds():
    invalid = {"requirements": [item("5.1", "Motor rating", "less than", 110, "kW", "x")]}
    llm = FakeLLM([invalid, GOOD])
    result = extract_requirements(llm, CHUNKS)
    assert len(result.requirements) == 3
    assert "failed validation" in llm.prompts[1] and "operator" in llm.prompts[1]


def test_section_skipped_after_second_failure():
    result = extract_requirements(FakeLLM(["not json", "still not json"]), CHUNKS)
    assert result.requirements == [] and result.skipped_sections == [M]


def test_falls_back_to_split_schema_on_400():
    split = {"requirements": [
        {"clause_id": "5.3", "parameter": "Certification", "operator": "includes",
         "value_list": ["CSA"], "unit": None, "source_quote": "CSA certified",
         "confidence": "high"}]}
    chunks = [Chunk(doc_id="s", clause_id="5.3", section_title=M, page=2,
                    text=f"{M}\n5.3  Motor shall be CSA certified.")]
    llm = FakeLLM([LLMError("schema", 400), split])
    result = extract_requirements(llm, chunks)
    assert result.schema_mode == "split"
    assert result.requirements[0].value == ["CSA"]
    assert "value_list" in str(llm.schemas[-1])


def test_single_string_for_includes_becomes_list():
    data = {"requirements": [item("5.1", "Cert", "includes", "CSA", None, "Motor rating")]}
    assert extract_requirements(FakeLLM([data]), CHUNKS).requirements[0].value == ["CSA"]


def test_grouping_skips_fallback_chunks_and_strips_heading():
    chunks = CHUNKS + [Chunk(doc_id="s", clause_id=None, section_title="", page=1, text="free text")]
    groups = group_sections(chunks)
    assert [title for title, _ in groups] == [M]
    assert format_clauses(CHUNKS).count(M) == 0
