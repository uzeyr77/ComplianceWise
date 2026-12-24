"""Tests for cited Q&A and its refusal rules (M4)."""

from __future__ import annotations

from src.qa import REFUSAL, answer_question
from src.retrieve import HybridIndex
from tests.fakes import FakeLLM
from tests.test_retrieve import CHUNKS, hashed_bow


def ask(response, tmp_path, question="What is the maximum motor rating?"):
    llm = FakeLLM([response], embed_fn=hashed_bow)
    index, _ = HybridIndex.build(llm, CHUNKS, "h", tmp_path)
    return answer_question(llm, index, question), llm


def test_answer_with_valid_citation(tmp_path):
    answer, llm = ask({"found": True, "answer": "Motor rating shall not exceed 110 kW [5.1, p2].",
                       "citations": [{"clause_id": "5.1", "page": 9}]}, tmp_path)
    assert answer.found and answer.text.endswith("[5.1, p2].")
    assert answer.citations == [("5.1", 2)]  # page taken from the retrieved chunk
    assert "[clause 5.1 | page 2]" in llm.prompts[0]


def test_decorated_citation_is_accepted(tmp_path):
    answer, _ = ask({"found": True, "answer": "110 kW [5.1, p2].",
                     "citations": [{"clause_id": "clause 5.1 | page 2", "page": 2}]}, tmp_path)
    assert answer.found and answer.citations == [("5.1", 2)]


def test_not_found_returns_exact_refusal(tmp_path):
    answer, _ = ask({"found": False, "answer": "No idea.", "citations": []}, tmp_path)
    assert answer.text == REFUSAL and not answer.found


def test_found_without_citations_is_refused(tmp_path):
    answer, _ = ask({"found": True, "answer": "Probably 110 kW.", "citations": []}, tmp_path)
    assert answer.text == REFUSAL


def test_citation_outside_retrieved_chunks_is_refused(tmp_path):
    answer, _ = ask({"found": True, "answer": "Paint shall be epoxy [9.9, p4].",
                     "citations": [{"clause_id": "9.9", "page": 4}]}, tmp_path)
    assert answer.text == REFUSAL


def test_invalid_json_is_refused(tmp_path):
    answer, _ = ask("not json", tmp_path)
    assert answer.text == REFUSAL
