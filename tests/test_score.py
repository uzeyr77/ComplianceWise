"""Tests for the shared scoring functions."""

from __future__ import annotations

import csv

import pytest

from eval.score import (
    QALabel, VerdictLabel, append_result, score_qa, citation_correctness, consistency, extraction_recall,
    load_verdict_labels, missed_clauses, score_verdicts,
)

LABELS = [VerdictLabel("3.1", "Vendor A", "NEEDS_REVIEW", ""),
          VerdictLabel("3.1", "Vendor B", "NEEDS_REVIEW", ""),
          VerdictLabel("5.1", "Vendor A", "DEVIATES", "")]


def test_extraction_recall_by_distinct_clause():
    assert extraction_recall({"3.1"}, LABELS) == 0.5
    assert extraction_recall({"3.1", "5.1", "9.9"}, LABELS) == 1.0
    assert extraction_recall(set(), []) is None
    assert missed_clauses({"3.1"}, LABELS) == ["5.1"]


def test_load_labels_validates_status(tmp_path):
    path = tmp_path / "verdicts.csv"
    path.write_text("clause_id,vendor,expected_verdict,notes\n5.1,Vendor A,deviates,HP\n")
    assert load_verdict_labels(path) == [VerdictLabel("5.1", "Vendor A", "DEVIATES", "HP")]
    path.write_text("clause_id,vendor,expected_verdict,notes\n5.1,Vendor A,MAYBE,\n")
    with pytest.raises(ValueError):
        load_verdict_labels(path)


def test_score_verdicts_counts_false_complies_and_missing():
    predicted = {("3.1", "vendor a"): "NEEDS_REVIEW", ("3.1", "vendor b"): "COMPLIES",
                 ("9.9", "vendor a"): "DEVIATES"}
    scored = score_verdicts(predicted, LABELS)
    assert scored.false_complies == 1
    assert scored.accuracy == 1 / 3  # 5.1/Vendor A missing counts as wrong
    actuals = {(f["clause_id"], f["actual"]) for f in scored.failures}
    assert ("5.1", "MISSING") in actuals and ("9.9", "DEVIATES") in actuals
    assert next(f for f in scored.failures if f["clause_id"] == "9.9")["expected"] == "UNLABELLED"


def test_citation_and_consistency():
    assert citation_correctness([(1, 1), (1, 2), (3, None), (2, 2)]) == 0.5
    assert citation_correctness([]) is None
    runs = [{("1", "a"): "COMPLIES", ("2", "a"): "DEVIATES"},
            {("1", "a"): "COMPLIES", ("2", "a"): "NEEDS_REVIEW"},
            {("1", "a"): "COMPLIES", ("2", "a"): "DEVIATES"}]
    assert consistency(runs) == 0.5
    assert consistency(runs[:1]) is None


def test_score_qa_refusal_and_citations():
    refusal = "Not found in this spec."
    results = [
        (QALabel("max motor?", "5.1"), "110 kW [5.1, p2]", ["5.1"]),
        (QALabel("sleeve?", "4.2"), "something [3.3, p1]", ["3.3"]),
        (QALabel("paint?", "NOT_FOUND"), refusal, []),
        (QALabel("warranty?", "not_found"), "Two years.", []),
    ]
    scored = score_qa(results, refusal)
    assert scored.refusal == 0.5 and scored.accuracy == 0.5
    assert len(scored.failures) == 2


def test_append_result_writes_header_once(tmp_path):
    path = tmp_path / "results.csv"
    append_result({"version": "v1", "extraction_recall": 0.9}, path)
    append_result({"version": "v2"}, path)
    rows = list(csv.DictReader(path.open()))
    assert [r["version"] for r in rows] == ["v1", "v2"]
    assert rows[0]["extraction_recall"] == "0.9000"
