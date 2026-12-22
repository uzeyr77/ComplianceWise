"""Tests for the shared scoring functions."""

from __future__ import annotations

import csv

import pytest

from eval.score import (
    VerdictLabel, append_result, extraction_recall, load_verdict_labels, missed_clauses,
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


def test_append_result_writes_header_once(tmp_path):
    path = tmp_path / "results.csv"
    append_result({"version": "v1", "extraction_recall": 0.9}, path)
    append_result({"version": "v2"}, path)
    rows = list(csv.DictReader(path.open()))
    assert [r["version"] for r in rows] == ["v1", "v2"]
    assert rows[0]["extraction_recall"] == "0.9000"
