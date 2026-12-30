"""End-to-end pipeline run on generated PDFs with a scripted LLM."""

from __future__ import annotations

import csv
import io
import json

from src.pipeline import matrix_csv, run_pipeline
from tests.fakes import FakeLLM

SPEC = """SECTION 4 - MATERIALS
4.2  Shaft sleeve shall be 316 stainless steel.
SECTION 5 - MOTOR
5.1  Motor rating shall not exceed 110 kW.
5.2  Enclosure: TEFC, minimum IP55.
"""
SHEET = "VENDOR A\nShaft sleeve ........ 304 SS\nMotor ............... 150 HP, TEFC, IP56\n"


def r(clause, param, op, value, unit, quote):
    return {"clause_id": clause, "parameter": param, "operator": op, "value": value,
            "unit": unit, "source_quote": quote, "confidence": "high"}


def o(rid, value, unit, quote):
    return {"req_id": rid, "offered_value": value, "offered_unit": unit,
            "evidence_quote": quote, "page": 1, "confidence": "high"}


def test_full_run(make_pdf, tmp_path):
    spec = make_pdf("spec_P-3101.pdf", [SPEC])
    sheet = make_pdf("Vendor_A.pdf", [SHEET])
    llm = FakeLLM([
        {"requirements": [r("4.2", "Shaft sleeve", "==", "316 stainless steel", None,
                            "Shaft sleeve shall be 316 stainless steel.")]},
        {"requirements": [r("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW."),
                          r("5.2", "Enclosure", "==", "TEFC", None, "Enclosure: TEFC"),
                          r("5.2", "IP rating", ">=", "IP55", None, "minimum IP55")]},
        {"offers": [o("4.2#1", "304 SS", None, "Shaft sleeve 304 SS"),
                    o("5.1#1", "150", "HP", "Motor 150 HP"),
                    o("5.2#1", "TEFC", None, "150 HP, TEFC, IP56"),
                    o("5.2#2", "IP56", None, "150 HP, TEFC, IP56")]},
    ])
    runs = tmp_path / "runs"
    result = run_pipeline(llm, spec, [sheet], runs_dir=runs)
    assert len(llm.prompts) == 3
    statuses = {(cv.clause_id, cv.vendor): cv.status for cv in result.clause_verdicts}
    assert statuses == {("4.2", "Vendor A"): "DEVIATES", ("5.1", "Vendor A"): "DEVIATES",
                        ("5.2", "Vendor A"): "COMPLIES"}
    assert result.usage.calls == 3 and len(result.spec_hash) == 64

    record = json.loads(next(runs.glob("run_*.json")).read_text(encoding="utf-8"))
    assert record["model"] == "fake-model"
    assert record["inputs"]["datasheets"][0]["vendor"] == "Vendor A"
    assert len(record["verdicts"]) == 4 and record["usage"]["calls"] == 3
    assert record["prompt_versions"]["check"].startswith("check-")

    rows = list(csv.DictReader(io.StringIO(matrix_csv(result))))
    assert len(rows) == 4
    ip_row = next(r for r in rows if r["req_id"] == "5.2#2")
    assert ip_row["status"] == "COMPLIES" and ip_row["clause_status"] == "COMPLIES"
    assert next(r for r in rows if r["req_id"] == "5.1#1")["reason"].startswith("150 HP = 111.9 kW")
