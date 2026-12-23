"""Smoke tests for the Streamlit UI using Streamlit's AppTest (no browser, no API)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.pipeline import run_pipeline
from tests.fakes import FakeLLM
from tests.test_pipeline import SHEET, SPEC, o, r

APP = str(Path(__file__).parents[1] / "app.py")


def test_empty_app_renders_with_run_disabled():
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "Spec Compliance Checker"
    assert at.button[0].disabled


def test_results_render_with_text_labels(make_pdf, tmp_path):
    llm = FakeLLM([
        {"requirements": [r("4.2", "Shaft sleeve", "==", "316 stainless steel", None,
                            "Shaft sleeve shall be 316 stainless steel.")]},
        {"requirements": [r("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW.")]},
        {"offers": [o("4.2#1", "304 SS", None, "Shaft sleeve 304 SS"),
                    o("5.1#1", "150", "HP", "Motor 150 HP")]},
    ])
    result = run_pipeline(llm, make_pdf("spec_x.pdf", [SPEC]), [make_pdf("Vendor_A.pdf", [SHEET])],
                          runs_dir=tmp_path / "runs")
    at = AppTest.from_file(APP)
    at.session_state["result"] = result
    at.session_state["result_key"] = hashlib.sha256().hexdigest()  # key for "no uploads"
    at.run(timeout=30)
    assert not at.exception
    assert [s.value for s in at.subheader] == ["Extracted requirements", "Compliance matrix", "Ask about the spec"]
    labels = [e.label for e in at.expander]
    assert any(label.startswith("Clause 5.1") and "Vendor A: DEVIATES" in label for label in labels)
    matrix = at.dataframe[1].value
    assert list(matrix["Vendor A"]) == ["DEVIATES", "DEVIATES"]
