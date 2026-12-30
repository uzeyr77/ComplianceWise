"""Tests for per-feature eval scoring, the history file, the report and the whole eval command."""

from __future__ import annotations

import csv
import zlib

import numpy as np

import eval.run_eval as run_eval
from eval.feature_score import (
    OfferLabel, RequirementLabel, low_confidence_recall, match_requirements, offer_cases, pass_rate,
    requirement_cases, units_equal, values_equal,
)
from eval.report import append_history, build_report
from src.models import Offer, Requirement, Verdict
from src.retrieve import tokenize
from tests.fakes import FakeLLM
from tests.test_pipeline import SHEET, SPEC, o, r


def req(rid, op, value, unit=None, page=2, confidence="high"):
    return Requirement(req_id=rid, clause_id=rid.split("#")[0], parameter="p", operator=op, value=value,
                       unit=unit, page=page, source_quote="q", confidence=confidence)


def rlabel(key, clause, op, value, unit="", page=2, confidence="high"):
    return RequirementLabel(key, clause, page, op, value, unit, confidence, "")


def test_values_and_units_compare_like_an_engineer_would():
    assert values_equal("110", 110.0) and values_equal("IP55", "ip55")
    assert values_equal("UL|CE", "UL, CE") and values_equal("CSA", ["CSA"])
    assert not values_equal("304 SS", "316 SS") and not values_equal("110", None)
    assert units_equal("m3/h", "m³/h") and units_equal("", None) and not units_equal("kW", "")


def test_requirements_match_by_value_then_by_order():
    extracted = [req("5.2#1", ">=", "IP55"), req("5.2#2", "==", "TEFC"), req("5.1#1", "<=", 120.0, "kW")]
    labels = [rlabel("5.2-enclosure", "5.2", "==", "TEFC"), rlabel("5.2-ip", "5.2", ">=", "IP55"),
              rlabel("5.1-motor", "5.1", "<=", "110", "kW"), rlabel("5.3-cert", "5.3", "includes", "CSA")]
    matched = match_requirements(labels, extracted)
    assert matched["5.2-enclosure"].req_id == "5.2#2" and matched["5.2-ip"].req_id == "5.2#1"
    assert matched["5.1-motor"].req_id == "5.1#1"  # paired by order although the value differs
    assert matched["5.3-cert"] is None
    cases = {c.case: c for c in requirement_cases(labels, matched)}
    assert cases["5.2-ip"].passed and cases["5.2-enclosure"].passed
    assert not cases["5.1-motor"].passed and "120" in cases["5.1-motor"].actual
    assert cases["5.3-cert"].actual == "MISSING"
    assert pass_rate(list(cases.values())) == 0.5


def test_requirement_page_unit_and_confidence_must_all_match():
    labels = [rlabel("a", "5.1", "<=", "110", "kW", page=2, confidence="low")]
    for wrong in (req("5.1#1", "<=", 110.0, "kW", page=3, confidence="low"),
                  req("5.1#1", "<=", 110.0, "MW", page=2, confidence="low"),
                  req("5.1#1", "<=", 110.0, "kW", page=2, confidence="high")):
        assert not requirement_cases(labels, match_requirements(labels, [wrong]))[0].passed
    right = req("5.1#1", "<=", 110.0, "kW", page=2, confidence="low")
    cases = requirement_cases(labels, match_requirements(labels, [right]))
    assert cases[0].passed and low_confidence_recall(cases) == 1.0


def verdict(rid, value, unit=None, stated_page=1, found_page=1, confidence="high"):
    offer = Offer(req_id=rid, clause_id=rid.split("#")[0], vendor="Vendor A", offered_value=value,
                  offered_unit=unit, evidence_quote="q" if value else None, page=stated_page,
                  confidence=confidence)
    return Verdict(req_id=rid, clause_id=offer.clause_id, vendor="Vendor A", status="DEVIATES",
                   reason="", offer=offer, evidence_page=found_page if value else None)


def test_offer_cases_value_unit_page_confidence_and_not_stated():
    extracted = [req("5.1#1", "<=", 110.0, "kW"), req("5.3#1", "includes", ["CSA"]), req("3.2#1", ">=", 70.0, "%")]
    labels = [rlabel("motor", "5.1", "<=", "110", "kW"), rlabel("cert", "5.3", "includes", "CSA"),
              rlabel("eff", "3.2", ">=", "70", "%")]
    matched = match_requirements(labels, extracted)
    verdicts = [verdict("5.1#1", "150", "HP", stated_page=1, found_page=2), verdict("5.3#1", None),
                verdict("3.2#1", "72", None, confidence="low")]
    offer_labels = [OfferLabel("motor", "vendor a", "150", "hp", 2, "high", ""),
                    OfferLabel("cert", "Vendor A", "NOT_STATED", "", None, "high", ""),
                    OfferLabel("eff", "Vendor A", "72", "", 1, "low", ""),
                    OfferLabel("eff", "Vendor B", "70", "%", 1, "high", "")]
    cases = offer_cases(offer_labels, matched, verdicts)
    assert [c.passed for c in cases] == [True, True, True, False]
    assert cases[3].actual == "MISSING"  # no Vendor B datasheet in this run
    assert low_confidence_recall(cases) == 1.0


def test_report_shows_rates_failures_and_changes(tmp_path):
    from eval.feature_score import CaseResult
    path = tmp_path / "history.csv"
    run1 = {"timestamp": "2026-12-28T10:00:00", "version": "v1", "system": "pipeline"}
    run2 = {"timestamp": "2026-12-29T10:00:00", "version": "v2", "system": "pipeline"}
    append_history([CaseResult("verdict", "5.1 @ A", "DEVIATES", "COMPLIES", False),
                    CaseResult("qa", "paint?", "refusal", "refusal", True)], run1, path)
    append_history([CaseResult("verdict", "5.1 @ A", "DEVIATES", "DEVIATES", True),
                    CaseResult("qa", "paint?", "refusal", "Epoxy.", False)], run2, path)
    history = list(csv.DictReader(path.open(encoding="utf-8")))
    report = build_report([{"timestamp": "t", "version": "v2", "false_complies": "0"}], history)
    assert "| 2026-12-29T10:00:00 | v2 | pipeline | — | — | 1/1 (100%) | 0/1 (0%) |" in report
    assert "| qa | paint? | refusal | Epoxy. |" in report
    assert "| verdict | 5.1 @ A | fixed | COMPLIES | DEVIATES |" in report
    assert "| qa | paint? | BROKE | refusal | Epoxy. |" in report


def bow(texts):
    out = np.zeros((len(texts), 32), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in tokenize(text):
            out[i, zlib.crc32(token.encode()) % 32] += 1
    return out


LABEL_FILES = {
    "verdicts.csv": "clause_id,vendor,expected_verdict,notes\n4.2,Vendor A,DEVIATES,\n"
                    "5.1,Vendor A,DEVIATES,\n5.2,Vendor A,COMPLIES,\n",
    "requirements.csv": "req_key,clause_id,page,operator,value,unit,expected_confidence,notes\n"
                        "4.2-sleeve,4.2,1,==,316 stainless steel,,high,\n5.1-motor,5.1,1,<=,110,kW,high,\n"
                        "5.2-enclosure,5.2,1,==,TEFC,,high,\n5.2-ip,5.2,1,>=,IP55,,high,\n",
    "offers.csv": "req_key,vendor,value,unit,page,expected_confidence,notes\n"
                  "5.1-motor,Vendor A,150,HP,1,high,\n5.2-ip,Vendor A,IP56,,1,high,\n",
    "qa.csv": "question,expected_clause\nWhat is the maximum motor rating?,5.1\nWhat paint is required?,NOT_FOUND\n",
}


def test_whole_eval_command_with_fake_model(make_pdf, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    make_pdf("data/spec_P-3101.pdf", [SPEC])
    make_pdf("data/Vendor_A.pdf", [SHEET])
    labels = tmp_path / "labels"
    labels.mkdir()
    for name, text in LABEL_FILES.items():
        (labels / name).write_text(text, encoding="utf-8")
    fake = FakeLLM([
        {"requirements": [r("4.2", "Shaft sleeve", "==", "316 stainless steel", None,
                            "Shaft sleeve shall be 316 stainless steel.")]},
        {"requirements": [r("5.1", "Motor rating", "<=", 110, "kW", "Motor rating shall not exceed 110 kW."),
                          r("5.2", "Enclosure", "==", "TEFC", None, "Enclosure: TEFC"),
                          r("5.2", "IP rating", ">=", "IP55", None, "minimum IP55")]},
        {"offers": [o("4.2#1", "304 SS", None, "Shaft sleeve 304 SS"), o("5.1#1", "150", "HP", "Motor 150 HP"),
                    o("5.2#1", "TEFC", None, "150 HP, TEFC, IP56"), o("5.2#2", "IP56", None, "150 HP, TEFC, IP56")]},
        {"found": True, "answer": "Not more than 110 kW [5.1, p1].", "citations": [{"clause_id": "5.1", "page": 1}]},
        {"found": False, "answer": "Not found in this spec.", "citations": []},
    ], embed_fn=bow)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_eval.LLM, "from_env", classmethod(lambda cls: fake))
    monkeypatch.setattr(run_eval, "LABELS_DIR", labels)
    monkeypatch.setattr(run_eval, "EVAL_DIR", out)
    run_eval.main(["--version", "t1", "--data", str(data)])

    row = list(csv.DictReader((out / "results.csv").open(encoding="utf-8")))[0]
    assert row["false_complies"] == "0" and row["verdict_accuracy"] == "1.0000"
    assert row["requirement_accuracy"] == "1.0000" and row["offer_accuracy"] == "1.0000"
    assert row["qa_accuracy"] == "1.0000" and row["qa_refusal"] == "1.0000"
    history = list(csv.DictReader((out / "history.csv").open(encoding="utf-8")))
    assert {h["feature"] for h in history} == {"requirement", "offer", "verdict", "qa"}
    assert len(history) == 4 + 2 + 3 + 2 and all(h["passed"] == "yes" for h in history)
    failures = list(csv.reader((out / "failures_t1.csv").open(encoding="utf-8")))
    assert failures == [["feature", "case", "expected", "actual"]]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| t1 | pipeline | 4/4 (100%) | 2/2 (100%) | 3/3 (100%) | 2/2 (100%) |" in report


def test_label_templates_load_with_the_real_scorer():
    from pathlib import Path

    from eval.feature_score import load_offer_labels, load_requirement_labels
    from eval.score import load_qa_labels, load_verdict_labels

    folder = Path(__file__).parents[1] / "eval" / "label_templates"
    reqs = load_requirement_labels(folder / "requirements.csv")
    offers = load_offer_labels(folder / "offers.csv")
    assert {o.req_key for o in offers} <= {r.req_key for r in reqs}
    assert load_verdict_labels(folder / "verdicts.csv") and load_qa_labels(folder / "qa.csv")
    assert any(r.expected_confidence == "low" for r in reqs)
    assert any(o.value == "NOT_STATED" for o in offers)


def test_document_sets_use_separate_folders(tmp_path, monkeypatch):
    from eval import run_eval
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path)
    data, labels, out = run_eval.set_dirs("set2")
    assert (data.name, labels.name, out) == ("set2", "set2", tmp_path / "set2")
    assert run_eval.set_dirs(None)[2] == tmp_path
