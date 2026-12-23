"""Tests for unit conversion, normalisation and comparisons (M3)."""

from __future__ import annotations

import pytest

from src.models import Offer, Requirement
from src.units import UnknownUnit, compare, normalise_text, parse_unit, split_items, to_number


def req(op, value, unit=None, rid="1#1"):
    return Requirement(req_id=rid, clause_id="1", parameter="p", operator=op, value=value,
                       unit=unit, page=1, source_quote="q")


def offer(value, unit=None):
    return Offer(req_id="1#1", clause_id="1", vendor="V", offered_value=value, offered_unit=unit,
                 evidence_quote="q", page=1, confidence="high")


def test_hp_to_kw_deviates_with_reason():
    result = compare(req("<=", 110, "kW"), offer("150", "HP"))
    assert result.passed is False
    assert result.reason == "150 HP = 111.9 kW > 110 kW (required <= 110 kW)"


def test_numeric_directions():
    assert compare(req("<=", 900, "rpm"), offer("850", "rpm")).passed is True
    assert compare(req("<=", 900, "rpm"), offer("950", "rpm")).passed is False
    assert compare(req(">=", 70, "%"), offer("72", "%")).passed is True
    assert compare(req(">=", 70, "%"), offer("68", "%")).passed is False
    assert compare(req("<=", 110, "kW"), offer(110.0, "kW")).passed is True  # boundary


def test_flow_units_convert():
    assert compare(req(">=", 450, "m3/h"), offer("125", "l/s")).passed is True  # 450 m3/h
    assert compare(req(">=", 450, "m3/h"), offer("124", "l/s")).passed is False


def test_numeric_equality_tolerates_float_noise_only():
    assert compare(req("==", 600, "V"), offer("0.6", "kV")).passed is True
    assert compare(req("==", 600, "V"), offer("601", "V")).passed is False


def test_unknown_or_missing_unit_cannot_be_decided():
    assert compare(req("<=", 110, "kW"), offer("150", "furlongs")).passed is None
    assert compare(req("<=", 110, "kW"), offer("150")).passed is None
    assert compare(req("<=", 110, "kW"), offer("150", "rpm")).passed is None
    assert compare(req("<=", 110, "kW"), offer("about 150", "kW")).passed is None


def test_unit_parsing():
    assert parse_unit(None) is None
    assert str(parse_unit("m TDH")) == "meter"
    with pytest.raises(UnknownUnit):
        parse_unit("zorks")
    assert to_number("1,200") == 1200.0 and to_number("n/a") is None


def test_ip_rating_digit_by_digit():
    assert compare(req(">=", "IP55"), offer("IP56")).passed is True
    assert compare(req(">=", "IP55"), offer("IP54")).passed is False
    assert compare(req(">=", "IP56"), offer("IP65")).passed is False  # 65 > 56 numerically
    assert compare(req(">=", "IP55"), offer("IP65")).passed is True
    assert compare(req(">=", "IP55"), offer("IPX5")).passed is None
    assert compare(req(">=", "IP55"), offer("weatherproof")).passed is None


def test_string_equality_uses_aliases_and_never_similarity():
    assert compare(req("==", "316 stainless steel"), offer("316 SS")).passed is True
    assert compare(req("==", "316 stainless steel"), offer("304 SS")).passed is False
    assert compare(req("==", "TEFC"), offer("Totally enclosed fan-cooled")).passed is True
    assert compare(req("==", "TEFC"), offer("TENV")).passed is False


def test_one_of_and_includes():
    assert compare(req("one_of", ["316 SS", "duplex"]), offer("Duplex")).passed is True
    assert compare(req("one_of", ["316 SS", "duplex"]), offer("304 SS")).passed is False
    result = compare(req("includes", ["CSA"]), offer("UL, CE"))
    assert result.passed is False and result.reason == "CSA not in offered [UL, CE]"
    assert compare(req("includes", ["CSA"]), offer("UL, CSA and CE")).passed is True
    assert compare(req("includes", ["CSA", "UL"]), offer("CSA / UL")).passed is True


def test_text_operator_is_undecided():
    assert compare(req("text", "450 m3/h at 32 m TDH"), offer("480 m3/h @ 33 m")).passed is None


def test_normalise_and_split():
    assert normalise_text("  High-Chrome  White Iron ") == "high chrome white iron"
    assert split_items("UL, CE; CSA & ATEX") == ["ul", "ce", "csa", "atex"]
