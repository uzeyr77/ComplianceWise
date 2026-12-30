"""Equivalent wording, near matches and measurement conditions.

The dangerous direction is a false COMPLIES, so most cases here check what must NOT match."""

from __future__ import annotations

import pytest

from src.check import decide_verdict
from src.models import Offer, Page, Requirement
from src.units import strip_unit


def decide(op, value, offered, unit=None, off_unit=None, condition=None, off_condition=None, parameter="p"):
    req = Requirement(req_id="1#1", clause_id="1", parameter=parameter, operator=op, value=value, unit=unit,
                      page=1, source_quote="q", condition=condition)
    offer = Offer(req_id="1#1", clause_id="1", vendor="V", offered_value=offered, offered_unit=off_unit,
                  evidence_quote="quoted text", page=1, confidence="high", condition=off_condition)
    return decide_verdict(req, offer, [Page(page=1, text="quoted text")])


@pytest.mark.parametrize("required, offered, expected", [
    ("at 1 m from the equipment surface", "@ 1 m", "COMPLIES"),
    ("at 1 m", "at 1000 mm", "COMPLIES"),
    ("at 1 m", "at 3 m", "NEEDS_REVIEW"),
    ("at 1 m", None, "NEEDS_REVIEW"),  # a sound level without a distance
    ("at 40 °C", None, "COMPLIES"),  # noted in the reason only
    ("at 40 °C", "at 20 °C", "NEEDS_REVIEW"),
    (None, "at 3 m", "COMPLIES"),
])
def test_conditions(required, offered, expected):
    verdict = decide("<=", 85, "83", "dBA", "dBA", required, offered)
    assert verdict.status == expected, verdict.reason


def test_missing_condition_is_named_in_the_reason():
    assert "does not state the condition 'at 40 °C'" in decide(">=", 1000, "10", "kPa(g)", "bar", "at 40 °C").reason


CR = ["high-chrome white iron (min 27% Cr)", "natural rubber"]


@pytest.mark.parametrize("options, offered, expected", [
    (CR, "Natural rubber", "COMPLIES"),
    (["natural rubber lined"], "natural rubber", "COMPLIES"),
    (CR, "High-chrome white iron (25% Cr)", "DEVIATES"),
    (CR, "High-chrome white iron (28% Cr)", "COMPLIES"),
    (CR, "High-chrome white iron (25-28% Cr)", "NEEDS_REVIEW"),
    (CR, "High-chrome white iron (28% Ni)", "NEEDS_REVIEW"),
    (CR, "High-chrome white iron", "NEEDS_REVIEW"),
    (CR, "Hi-chrome alloy, grade X1", "NEEDS_REVIEW"),
    (CR, "Ductile iron", "DEVIATES"),
    (["high-chrome white iron with a minimum chromium content of 27%"], "High-chrome white iron (25% Cr)", "DEVIATES"),
    (["high-chrome white iron", "natural rubber"], "High-chrome white iron (25% Cr)", "NEEDS_REVIEW"),
    (["316 SS", "duplex"], "316 SS / 410 SS", "NEEDS_REVIEW"),  # a mixed offer is not a match
])
def test_options(options, offered, expected):
    assert decide("one_of", options, offered).status == expected


@pytest.mark.parametrize("op, required, offered, expected", [
    ("one_of", ["CSA", "cUL"], "cULus", "COMPLIES"),
    ("one_of", ["CSA", "cUL"], "CSA C/US, CE, ATEX", "COMPLIES"),
    ("one_of", ["CSA", "cUL"], "UL, CE", "DEVIATES"),  # UL alone is the US listing
    ("one_of", ["CSA", "cUL"], "CSA pending", "NEEDS_REVIEW"),
    ("one_of", ["CSA", "cUL"], "Not CSA certified", "NEEDS_REVIEW"),
    ("includes", ["CSA"], "CSA C/US, CE", "COMPLIES"),
    ("includes", ["CSA", "cUL"], "cULus", "DEVIATES"),
    ("includes", ["cUL"], "UL, CE", "DEVIATES"),
])
def test_certifications(op, required, offered, expected):
    assert decide(op, required, offered).status == expected


@pytest.mark.parametrize("required, offered, expected", [
    ("Type 316 stainless steel", "316 SS", "COMPLIES"),
    ("Type 316 stainless steel", "316L stainless steel", "NEEDS_REVIEW"),
    ("Type 316 stainless steel", "304 SS", "DEVIATES"),
    ("Type 316 stainless steel", "Type 304 stainless steel", "DEVIATES"),
    ("316 SS", "stainless steel", "NEEDS_REVIEW"),
    ("TEFC", "TENV", "DEVIATES"),
    ("ANSI/HI 14.6", "HI 14.6", "NEEDS_REVIEW"),
    ("heavy-duty slurry mechanical seal", "Cartridge mechanical seal", "NEEDS_REVIEW"),
    ("heavy-duty slurry mechanical seal", "Gland packing, water flushed", "DEVIATES"),
    ("heavy-duty slurry mechanical seal", "Expeller (dynamic) seal with gland packing backup", "DEVIATES"),
])
def test_near_matches(required, offered, expected):
    assert decide("==", required, offered).status == expected


@pytest.mark.parametrize("value, unit, offered, off_unit, expected", [
    ("3-phase", None, "3", "ph", "COMPLIES"),
    ("3-phase", None, "3 ph", None, "COMPLIES"),
    (3, "phase", "3 ph", None, "COMPLIES"),
    (3, None, "3", None, "COMPLIES"),
    ("3-phase", None, "1", "ph", "DEVIATES"),
    ("3-phase", None, "single phase", None, "DEVIATES"),
    ("3-phase", None, "AC", None, "NEEDS_REVIEW"),
])
def test_phases(value, unit, offered, off_unit, expected):
    assert decide("==", value, offered, unit, off_unit, parameter="Number of phases").status == expected


def test_gauge_and_absolute_pressure():
    assert decide(">=", 1000, "150", "kPa(g)", "psig").status == "COMPLIES"
    assert decide(">=", 1000, "0.9", "kPa(g)", "MPa").status == "DEVIATES"
    assert decide(">=", 1000, "12", "kPa(g)", "bar(a)").status == "NEEDS_REVIEW"


def test_unit_repeated_in_value_is_removed():
    assert strip_unit("10 bar", "bar") == "10"
    assert strip_unit("316 SS", None) == "316 SS"
    assert strip_unit("TEFC", "C") == "TEFC"
