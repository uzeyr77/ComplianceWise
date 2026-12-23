"""Unit parsing, text normalisation and the comparison behind every verdict (FR3.2).

Numbers are converted with pint before comparison. Text is normalised with a small
alias table (D14) and compared exactly, never by similarity. IP ratings are compared
digit by digit (D16). ``compare`` returns ``passed=None`` whenever it cannot decide.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pint

from src.models import Offer, Requirement

UREG = pint.UnitRegistry()
REL_TOL = 1e-6  # D17: forgive floating-point noise only

UNIT_ALIASES = {
    "m3/h": "meter**3/hour", "m³/h": "meter**3/hour", "m3/hr": "meter**3/hour",
    "m^3/h": "meter**3/hour", "l/s": "liter/second", "usgpm": "gallon/minute", "gpm": "gallon/minute",
    "t/h": "tonne/hour", "tph": "tonne/hour",
    "hp": "horsepower", "kw": "kilowatt", "w": "watt", "mw": "megawatt",
    "v": "volt", "kv": "kilovolt", "a": "ampere", "hz": "hertz",
    "rpm": "revolution/minute", "r/min": "revolution/minute", "min-1": "revolution/minute",
    "%": "percent", "bar": "bar", "barg": "bar", "kpa": "kilopascal", "mpa": "megapascal",
    "psi": "psi", "m": "meter", "mm": "millimeter", "ft": "foot", "in": "inch",
    "°c": "degC", "degc": "degC", "°f": "degF", "kg": "kilogram", "t": "tonne",
    "db(a)": "dimensionless", "dba": "dimensionless",
}

# Longest phrases first; applied on word boundaries after lower-casing.
TEXT_ALIASES = [
    ("totally enclosed fan cooled", "tefc"),
    ("totally enclosed non ventilated", "tenv"),
    ("canadian standards association", "csa"),
    ("stainless steel", "ss"),
    ("stainless", "ss"),
]

IP_RE = re.compile(r"^\s*IP\s*([0-6X])([0-9X])\s*$", re.IGNORECASE)
SPLIT_RE = re.compile(r"\s*(?:,|/|;|&|\band\b)\s*", re.IGNORECASE)


class UnknownUnit(ValueError):
    """A unit string pint cannot parse."""


@dataclass(frozen=True)
class Comparison:
    passed: bool | None  # None: cannot decide, route to NEEDS_REVIEW
    reason: str


# ---------- parsing ----------

def parse_unit(unit: str | None) -> pint.Unit | None:
    """Parse a unit string; None for no unit. Tries the alias table, pint, then the first word."""
    if unit is None or not unit.strip():
        return None
    for candidate in (unit.strip(), unit.strip().split()[0]):
        key = candidate.lower()
        try:
            return UREG.parse_units(UNIT_ALIASES.get(key, candidate))
        except (pint.errors.UndefinedUnitError, pint.errors.DefinitionSyntaxError,
                AttributeError, TypeError, ValueError, AssertionError):
            continue
    raise UnknownUnit(unit)


def to_number(value: float | str | list[str] | None) -> float | None:
    """A float from a number or a numeric string ('1,200' -> 1200.0); None otherwise."""
    if isinstance(value, bool) or value is None or isinstance(value, list):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value.strip().replace(",", ""))
    except ValueError:
        return None


def normalise_text(text: str) -> str:
    """Lower-case, unify punctuation and apply the alias table (D14)."""
    text = text.lower().replace("–", "-").replace("—", "-")
    text = re.sub(r"[-_]", " ", text)
    text = re.sub(r"[^\w\s./%]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for phrase, alias in TEXT_ALIASES:
        text = re.sub(rf"\b{re.escape(phrase)}\b", alias, text)
    return re.sub(r"\s+", " ", text).strip()


def split_items(text: str) -> list[str]:
    """Split 'UL, CE and CSA' into normalised items (D15)."""
    return [normalise_text(item) for item in SPLIT_RE.split(text) if normalise_text(item)]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


# ---------- comparisons ----------

def _relation(a: float, b: float) -> str:
    if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12):
        return "="
    return ">" if a > b else "<"


def compare_numeric(op: str, req: Requirement, offer: Offer) -> Comparison:
    """Compare with unit conversion for >=, <= and numeric ==."""
    required, offered = to_number(req.value), to_number(offer.offered_value)
    if required is None or offered is None:
        return Comparison(None, f"cannot read a number from offered value {offer.offered_value!r}")
    try:
        req_unit, off_unit = parse_unit(req.unit), parse_unit(offer.offered_unit)
    except UnknownUnit as exc:
        return Comparison(None, f"unknown unit {exc}")
    if (req_unit is None) != (off_unit is None):
        return Comparison(None, f"unit missing: required {req.unit!r}, offered {offer.offered_unit!r}")
    lhs = f"{_fmt(offered)} {offer.offered_unit or ''}".strip()
    value = offered
    if req_unit is not None:
        try:
            value = UREG.Quantity(offered, off_unit).to(req_unit).magnitude
        except pint.errors.DimensionalityError:
            return Comparison(None, f"{offer.offered_unit} cannot be compared with {req.unit}")
        if off_unit != req_unit:
            lhs = f"{lhs} = {_fmt(value)} {req.unit}"
    rel = _relation(value, required)
    passed = {">=": rel in (">", "="), "<=": rel in ("<", "="), "==": rel == "="}[op]
    rhs = f"{_fmt(required)} {req.unit or ''}".strip()
    return Comparison(passed, f"{lhs} {rel} {rhs} (required {op} {rhs})")


def compare_ip(op: str, required: str, offered: str) -> Comparison:
    """IP ratings: each digit compared separately (D16). X in the spec means 'any'."""
    req_m, off_m = IP_RE.match(required), IP_RE.match(str(offered))
    if not req_m or not off_m or op not in (">=", "=="):
        return Comparison(None, f"cannot compare IP rating {offered!r} with {required!r}")
    for r, o in zip(req_m.groups(), off_m.groups()):
        if r.upper() == "X":
            continue
        if o.upper() == "X":
            return Comparison(None, f"{offered} does not rate a digit that {required} requires")
        if (int(o) < int(r)) if op == ">=" else (int(o) != int(r)):
            return Comparison(False, f"{offered.upper()} does not meet {required.upper()} (each digit checked)")
    return Comparison(True, f"{offered.upper()} meets {required.upper()} (each digit checked)")


def compare_text(req: Requirement, offer: Offer) -> Comparison:
    """==, one_of and includes on normalised strings, exact match only."""
    offered = str(offer.offered_value)
    if req.operator == "includes":
        required = req.value if isinstance(req.value, list) else [str(req.value)]
        have = set(split_items(offered))
        missing = [item for item in required if normalise_text(item) not in have]
        if missing:
            return Comparison(False, f"{', '.join(missing)} not in offered [{offered}]")
        return Comparison(True, f"offered [{offered}] includes {', '.join(required)}")
    allowed = req.value if isinstance(req.value, list) else [str(req.value)]
    if normalise_text(offered) in {normalise_text(a) for a in allowed}:
        return Comparison(True, f"'{offered}' matches {' / '.join(allowed)}")
    return Comparison(False, f"'{offered}' does not match {' / '.join(allowed)}")


def compare(req: Requirement, offer: Offer) -> Comparison:
    """Decide whether the offer meets the requirement; passed=None when it cannot be decided."""
    if req.operator == "text":
        return Comparison(None, "text requirement: engineer to judge")
    if isinstance(req.value, str) and IP_RE.match(req.value):
        return compare_ip(req.operator, req.value, str(offer.offered_value))
    if req.operator in (">=", "<="):
        return compare_numeric(req.operator, req, offer)
    if req.operator == "==" and to_number(req.value) is not None:
        return compare_numeric("==", req, offer)
    return compare_text(req, offer)
