"""Unit parsing, text normalisation and the comparison behind every verdict (FR3.2).

Numbers are converted with pint before comparison. Text is normalised with a small
alias table (D14) and compared exactly, never by similarity. A near match (316L for 316) is
undecided, so it goes to an engineer; only listed equivalents ever count as a match. IP ratings are compared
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
        req_unit, off_unit = parse_unit(_no_gauge(req.unit)), parse_unit(_no_gauge(offer.offered_unit))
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


def strip_unit(value: str | None, unit: str | None) -> str | None:
    """'10 bar' with unit 'bar' -> '10': the model sometimes repeats the unit in the value."""
    if value and unit and value.strip().lower().endswith(unit.strip().lower()):
        number = value.strip()[:-len(unit.strip())].strip()
        if to_number(number) is not None:
            return number
    return value


def _no_gauge(unit: str | None) -> str | None:
    """Drop a gauge marker from a pressure unit: 'kPa(g)', 'psig' -> 'kPa', 'psi'. Absolute stays."""
    return re.sub(r"^\s*(kpa|mpa|bar|psi)\s*(?:\(g\)|g)\s*$", r"\1", unit, flags=re.IGNORECASE) if unit else unit


# ---------- measurement conditions ----------

QUANTITY_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(°\s?[CF]|%|[A-Za-z][\w/()]*)")


def _quantities(text: str) -> list[pint.Quantity]:
    found = []
    for number, unit in QUANTITY_RE.findall(text):
        try:
            found.append(UREG.Quantity(to_number(number), parse_unit(unit.replace(" ", ""))))
        except UnknownUnit:
            continue
    return found


def check_condition(required: str | None, offered: str | None) -> Comparison:
    """Is the offered value stated at the required condition? passed=None sends it to review.

    A different condition is always reviewed. A missing one is reviewed for a distance, because a
    sound level means nothing without it; otherwise it is only noted in the reason."""
    if not required:
        return Comparison(True, "")
    if offered and normalise_text(required) == normalise_text(offered):
        return Comparison(True, "")
    needed, stated = _quantities(required), _quantities(offered or "")
    missing = Comparison(True, f"datasheet does not state the condition '{required}'")
    if not needed:
        return Comparison(None, f"stated '{offered}', required '{required}'") if offered else missing
    unstated = False
    for want in needed:
        same_kind = [q for q in stated if q.dimensionality == want.dimensionality]
        if not same_kind:
            if want.check("[length]"):
                return Comparison(None, missing.reason)
            unstated = True
        elif not all(math.isclose(q.to(want.units).magnitude, want.magnitude, rel_tol=REL_TOL) for q in same_kind):
            return Comparison(None, f"stated '{offered}' but the limit applies '{required}'")
    return missing if unstated else Comparison(True, "")


# ---------- text equivalents and near matches ----------

CERT_MARKS = {"csa", "cul", "ul", "ce", "atex", "iecex", "fm", "etl", "cetl"}
# Combined marks and the single marks they include. Listed one by one, never guessed.
CERT_EQUIVALENTS = [
    (re.compile(r"\bc?CSA[\s-]*(?:C\s*/\s*US|us)\b", re.IGNORECASE), "CSA"),
    (re.compile(r"\bc[\s-]?UL[\s-]?us\b", re.IGNORECASE), "cUL, UL"),
]
CERT_WORDS_RE = re.compile(r"\b(certified|listed|approved)\b", re.IGNORECASE)
ELEMENTS = {"chromium": "cr", "nickel": "ni", "molybdenum": "mo", "cr": "cr", "ni": "ni", "mo": "mo"}
LIMIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*([A-Za-z]+)?")
LIMIT_WORDS = {"min", "minimum", "max", "maximum", "with", "a", "of", "content", "at", "least", "not",
               "less", "more", "than"} | set(ELEMENTS)


def canonical(text: str) -> str:
    """Normalised text with wording that does not change the meaning removed."""
    text = normalise_text(text)
    text = re.sub(r"\bhi chrome\b", "high chrome", text)
    text = re.sub(r"\b(rubber|epdm|ptfe) (?:lined|lining)\b", r"\1", text)
    text = re.sub(r"\b(?:type|aisi) (?=\d{3}[a-z]{0,2}\b)", "", text)
    return text


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[\s/]+", canonical(text)) if t}


def near_match(required: str, offered: str) -> bool:
    """Close enough that an engineer should look; never enough to count as a match."""
    req, off = _tokens(required), _tokens(offered)
    if not req or not off:
        return False
    if any(re.fullmatch(r"\d{3}[a-z]{0,2}", r) and re.fullmatch(r"\d{3}[a-z]{0,2}", o) and r[:3] == o[:3]
           for r in req for o in off):
        return True  # 316 and 316L
    req_num, off_num = ({t for t in side if any(c.isdigit() for c in t)} for side in (req, off))
    if req_num and off_num and not req_num & off_num:
        return False  # different grades: 304 SS is not close to 316 SS
    return req <= off or off <= req or len(req & off) >= 2


def match_option(option: str, offered: str) -> bool | None:
    """True: same thing. False: something else, or its own limit is missed. None: engineer to judge."""
    if canonical(option) == canonical(offered):
        return True
    limits = LIMIT_RE.findall(option)
    if not limits:
        return None if near_match(option, offered) else False
    base = _tokens(LIMIT_RE.sub(" ", option)) - LIMIT_WORDS
    rest = _tokens(LIMIT_RE.sub(" ", offered)) - LIMIT_WORDS
    if not base <= rest:
        return None if near_match(" ".join(base), " ".join(rest)) else False
    found = LIMIT_RE.findall(offered)
    if len(limits) != 1 or len(found) != 1 or re.search(r"\d\s*(?:-|–|to)\s*\d", offered):
        return None
    (need, need_el), (have, have_el) = limits[0], found[0]
    elements = {ELEMENTS.get(e.lower(), e.lower()) for e in (need_el, have_el) if e and e.lower() not in LIMIT_WORDS - set(ELEMENTS)}
    words = set(normalise_text(option).split())
    at_most = bool(words & {"max", "maximum"}) or "not more than" in normalise_text(option)
    at_least = bool(words & {"min", "minimum"}) or "at least" in normalise_text(option) or "not less than" in normalise_text(option)
    if len(elements) > 1 or at_most == at_least:
        return None
    if not (float(have) <= float(need) if at_most else float(have) >= float(need)):
        return False
    return True if rest == base else None


def cert_items(text: str) -> list[str]:
    """Certification marks as items, with combined marks expanded: 'cULus' -> cul, ul."""
    for pattern, marks in CERT_EQUIVALENTS:
        text = pattern.sub(marks, text)
    return split_items(CERT_WORDS_RE.sub(" ", text))


def _phases(text: str) -> int | None:
    match = re.fullmatch(r"(1|3|single|three) ?(?:ph|phase|phases)", normalise_text(text))
    return {"1": 1, "single": 1, "3": 3, "three": 3}[match.group(1)] if match else None


def compare_phases(req: Requirement, offer: Offer) -> Comparison | None:
    """Phase count, however written ('3 ph' = '3-phase'). None if this is not a phase requirement."""
    if isinstance(req.value, list):
        return None
    def count(value: object, unit: str | None) -> int | None:
        number = to_number(value)
        text = f"{number:g}" if number is not None else str(value)
        if number is not None and not unit and "phase" in req.parameter.lower():
            unit = "phase"
        return _phases(f"{text} {unit or ''}")
    required = count(req.value, req.unit)
    if required is None or req.operator != "==":
        return None
    offered = count(offer.offered_value, offer.offered_unit)
    if offered is None:
        return Comparison(None, f"cannot read a phase count from {offer.offered_value!r}")
    return Comparison(offered == required, f"{offered}-phase offered, {required}-phase required")


def compare_text(req: Requirement, offer: Offer) -> Comparison:
    """==, one_of and includes on normalised strings, exact match only."""
    offered = str(offer.offered_value)
    if req.operator == "includes":
        required = req.value if isinstance(req.value, list) else [str(req.value)]
        have = set(split_items(offered)) | set(cert_items(offered))
        missing = [item for item in required
                   if normalise_text(item) not in have and not set(cert_items(item)) <= have]
        if missing and all(any(_tokens(m) <= _tokens(h) for h in have) for m in missing):
            return Comparison(None, f"offered [{offered}] mentions {', '.join(missing)}: engineer to judge")
        if missing:
            return Comparison(False, f"{', '.join(missing)} not in offered [{offered}]")
        return Comparison(True, f"offered [{offered}] includes {', '.join(required)}")
    allowed = req.value if isinstance(req.value, list) else [str(req.value)]
    matches = [match_option(option, offered) for option in allowed]
    marks = {mark for option in allowed for mark in cert_items(option)}
    if marks <= CERT_MARKS and marks & set(cert_items(offered)):
        matches.append(True)
    if True in matches:
        return Comparison(True, f"'{offered}' matches {' / '.join(allowed)}")
    if None in matches:
        return Comparison(None, f"'{offered}' is close to {' / '.join(allowed)} but not the same: engineer to judge")
    return Comparison(False, f"'{offered}' does not match {' / '.join(allowed)}")


def compare(req: Requirement, offer: Offer) -> Comparison:
    """Decide whether the offer meets the requirement; passed=None when it cannot be decided."""
    if req.operator == "text":
        return Comparison(None, "text requirement: engineer to judge")
    phases = compare_phases(req, offer)
    if phases is not None:
        return phases
    if isinstance(req.value, str) and IP_RE.match(req.value):
        return compare_ip(req.operator, req.value, str(offer.offered_value))
    if req.operator in (">=", "<="):
        return compare_numeric(req.operator, req, offer)
    if req.operator == "==" and to_number(req.value) is not None:
        return compare_numeric("==", req, offer)
    return compare_text(req, offer)
