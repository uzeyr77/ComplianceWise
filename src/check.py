"""Compliance check (F3): the LLM reads offers; Python decides every verdict.

One LLM call per vendor returns one Offer per requirement (D10). ``decide_verdict``
applies the FR3.3 rules, and ``roll_up`` combines sub-requirement verdicts into one
verdict per clause and vendor, most cautious first (D19).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

from src.ingest import quote_in
from src.llm import Usage
from src.models import ClauseVerdict, Datasheet, Offer, Page, Requirement, Status, Verdict
from src.prompts import CHECK_PROMPT, CHECK_RETRY_NOTE
from src.units import check_condition, compare, strip_unit

log = logging.getLogger(__name__)

ROLL_UP_ORDER: list[Status] = ["DEVIATES", "NEEDS_REVIEW", "NOT_STATED", "COMPLIES"]


class JsonLLM(Protocol):
    def generate_json(self, prompt: str, schema: dict) -> tuple[str, Usage]: ...


class _OfferItem(BaseModel):
    """What the LLM returns per requirement. Values come back as text; Python parses numbers."""

    req_id: str
    offered_value: str | None
    offered_unit: str | None
    evidence_quote: str | None
    page: int | None
    confidence: Literal["high", "low"]
    confidence_note: str | None = None
    condition: str | None = None


class _OfferResult(BaseModel):
    offers: list[_OfferItem]


# ---------- prompt building ----------

def datasheet_text(sheet: Datasheet) -> str:
    """Whole datasheet with page markers."""
    return "\n".join(f"--- PAGE {p.page} ---\n{p.text}" for p in sheet.pages)


def requirements_json(requirements: list[Requirement]) -> str:
    rows = [{"req_id": r.req_id, "parameter": r.parameter, "operator": r.operator,
             "value": r.value, "unit": r.unit, "condition": r.condition} for r in requirements]
    return json.dumps(rows, indent=1)


def _ask_offers(llm: JsonLLM, requirements: list[Requirement], sheet: Datasheet
                ) -> tuple[list[_OfferItem] | None, Usage]:
    """One LLM call (plus one retry on invalid output) for one vendor."""
    prompt = CHECK_PROMPT.format(requirements=requirements_json(requirements), vendor=sheet.vendor,
                                 datasheet=datasheet_text(sheet))
    usage, current = Usage(), prompt
    for _ in range(2):
        text, call_usage = llm.generate_json(current, _OfferResult.model_json_schema())
        usage = usage + call_usage
        try:
            return _OfferResult.model_validate_json(text).offers, usage
        except ValidationError as exc:
            current = prompt + CHECK_RETRY_NOTE.format(error=str(exc)[:2000])
    log.error("Offers for %s failed validation twice; all rows go to NEEDS_REVIEW.", sheet.vendor)
    return None, usage


@dataclass
class DatasheetReading:
    """Feature 2 output: what one datasheet offers for each requirement, before any verdict."""

    vendor: str
    offers: dict[str, Offer] = field(default_factory=dict)  # by req_id
    problem: str | None = None  # set when the model output was unusable
    usage: Usage = field(default_factory=Usage)


def read_datasheet(llm: JsonLLM, requirements: list[Requirement], sheet: Datasheet) -> DatasheetReading:
    """Read the offered value, unit, quote, page and confidence for every requirement (D10)."""
    reading = DatasheetReading(vendor=sheet.vendor)
    if not requirements:
        return reading
    items, reading.usage = _ask_offers(llm, requirements, sheet)
    if items is None:
        reading.problem = "model output invalid after retry"
        return reading
    known = {r.req_id: r for r in requirements}
    for item in items:
        req = known.get(item.req_id)
        if req is None or item.req_id in reading.offers:
            continue
        reading.offers[item.req_id] = Offer(
            req_id=req.req_id, clause_id=req.clause_id, vendor=sheet.vendor,
            offered_value=strip_unit(item.offered_value, item.offered_unit), offered_unit=item.offered_unit,
            evidence_quote=item.evidence_quote, page=item.page, confidence=item.confidence,
            confidence_note=item.confidence_note if item.confidence == "low" else None,
            condition=(item.condition or "").strip() or None)
    return reading


# ---------- verdict rules ----------

def find_quote_page(quote: str | None, pages: list[Page], stated: int | None) -> int | None:
    """Page holding the quote: the stated page if it is there, else the first page that has it."""
    if not quote:
        return None
    by_number = {p.page: p.text for p in pages}
    if stated in by_number and quote_in(quote, by_number[stated]):
        return stated
    return next((p.page for p in pages if quote_in(quote, p.text)), None)


def _stated(value: float | str | None) -> bool:
    return value is not None and str(value).strip() != ""


def decide_verdict(req: Requirement, offer: Offer, pages: list[Page]) -> Verdict:
    """Apply FR3.3 in order. Anything uncertain becomes NEEDS_REVIEW, never a guess."""
    def verdict(status: Status, reason: str, page: int | None = None) -> Verdict:
        return Verdict(req_id=req.req_id, clause_id=req.clause_id, vendor=offer.vendor,
                       status=status, reason=reason, offer=offer, evidence_page=page)

    if req.confidence == "low":
        note = f": {req.confidence_note}" if req.confidence_note else ""
        return verdict("NEEDS_REVIEW", f"spec requirement extracted with low confidence{note}",
                       find_quote_page(offer.evidence_quote, pages, offer.page))
    if not _stated(offer.offered_value):
        return verdict("NOT_STATED", f"datasheet does not state {req.parameter.lower()}")
    page = find_quote_page(offer.evidence_quote, pages, offer.page)
    if page is None:
        return verdict("NEEDS_REVIEW", "evidence quote not found in the datasheet text")
    if offer.confidence == "low":
        note = f": {offer.confidence_note}" if offer.confidence_note else ""
        return verdict("NEEDS_REVIEW", f"low confidence reading {offer.offered_value!r}{note}", page)
    if req.operator == "text":
        return verdict("NEEDS_REVIEW", "text requirement: engineer to judge", page)
    result = compare(req, offer)
    if result.passed is None:
        return verdict("NEEDS_REVIEW", result.reason, page)
    condition = check_condition(req.condition, offer.condition)
    reason = f"{result.reason}; {condition.reason}" if condition.reason else result.reason
    if condition.passed is None:
        return verdict("NEEDS_REVIEW", reason, page)
    return verdict("COMPLIES" if result.passed else "DEVIATES", reason, page)


def _missing_offer(req: Requirement, vendor: str, why: str) -> Verdict:
    offer = Offer(req_id=req.req_id, clause_id=req.clause_id, vendor=vendor, offered_value=None,
                  offered_unit=None, evidence_quote=None, page=None, confidence="low")
    return Verdict(req_id=req.req_id, clause_id=req.clause_id, vendor=vendor,
                   status="NEEDS_REVIEW", reason=why, offer=offer)


def check_vendor(llm: JsonLLM, requirements: list[Requirement], sheet: Datasheet
                 ) -> tuple[list[Verdict], Usage]:
    """Feature 3: read one vendor's offers, then decide a verdict for every requirement."""
    reading = read_datasheet(llm, requirements, sheet)
    verdicts = []
    for req in requirements:
        offer = reading.offers.get(req.req_id)
        if offer is None:
            why = reading.problem or "model returned no offer for this requirement"
            verdicts.append(_missing_offer(req, sheet.vendor, why))
        else:
            verdicts.append(decide_verdict(req, offer, sheet.pages))
    return verdicts, reading.usage


def roll_up(verdicts: list[Verdict]) -> list[ClauseVerdict]:
    """One verdict per clause and vendor, in input order; the most cautious status wins (D19)."""
    groups: dict[tuple[str, str], list[Verdict]] = {}
    for v in verdicts:
        groups.setdefault((v.clause_id, v.vendor), []).append(v)
    return [ClauseVerdict(clause_id=c, vendor=vendor,
                          status=min((v.status for v in vs), key=ROLL_UP_ORDER.index), verdicts=vs)
            for (c, vendor), vs in groups.items()]
