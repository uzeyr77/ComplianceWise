"""Versioned prompt constants. Prompts never ask for arithmetic, unit conversion or comparisons."""

from __future__ import annotations

EXTRACT_VERSION = "extract-v5"
EXTRACT_PROMPT = """You extract checkable requirements from one section of an equipment specification.

Rules:
- Return one item per requirement. A clause may hold several requirements. For example
  "Enclosure: TEFC, minimum IP55" is an enclosure requirement and an IP rating requirement:
  return two items with the same clause_id.
- clause_id: the clause number only, e.g. "5.1" (not "clause 5.1 | page 2").
- parameter: a short name for what is constrained, e.g. "Motor rating", "Shaft sleeve material".
- operator:
  ">="       a minimum ("minimum", "at least", "not less than").
  "<="       a maximum ("shall not exceed", "maximum", "not more than").
  "=="       one required value ("shall be 316 stainless steel", "shall be 600 V").
  "one_of"   one of several allowed alternatives ("316 SS or duplex").
  "includes" the offer must contain these items (certifications, required accessories).
  "text"     anything else: compound conditions such as a value at another value
             ("450 m3/h at 32 m TDH") where both values are required performance, qualitative
             requirements, or anything the other operators cannot express. Also use one "text"
             item for a test to a standard with a class or grade ("tested to ISO 5199 class II"):
             do not split it into standard, grade and place.
  A single limit with a measurement condition is NOT "text": use the numeric operator and put the
  condition in "condition". A choice between alternatives is NOT "text": use "one_of".
- value: a number (without its unit) for numeric limits; a string for one text value;
  a list of strings for one_of and includes. List items are short names only, as they would
  appear in a list on a datasheet: "Motor shall be CSA certified for use in Canada" gives
  includes ["CSA"], not ["CSA certified for use in Canada"]. If an alternative has its own limit,
  keep it in brackets: "either Ni-resist iron with at least 20% nickel, or EPDM lined" gives
  one_of ["Ni-resist iron (min 20% Ni)", "EPDM"]. For an IP rating use the string,
  e.g. "IP55", with operator ">=" and unit null. For operator "text" use the requirement wording.
- unit: the unit exactly as written in the spec ("kW", "m3/h", "rpm", "%", "V"); null if none.
- condition: the measured condition at which a numeric limit applies, as written with its number
  and unit: "shall not exceed 70 dB(A) at 2 m" gives condition "at 2 m"; "not less than 16 bar(g)
  at 50 °C" gives ">=", 16, "bar(g)" and condition "at 50 °C". Null if there is none.
- source_quote: copy the exact words of the clause that state this requirement, character for
  character. Do not paraphrase, fix typos or join text from different places.
- confidence: "low" if the requirement is unclear: the value or limit is inferred rather than
  stated, a numeric limit has no unit, more than one value could be meant, the wording does not
  make clear whether it is a minimum, a maximum or an exact value, or the text looks garbled or
  cut off. Otherwise "high".
- confidence_note: when confidence is "low", one short sentence saying what is unclear;
  otherwise null.
- Do not convert units or calculate anything.
- Skip commercial terms (price, delivery, warranty) and clauses that state no requirement.

Section: {section_title}

Clauses:
{clauses}
"""

EXTRACT_RETRY_NOTE = """
Your previous answer failed validation with this error. Return corrected JSON only.
{error}
"""

CHECK_VERSION = "check-v3"
CHECK_PROMPT = """You read a vendor datasheet and report what it offers for each requirement.
You do not judge compliance and you do not compare anything.

For every requirement below return exactly one offer with the same req_id:
- offered_value: the value the datasheet states for this parameter, copied as written but
  without its unit, e.g. "150", "304 SS", "UL, CE". For operator "text" give the whole relevant
  statement, e.g. "480 m3/h @ 33 m". If the requirement covers several components and the
  datasheet gives all of them the same material, give that material once. null if the datasheet
  does not state it.
- offered_unit: the unit written next to the value, e.g. "HP", "m3/h"; null if none.
- condition: the measured condition the datasheet states with the value, as written, e.g. "at 2 m"
  or "@ 50 °C". Report what the datasheet says, even if it differs from the requirement's
  condition; never copy the requirement's condition. null if the datasheet states none.
- evidence_quote: the exact datasheet text that states the value, copied character for character.
  You may leave out dot leaders. null if the value is not stated.
- page: the number from the "--- PAGE n ---" marker above the quote; null if not stated.
- confidence: "low" if the value is inferred rather than stated, if several candidate values
  exist, if a table row or column looks mixed up, or if a numeric value has no unit written next
  to it while the requirement has a unit. Otherwise "high".
- confidence_note: when confidence is "low", one short sentence saying what is unclear;
  otherwise null.

Do not convert units, calculate, or decide whether the requirement is met.

Requirements (JSON):
{requirements}

Datasheet from vendor "{vendor}":
{datasheet}
"""

CHECK_RETRY_NOTE = EXTRACT_RETRY_NOTE

BASELINE_VERSION = "baseline-v1"
BASELINE_PROMPT = """You are evaluating vendor bids against an equipment specification.
For every numbered clause in the specification and every vendor, decide one verdict:
COMPLIES, DEVIATES, NOT_STATED (the datasheet does not say) or NEEDS_REVIEW (you are unsure).
Return one row per clause and vendor with clause_id, vendor (exactly as given), verdict and a short reason.

Specification:
{spec}

{datasheets}
"""

QA_VERSION = "qa-v2"
QA_PROMPT = """Answer the question using only the specification clauses below.

- Use no outside knowledge. Do not calculate or convert units.
- End every statement in the answer with its source as [clause, page], e.g. [5.1, p2].
- citations: every clause you used: clause_id is the clause number only (e.g. "5.1") and page
  is the page shown in its header.
- If the clauses do not answer the question, set found to false, citations to an empty list
  and answer to "Not found in this spec."

Question: {question}

Clauses:
{clauses}
"""

PROMPT_VERSIONS: dict[str, str] = {"extract": EXTRACT_VERSION, "check": CHECK_VERSION, "qa": QA_VERSION}
