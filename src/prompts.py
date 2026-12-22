"""Versioned prompt constants. Prompts never ask for arithmetic, unit conversion or comparisons."""

from __future__ import annotations

EXTRACT_VERSION = "extract-v1"
EXTRACT_PROMPT = """You extract checkable requirements from one section of an equipment specification.

Rules:
- Return one item per requirement. A clause may hold several requirements. For example
  "Enclosure: TEFC, minimum IP55" is an enclosure requirement and an IP rating requirement:
  return two items with the same clause_id.
- clause_id: the clause number exactly as shown in the brackets.
- parameter: a short name for what is constrained, e.g. "Motor rating", "Shaft sleeve material".
- operator:
  ">="       a minimum ("minimum", "at least", "not less than").
  "<="       a maximum ("shall not exceed", "maximum", "not more than").
  "=="       one required value ("shall be 316 stainless steel", "shall be 600 V").
  "one_of"   one of several allowed alternatives ("316 SS or duplex").
  "includes" the offer must contain these items (certifications, required accessories).
  "text"     anything else: compound conditions such as a value at another value
             ("450 m3/h at 32 m TDH"), conditional or qualitative requirements, or anything
             the other operators cannot express.
- value: a number (without its unit) for numeric limits; a string for one text value;
  a list of strings for one_of and includes. For an IP rating use the string, e.g. "IP55",
  with operator ">=" and unit null. For operator "text" use the requirement wording.
- unit: the unit exactly as written in the spec ("kW", "m3/h", "rpm", "%", "V"); null if none.
- source_quote: copy the exact words of the clause that state this requirement, character for
  character. Do not paraphrase, fix typos or join text from different places.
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

PROMPT_VERSIONS: dict[str, str] = {"extract": EXTRACT_VERSION}
