"""Tests for the chunker and datasheet loading (M1)."""

from __future__ import annotations

from src.ingest import (
    MAX_TOKENS, chunk_datasheet, chunk_spec, estimate_tokens, extract_pages, load_datasheet,
    load_spec, merge_lone_numbers, normalise_for_match, quote_in, vendor_from_filename,
)
from src.models import Datasheet, Page

SPEC_P1 = """PUMP SPECIFICATION P-3101
SECTION 3 - PERFORMANCE REQUIREMENTS
3.1  Design flow rate shall be 450 m3/h at 32 m TDH.
3.3  Maximum pump speed shall not exceed 900 rpm.
SECTION 4 - MATERIALS
4.2  Shaft sleeve shall be 316 stainless steel.
"""
SPEC_P2 = """SECTION 5 - MOTOR
5.1  Motor rating shall not exceed 110 kW.
5.2  Enclosure: TEFC, minimum IP55.
5.3  Motor shall be CSA certified for use in Canada.
"""


def by_id(chunks):
    return {c.clause_id: c for c in chunks}


def test_clauses_sections_and_pages():
    chunks = chunk_spec([Page(page=1, text=SPEC_P1), Page(page=2, text=SPEC_P2)], "spec_x")
    assert [c.clause_id for c in chunks] == ["3.1", "3.3", "4.2", "5.1", "5.2", "5.3"]
    ids = by_id(chunks)
    assert ids["3.1"].section_title == "SECTION 3 - PERFORMANCE REQUIREMENTS"
    assert ids["5.2"].section_title == "SECTION 5 - MOTOR"
    assert ids["4.2"].page == 1 and ids["5.1"].page == 2
    assert ids["5.2"].text == "SECTION 5 - MOTOR\n5.2  Enclosure: TEFC, minimum IP55."


def test_title_block_is_not_a_chunk():
    chunks = chunk_spec([Page(page=1, text=SPEC_P1)], "spec_x")
    assert all("P-3101" not in c.text for c in chunks)


def test_clause_crossing_page_break_keeps_start_page():
    p1 = "SECTION 6 - TESTING\n6.1  Performance test shall be witnessed\n"
    p2 = "by the purchaser per HI 14.6.\n6.2  Hydrostatic test at 1.5 times design pressure.\n"
    ids = by_id(chunk_spec([Page(page=3, text=p1), Page(page=4, text=p2)], "s"))
    assert ids["6.1"].page == 3
    assert "HI 14.6" in ids["6.1"].text
    assert ids["6.2"].page == 4


def test_lone_clause_number_joined_with_next_line():
    lines = merge_lone_numbers([(1, "5.2"), (1, "Enclosure: TEFC, minimum IP55.")])
    assert lines == [(1, "5.2  Enclosure: TEFC, minimum IP55.")]
    ids = by_id(chunk_spec([Page(page=1, text="SECTION 5 - MOTOR\n5.2\nEnclosure: TEFC.\n")], "s"))
    assert "Enclosure: TEFC." in ids["5.2"].text


def test_numbers_inside_clause_text_do_not_start_clauses():
    text = ("SECTION 5 - MOTOR\n5.1  Motor rating shall not exceed 110 kW.\n"
            "2.5 MW rated feeders are not acceptable.\n3 Phase supply.\n")
    chunks = chunk_spec([Page(page=1, text=text)], "s")
    assert [c.clause_id for c in chunks] == ["5.1"]
    assert "2.5 MW" in chunks[0].text and "3 Phase" in chunks[0].text


def test_lowercase_after_number_is_not_a_clause():
    text = "SECTION 2 - GENERAL\n2.1  Clearance shall be\n2.5 m minimum around the pump.\n"
    chunks = chunk_spec([Page(page=1, text=text)], "s")
    assert [c.clause_id for c in chunks] == ["2.1"]


def test_page_number_lines_are_dropped():
    text = "SECTION 3 - PERFORMANCE\n3.1  Flow 450 m3/h.\nPage 1 of 6\n"
    assert "Page 1" not in chunk_spec([Page(page=1, text=text)], "s")[0].text


def test_long_clause_split_on_sub_items_keeps_id():
    items = "\n".join(f"({chr(97 + i)}) " + "Requirement text word " * 30 for i in range(6))
    text = f"SECTION 7 - DOCUMENTATION\n7.1  The vendor shall supply:\n{items}\n7.2  Short clause.\n"
    chunks = chunk_spec([Page(page=1, text=text)], "s")
    parts = [c for c in chunks if c.clause_id == "7.1"]
    assert len(parts) > 1
    assert all(c.section_title == "SECTION 7 - DOCUMENTATION" for c in parts)
    assert all(estimate_tokens(c.text) <= MAX_TOKENS for c in parts)
    assert all(c.text.startswith("SECTION 7 - DOCUMENTATION\n") for c in parts)
    assert parts[1].text.split("\n")[1].startswith("(")
    assert chunks[-1].clause_id == "7.2"


def test_long_clause_without_sub_items_split_on_paragraphs():
    para = "Sentence of clause text. " * 40
    text = f"SECTION 8 - NOTES\n8.1  Intro.\n{para}\n\n{para}\n\n{para}\n"
    parts = [c for c in chunk_spec([Page(page=1, text=text)], "s") if c.clause_id == "8.1"]
    assert len(parts) >= 2
    assert all(estimate_tokens(c.text) <= MAX_TOKENS for c in parts)


def test_fallback_paragraphs_with_overlap():
    paras = [f"Paragraph {i}. " + "word " * 300 for i in range(4)]
    chunks = chunk_spec([Page(page=1, text="\n\n".join(paras))], "s")
    assert all(c.clause_id is None for c in chunks)
    assert len(chunks) >= 3
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.text.split("\n\n")[0] == prev.text.split("\n\n")[-1]


def test_pdf_round_trip_and_empty_page_skipped(make_pdf, caplog):
    path = make_pdf("P-3101.pdf", [SPEC_P1, "", SPEC_P2])
    pages = extract_pages(path)
    assert [p.page for p in pages] == [1, 3]
    assert "no extractable text" in caplog.text
    chunks = load_spec(path)
    assert [c.clause_id for c in chunks] == ["3.1", "3.3", "4.2", "5.1", "5.2", "5.3"]
    assert by_id(chunks)["5.1"].page == 3
    assert chunks[0].doc_id == "spec_P-3101"


def test_datasheet_kept_as_pages(make_pdf):
    path = make_pdf("Vendor_A.pdf", ["Rated capacity ...... 480 m3/h @ 33 m\nOperating speed ..... 850 rpm"])
    sheet = load_datasheet(path)
    assert sheet.vendor == "Vendor A"
    assert len(sheet.pages) == 1 and len(sheet.file_hash) == 64
    assert len(chunk_datasheet(sheet)) == 1


def test_long_datasheet_chunked_by_line():
    pages = [Page(page=i, text=f"Line a {i}\nLine b {i}") for i in range(1, 7)]
    chunks = chunk_datasheet(Datasheet(vendor="V", file_hash="h", pages=pages))
    assert len(chunks) == 12 and chunks[-1].page == 6


def test_vendor_from_filename():
    assert vendor_from_filename("data/vendor-b_datasheet.pdf") == "vendor b datasheet"


def test_quote_matching_ignores_dot_leaders_and_whitespace():
    source = "Rated capacity ...... 480 m3/h @ 33 m\nOperating   speed ..... 850 rpm"
    assert quote_in("Rated capacity 480 m3/h @ 33 m", source)
    assert quote_in("Operating speed 850 rpm", source)
    assert not quote_in("Operating speed 900 rpm", source)
    assert not quote_in("", source)
    assert normalise_for_match("Type “A” – x") == 'Type "A" - x'
