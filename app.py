"""Streamlit UI (F5): upload a spec and 1-3 datasheets, view the matrix, ask cited questions, export CSV.

Run with ``streamlit run app.py``.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import streamlit as st

from src.llm import LLM, LLMError
from src.pipeline import PipelineResult, matrix_csv, run_pipeline
from src.qa import answer_question
from src.retrieve import HybridIndex
from src.runlog import qa_record, write_record

MAX_SHEETS = 3


def files_key(files: list) -> str:
    """Hash of the uploaded files' names and bytes; results are kept per key (D22)."""
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode())
        digest.update(f.getvalue())
    return digest.hexdigest()


def run_check(spec_file, sheet_files) -> PipelineResult:
    """Save uploads to a temp folder (keeping names, which give the vendor names) and run."""
    llm = LLM.from_env()
    with tempfile.TemporaryDirectory() as tmp:
        spec_path = Path(tmp) / spec_file.name
        spec_path.write_bytes(spec_file.getvalue())
        sheet_paths = []
        for f in sheet_files:
            path = Path(tmp) / f.name
            path.write_bytes(f.getvalue())
            sheet_paths.append(path)
        return run_pipeline(llm, spec_path, sheet_paths)


def show_requirements(result: PipelineResult) -> None:
    st.subheader("Extracted requirements")
    st.dataframe([{"clause": r.clause_id, "parameter": r.parameter, "operator": r.operator,
                   "value": "; ".join(r.value) if isinstance(r.value, list) else r.value,
                   "unit": r.unit or "", "page": r.page, "confidence": r.confidence.upper(),
                   "why unsure": r.confidence_note or "", "spec quote": r.source_quote}
                  for r in result.extraction.requirements], hide_index=True, width="stretch")
    low = [r.clause_id for r in result.extraction.requirements if r.confidence == "low"]
    if low:
        st.warning(f"{len(low)} requirement(s) extracted with LOW confidence (clauses "
                   f"{', '.join(dict.fromkeys(low))}); their verdicts are NEEDS_REVIEW.")
    if result.extraction.skipped_sections:
        st.warning("Sections skipped after invalid model output: "
                   + ", ".join(result.extraction.skipped_sections))
    if result.extraction.dropped:
        with st.expander(f"{len(result.extraction.dropped)} requirement(s) dropped (quote not found)"):
            for reason in result.extraction.dropped:
                st.text(reason)


def show_matrix(result: PipelineResult) -> None:
    vendors = [s.vendor for s in result.sheets]
    status = {(c.clause_id, c.vendor): c for c in result.clause_verdicts}
    clauses = list(dict.fromkeys(c.clause_id for c in result.clause_verdicts))
    st.subheader("Compliance matrix")
    st.caption("Verdicts are text labels. This is a first pass for engineer review, not a bid decision.")
    st.dataframe([{"clause": cid, **{v: status[(cid, v)].status for v in vendors if (cid, v) in status}}
                  for cid in clauses], hide_index=True, width="stretch")
    reqs = {r.req_id: r for r in result.extraction.requirements}
    for cid in clauses:
        labels = " | ".join(f"{v}: {status[(cid, v)].status}" for v in vendors if (cid, v) in status)
        with st.expander(f"Clause {cid} — {labels}"):
            clause_reqs = [r for r in result.extraction.requirements if r.clause_id == cid]
            for r in clause_reqs:
                st.markdown(f"**Spec** (clause {cid}, page {r.page}): “{r.source_quote}”")
            for vendor in vendors:
                cv = status.get((cid, vendor))
                if cv is None:
                    continue
                st.markdown(f"**{vendor}: {cv.status}**")
                for v in cv.verdicts:
                    quote = v.offer.evidence_quote or "(no quote)"
                    page = f", page {v.evidence_page}" if v.evidence_page else ""
                    low = " (LOW confidence)" if v.offer.confidence == "low" and v.offer.offered_value else ""
                    st.markdown(f"- {reqs[v.req_id].parameter}: **{v.status}** — {v.reason}  \n"
                                f"  Datasheet{page}{low}: “{quote}”")


def show_qa(result: PipelineResult) -> None:
    st.subheader("Ask about the spec")
    question = st.text_input("Question (answers cite [clause, page] or say it is not in the spec)")
    if not question:
        return
    try:
        llm = LLM.from_env()
        indexes = st.session_state.setdefault("indexes", {})
        if result.spec_hash not in indexes:
            indexes[result.spec_hash], _ = HybridIndex.build(llm, result.chunks, result.spec_hash)
        answer = answer_question(llm, indexes[result.spec_hash], question)
    except LLMError as exc:
        st.error(str(exc))
        return
    write_record("qa", qa_record(answer, llm.model, result.spec_hash))
    st.write(answer.text)
    with st.expander("Retrieved clauses"):
        for c in answer.chunks:
            st.text(f"[{c.clause_id}, p{c.page}] {c.text}")


def main() -> None:
    st.set_page_config(page_title="Spec Compliance Checker", layout="wide")
    st.title("Spec Compliance Checker")
    spec_file = st.file_uploader("Specification PDF", type="pdf")
    sheet_files = st.file_uploader("Vendor datasheets, 1 to 3 PDFs (the file name is the vendor name)",
                                   type="pdf", accept_multiple_files=True) or []
    files = ([spec_file] if spec_file else []) + list(sheet_files)
    key = files_key(files)
    too_many = len(sheet_files) > MAX_SHEETS
    if too_many:
        st.error(f"Upload at most {MAX_SHEETS} datasheets.")
    ready = spec_file is not None and 1 <= len(sheet_files) <= MAX_SHEETS
    if st.button("Run check", type="primary", disabled=not ready):
        with st.spinner("Extracting requirements and checking datasheets..."):
            try:
                st.session_state["result"] = run_check(spec_file, sheet_files)
                st.session_state["result_key"] = key
            except LLMError as exc:
                st.error(str(exc))
    result: PipelineResult | None = st.session_state.get("result")
    if result is None or st.session_state.get("result_key") != key:
        return
    u = result.usage
    st.caption(f"{u.calls} LLM calls, {u.input_tokens + u.output_tokens} tokens, {result.seconds} s")
    show_requirements(result)
    show_matrix(result)
    st.download_button("Download matrix CSV", matrix_csv(result), file_name="compliance_matrix.csv",
                       mime="text/csv")
    show_qa(result)


main()
