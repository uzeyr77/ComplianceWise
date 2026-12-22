# Spec Compliance Checker PRD

Dec 15, 2026 @uzeyr

## Overview

The system takes an equipment specification and one or more vendor datasheets, all as PDFs, and produces a requirement-by-requirement compliance matrix. Every verdict cites the clause and page in the spec and an exact quote from the datasheet.

It has four parts:

- **Ingestion:** PDF text to clause-level chunks with page and section metadata.
- **Extraction:** spec clauses to typed `Requirement` objects through schema-constrained LLM output.
- **Compliance check:** each requirement against each datasheet. The LLM reads values and quotes evidence. Python does the comparison and unit conversion.
- **Cited Q&A:** hybrid retrieval over the spec, answering only from retrieved clauses and refusing when they don't support an answer.

The output is a first pass for an engineer to review. The system never accepts or rejects a bid on its own.

## Problem context

The system automates the first pass of a technical bid evaluation at an engineering and procurement firm.

1. An engineer writes a specification for one equipment package. It is a set of numbered clauses with requirements and limits.
2. The spec goes out for bids. Each vendor replies with a datasheet describing what it offers.
3. The engineer checks every requirement against every datasheet and records Complies, Deviates or Not stated, with the evidence.

At about 40 requirements and 3 vendors, that is roughly 120 manual checks per package. The main risk is a deviation that gets missed and approved, so the system has to favour flagging over guessing.

- **User:** the engineer evaluating bids, on the buyer side.
- **Needs:** a consistent matrix, evidence they can check in seconds, and a clear list of rows that need their judgement.
- **Hard constraint:** a wrong Complies is the worst possible output.

## Scope

The scope is one equipment package (a centrifugal tailings slurry pump), one spec and up to three vendor datasheets.

| In scope | Out of scope |
| --- | --- |
| One equipment type: centrifugal slurry pump | Other equipment types, multi-package bids |
| Text-based PDFs | Scanned PDFs, OCR, drawings, images |
| English, metric units, HP to kW and similar conversions | Other languages, imperial-only specs |
| Requirement extraction with clause ID, page and source quote | Commercial terms (price, delivery, warranty) |
| Verdicts: Complies, Deviates, Not stated, Needs review | Automatic bid acceptance or rejection |
| Cited Q&A over the spec, with refusal | Q&A over datasheets or across projects |
| Local single-user web UI | Authentication, multi-user, hosting |
| Local files as the document source | Document management system integration |
| Evaluation harness with a scoring script | Production monitoring and dashboards |
| CSV export of the matrix | Export into an external evaluation template |

## Inputs

The system takes two kinds of document, both text-based PDFs in `data/`. The excerpts below show the format only. The developer writes the test cases and expected results separately.

**Specification.** 5 to 10 pages of numbered clauses grouped under section headings. Each clause states one requirement using modal language ("shall", "shall not exceed", "minimum").

```text
SECTION 3 - PERFORMANCE REQUIREMENTS
3.1  Design flow rate shall be 450 m3/h at 32 m TDH.
3.3  Maximum pump speed shall not exceed 900 rpm.
SECTION 4 - MATERIALS
4.2  Shaft sleeve shall be 316 stainless steel.
SECTION 5 - MOTOR
5.1  Motor rating shall not exceed 110 kW.
5.2  Enclosure: TEFC, minimum IP55.
5.3  Motor shall be CSA certified for use in Canada.
```

**Vendor datasheet.** 1 to 3 pages of key-value lines and small tables. Units may differ from the spec, and fields may be missing.

```text
VENDOR A - Model SX-200 Slurry Pump
Rated capacity ...... 480 m3/h @ 33 m
Operating speed ..... 850 rpm
Shaft sleeve ........ 304 SS
Motor ............... 150 HP, TEFC, IP56
Certifications ...... UL, CE
```

**Input assumptions:**

- Clause numbers follow the pattern `N`, `N.N` or `N.N.N` at the start of a line.
- Every page has extractable text. If a page has no text, it is reported and skipped.
- Each datasheet describes one model. The vendor name comes from the file name.

## Functional requirements

There are five features, built in order. Each has an acceptance criterion.

**F1. Ingestion and chunking** (`ingest.py`)

- FR1.1 Extract text per page with PyMuPDF and keep the 1-based page number.
- FR1.2 Split spec text into clause chunks with a clause-number regex anchored at line start. Join page text first so a clause can cross a page break, and keep its start page.
- FR1.3 Prepend the current section heading to each chunk's text.
- FR1.4 Split chunks over 450 tokens on sub-items or paragraphs. The parts keep the same `clause_id` and `section_title`.
- FR1.5 For text with no clause numbers, fall back to paragraph splitting with a 1-paragraph overlap and `clause_id = None`.
- FR1.6 Store datasheets as full page text. Chunk them by line only if they are over 5 pages.
- *Accept:* every clause maps to exactly one chunk (or ordered parts with one ID), with correct `clause_id`, `section_title` and `page`.

**F2. Requirement extraction** (`extract.py`)

- FR2.1 Send one spec section per LLM call, with the `Requirement` JSON Schema as the response schema.
- FR2.2 Each requirement has: `clause_id`, `parameter`, `operator`, `value`, `unit`, `page`, `source_quote`.
- FR2.3 `operator` is one of `>=`, `<=`, `==`, `one_of`, `includes`, `text`.
- FR2.4 Validate output with Pydantic. On failure, retry once with the validation error in the prompt, then log and skip.
- FR2.5 Drop any requirement whose `source_quote` is not a substring of its chunk (after whitespace normalisation).
- *Accept:* extraction recall meets the target in the evaluation section, and no requirement lacks a matching source quote.

**F3. Compliance check** (`check.py`, `units.py`)

- FR3.1 For each requirement and datasheet, the LLM returns an `Offer`: offered value, unit, evidence quote, page and a confidence of `high` or `low`. It does not return a verdict.
- FR3.2 Python decides the `Verdict` from the requirement operator and the offer. Units are normalised with `pint` before any numeric comparison.
- FR3.3 Verdict rules:
  - No offered value found: `NOT_STATED`.
  - Evidence quote not found in the datasheet text: `NEEDS_REVIEW`.
  - Confidence `low`, unknown unit, or `text` operator: `NEEDS_REVIEW`.
  - Otherwise, the comparison passes: `COMPLIES`. It fails: `DEVIATES`.
- FR3.4 Every verdict stores a human-readable `reason`, e.g. `150 HP = 111.9 kW > 110 kW`.
- *Accept:* zero false `COMPLIES` on the evaluation set.

**F4. Cited Q&A** (`retrieve.py`, `qa.py`)

- FR4.1 Build a BM25 index and an embedding index over spec chunks. Cache embeddings to disk, keyed by file hash.
- FR4.2 Merge the two ranked lists with Reciprocal Rank Fusion (k = 60) and pass the top 5 chunks.
- FR4.3 The answer prompt allows only retrieved chunks as sources. Each claim carries `[clause, page]`.
- FR4.4 If the chunks do not support an answer, return exactly `Not found in this spec.`
- *Accept:* answerable questions cite the correct clause, and unanswerable questions return the refusal string.

**F5. UI and export** (`app.py`)

- FR5.1 Upload one spec and 1 to 3 datasheets.
- FR5.2 Show the extracted requirements table.
- FR5.3 Show the matrix with requirements as rows and vendors as columns. Each cell expands to show the spec quote, datasheet quote and reason.
- FR5.4 Show verdicts as text labels, never colour alone.
- FR5.5 Provide a Q&A input under the matrix.
- FR5.6 Export the matrix to CSV with one row per requirement and vendor.
- *Accept:* a full run from upload to CSV works without the terminal.

## Technical requirements and stack

The whole system is Python and runs locally. It uses no orchestration frameworks (no LangChain or LlamaIndex) and no vector database.

| Layer | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.11+ | PDF and LLM library support |
| PDF extraction | PyMuPDF (`pymupdf`) | Per-page text with page numbers, fast |
| LLM | Gemini API via `google-genai`, a Flash-tier model | Supports JSON Schema response format, low cost |
| Structured output | Pydantic v2 models as response schemas | Typed, validated objects |
| Embeddings | Gemini embedding model | Same client and key as the LLM |
| Vector search | NumPy cosine similarity, vectors cached as `.npy` | Under a few hundred chunks, no index needed |
| Keyword search | `rank_bm25` | Exact-token matching for codes, grades and clause numbers |
| Rank fusion | Hand-written RRF: score = sum of 1 / (60 + rank) | Simple and transparent |
| Units | `pint` | Unit-safe conversion and comparison |
| UI | Streamlit | Single-file local web UI |
| Tests | `pytest` | Unit tests for chunker, units, RRF, verdict rules |
| Config | `.env` via `python-dotenv` | API key and model name, kept out of source |
| Source control | Git, one commit per milestone | Traceable build history |

**Technical constraints:**

- Only `llm.py` imports the LLM SDK. It exposes `generate_json(prompt, schema)`, `generate_text(prompt)` and `embed(texts)`. Swapping providers changes only this file.
- All LLM calls use temperature 0. Prompts live as constants in code, each with a version string.
- Prompts never ask the model to do arithmetic, unit conversion or the final comparison.
- The model name and API key come from the environment, never hard-coded.

## Architecture and data flow

The spec goes through ingestion and extraction; each requirement is then checked against each datasheet. Chunks also feed the separate Q&A path.

*Diagram: Every verdict traces back to a clause and a quote (pipeline · 9 parts, spec and vendor paths)*

+ Spec path runs left to right; datasheets enter from above
+ Vendor datasheets · 3 PDFs, passed whole · no chunking
+ Spec PDF · about 15 clauses · pump P-3101
+ Ingest + chunk · ingest.py · clause, section, page
+ Extract · extract.py · Pydantic Requirements
+ Check · check.py + units.py · quote must match
+ Hybrid retrieval · retrieve.py · BM25 + vectors, RRF
+ Cited Q&A · qa.py · or Not found
+ Eval · run\_eval.py · vs answer key
+ Compliance matrix · app.py, CSV export · 4 verdict labels
+ Spec PDF → Ingest + chunk
+ Ingest + chunk → Extract
+ Extract → Check
+ Vendor datasheets → Check
+ Check → Compliance matrix
+ Ingest + chunk → Hybrid retrieval
+ Hybrid retrieval → Cited Q&A
+ Compliance matrix → Eval

The Check step is the core: the LLM only reads values and quotes evidence, while Python does the comparison and rejects any quote it cannot find in the source.

**Data models** (`models.py`):

```python
class Chunk(BaseModel):
    doc_id: str            # e.g. "spec_P-3101"
    clause_id: str | None  # "5.2", None for fallback chunks
    section_title: str     # "SECTION 5 MOTOR"
    page: int
    text: str

class Requirement(BaseModel):
    clause_id: str
    parameter: str         # "Motor rating"
    operator: Literal[">=", "<=", "==", "one_of", "includes", "text"]
    value: float | str | list[str]
    unit: str | None       # "kW"
    page: int
    source_quote: str      # exact text from the spec

class Offer(BaseModel):    # what the LLM reads from a datasheet
    clause_id: str
    vendor: str
    offered_value: float | str | None
    offered_unit: str | None
    evidence_quote: str | None
    page: int | None
    confidence: Literal["high", "low"]

class Verdict(BaseModel):  # decided in Python
    clause_id: str
    vendor: str
    status: Literal["COMPLIES", "DEVIATES", "NOT_STATED", "NEEDS_REVIEW"]
    reason: str            # "150 HP = 111.9 kW > 110 kW"
    offer: Offer
```

## Project structure

There is one module per pipeline stage. The project lives at the repository root.

```text
ComplianceWise/
  app.py              # Streamlit UI (F5)
  src/
    ingest.py         # PDF to pages to chunks (F1)
    models.py         # Chunk, Requirement, Offer, Verdict
    llm.py            # the only module that calls the LLM API
    prompts.py        # versioned prompt constants
    extract.py        # spec chunks to list[Requirement] (F2)
    units.py          # pint parsing, conversion, comparison
    check.py          # Requirement + datasheet to Offer to Verdict (F3)
    retrieve.py       # BM25, embeddings, RRF (F4)
    qa.py             # cited answers with refusal (F4)
    runlog.py         # writes run records to runs/
  eval/
    run_eval.py       # runs the pipeline on labelled data, writes metrics
    baseline.py       # single-prompt baseline, same scoring
    score.py          # shared scoring functions
    labels/           # developer-written verdict and Q&A labels
    results.csv       # one row per evaluated version
  tests/
  data/               # input PDFs
  runs/               # run records (git-ignored)
  .env.example
  requirements.txt
  README.md
```

## Build milestones

There are five milestones, each finished and committed before the next one starts. Each milestone runs end to end on its own.

1. **M1: Ingestion** (F1)
   - `models.py` (Chunk), `ingest.py`, tests for the chunker.
   - A debug command prints the raw page text and the resulting chunks.
   - *Done:* the F1 acceptance criterion passes, and the chunker tests pass.
2. **M2: Extraction** (F2)
   - `llm.py`, `prompts.py`, `extract.py`, the Requirement model.
   - `run_eval.py` with the extraction recall metric.
   - *Done:* extraction recall is logged to `results.csv` and meets its target.
3. **M3: Compliance check** (F3)
   - `units.py`, `check.py`, the Offer and Verdict models, tests for units and verdict rules.
   - Verdict metrics in `run_eval.py`, plus `baseline.py`.
   - *Done:* the F3 acceptance criterion passes, and baseline and pipeline rows are both in `results.csv`.
4. **M4: Retrieval, Q&A and UI** (F4, F5)
   - `retrieve.py`, `qa.py`, RRF tests, `app.py`, `runlog.py`.
   - *Done:* the F4 and F5 acceptance criteria pass.
5. **M5: Iteration and docs**
   - Run evaluation rounds and add one `results.csv` row per change.
   - README: setup, usage, architecture, results table, limitations.
   - *Done:* every target in the evaluation section is met or explained in the README.

## Evaluation harness and acceptance criteria

The system is accepted when it meets these targets on the developer's labelled set and beats the single-prompt baseline on false Complies and verdict accuracy. The developer writes the test cases. The harness only loads and scores them.

| Metric | Definition | Target |
| --- | --- | --- |
| False Complies | Rows the system marks COMPLIES where the label differs | 0 |
| Verdict accuracy | Correct verdicts / labelled rows | 90% or more |
| Extraction recall | Labelled requirements found / labelled requirements | 90% or more |
| Citation correctness | Cited page contains the evidence quote | 95% or more |
| Consistency | Rows with the same verdict across 3 runs | 95% or more |
| Q&A refusal | Unanswerable questions that return the refusal string | 100% |
| Cost and latency | Tokens and seconds per full run | Logged |

**Harness requirements:**

- Load labels from `eval/labels/verdicts.csv` (`clause_id, vendor, expected_verdict, notes`) and `eval/labels/qa.csv` (`question, expected_clause` or `NOT_FOUND`).
- Never modify label files. They are inputs only.
- `run_eval.py --version <name> --note "<change>"` appends one row to `results.csv` with every metric, plus the prompt version and model name.
- Write a per-row failure file `eval/failures_<version>.csv` with the expected and actual values, for manual error analysis.
- `baseline.py` sends the full spec and all datasheets in one prompt, asking for the same matrix as JSON, and scores it with `score.py`.

## Non-functional requirements

- **Traceability:** every requirement, verdict and Q&A answer carries a clause ID, page number and exact source quote. Without a quote, the output is `NEEDS_REVIEW`, not a verdict.
- **Fail safe:** uncertainty resolves to `NEEDS_REVIEW` or the refusal string, never to a guess.
- **Determinism:** temperature 0, versioned prompts, and comparisons and conversions in Python.
- **Auditability:** each run writes a JSON record to `runs/` with input file hashes, model name, prompt versions, every Offer and Verdict, and token counts.
- **Security:** the API key lives only in `.env`, which is git-ignored. No document content goes into logs outside `runs/`.
- **Cost:** a full run (1 spec, 3 datasheets) stays under USD 1. Embeddings are cached by file hash.
- **Performance:** a full run finishes in under 2 minutes. Datasheet checks for different vendors may run concurrently.
- **Maintainability:** type hints throughout, one docstring per module, functions under about 40 lines, no hidden global state.

## Known failure modes

| Failure | Effect | Mitigation |
| --- | --- | --- |
| Tables extract as interleaved columns | Values attach to the wrong field | Inspect raw extraction in M1; datasheet parsing tolerates line order; flag low confidence |
| Clause number on its own line | Chunker misses or merges clauses | Write the regex against real extraction output; join lone numbers with the next line |
| Operator read in the wrong direction | Confident wrong verdict | Explicit `operator` field; verdict logic in Python with unit tests |
| Unit missing or unrecognised | Invalid comparison | `pint` parse failure goes to `NEEDS_REVIEW` |
| Model fabricates evidence | False confidence | Exact substring check of every quote against the source text |
| Requirement spans a page break | Partial extraction | Join pages before chunking, record the start page |
| Near-identical values (304 vs 316) | False match | `==` and `one_of` compare normalised strings exactly, never by similarity |
| Run-to-run variance | Unstable matrix | Temperature 0; consistency metric across 3 runs |

## Design decisions

Settled in a design review on Dec 21, 2026. Where a decision refines a requirement above, the decision wins.

**Environment and process**

- D1. The project lives at the repository root, not in a `spec-checker/` subfolder.
- D2. Python 3.13 in a `.venv` (`py -3.13 -m venv .venv`), plain `pip`, pinned versions in `requirements.txt`.
- D3. One branch per milestone (`m1-ingestion`, `m2-extraction`, ...), merged into `main` when the milestone is done.

**Test data**

- D4. The developer writes about 15 clauses and 3 datasheets in Word or Google Docs and exports them as text-based PDFs. The M1 debug command is used to check the raw extraction before the chunker regex is written. The developer also writes both label files.
- D5. The Gemini free tier is used, and Google may use free-tier prompts to improve its products. Only synthetic documents are used. The README warns that real client documents need a paid key.

**Ingestion (F1)**

- D6. Token counts for the 450-token limit (FR1.4) are estimated as `len(text) / 4`, with no dependency and no network.

**Extraction (F2)**

- D7. One clause may yield several requirements with the same `clause_id`. For example, 5.2 "TEFC, minimum IP55" yields an enclosure `==` requirement and an IP `>=` requirement.
- D8. Compound conditions such as a duty point ("450 m3/h at 32 m TDH") are extracted with the `text` operator, so they always resolve to `NEEDS_REVIEW`.
- D9. The response schema first tries `value: float | str | list[str]`. If Gemini rejects the union, the schema sent to the LLM uses three optional fields (`value_number`, `value_text`, `value_list`), which Python merges into `Requirement.value`. The reason is recorded in the README.

**Compliance check (F3)**

- D10. One LLM call per vendor: all requirements plus the whole datasheet (with `--- PAGE n ---` markers) go in, and one `Offer` per requirement comes back. Verdicts are still decided per requirement in Python.
- D11. The prompt requires `confidence: low` when the value is inferred rather than stated, when several candidate values exist, when a table row or column looks mixed up, or when no unit is written next to the value. Otherwise `high`.
- D12. Quote matching (FR2.5 and FR3.3) normalises both texts the same way: runs of 2 or more dots and all whitespace collapse to a single space. Otherwise matching is exact and case-sensitive. No fuzzy matching.
- D13. If the evidence quote is found but on a different page than the LLM stated, the output records the page where Python actually found it. The citation correctness metric scores the page the LLM originally stated.
- D14. String comparisons (`==`, `one_of`, `includes`) apply a small alias table (e.g. `stainless steel -> SS`, `totally enclosed fan cooled -> TEFC`) and normalisation (case, whitespace), then match exactly. The table and `normalise_text()` live in `units.py`.
- D15. For `includes` and `one_of`, Python splits the offered string on `,`, `/`, `;` and "and". `Offer` keeps its current types.
- D16. IP ratings are parsed as `IPxy` in `units.py`. `>=` passes only if both digits are greater than or equal to the spec's. If the rating can't be parsed, the verdict is `NEEDS_REVIEW`.
- D17. A numeric `==` passes within a relative tolerance of 1e-6 after unit conversion, which forgives floating-point noise only.
- D18. `text` requirements still get an `Offer`, and the cell shows the evidence quote for the engineer.
- D19. Clause roll-up: sub-requirement verdicts combine into one clause verdict per vendor. Any `DEVIATES` gives `DEVIATES`. Otherwise any `NEEDS_REVIEW` gives `NEEDS_REVIEW`. Otherwise any `NOT_STATED` gives `NOT_STATED`. Only all `COMPLIES` gives `COMPLIES`. The matrix and scoring use the rolled-up verdict, and expanding a cell shows the sub-rows.

**Q&A (F4)**

- D20. The LLM returns JSON `{found, answer, citations: [{clause_id, page}]}`. Python outputs exactly `Not found in this spec.` if `found` is false, if there are no citations, or if any cited clause is not among the 5 retrieved chunks.

**LLM client**

- D21. `llm.py` makes calls one at a time. On a 429 or 503 it retries with exponential backoff (2, 4, 8, 16, 32 s, at most 5 retries), then fails with a clear error. Token counts come from response metadata and go into the run log.

**UI and export (F5)**

- D22. Results are kept in `st.session_state`, keyed by the hashes of the uploaded files. The pipeline runs only when the "Run check" button is pressed. LLM answers are not cached on disk; only embeddings are (FR4.1).
- D23. The CSV export has one row per sub-requirement and vendor, plus a `clause_status` column with the rolled-up verdict.

**Evaluation**

- D24. Extraction recall uses the distinct `clause_id`s in `verdicts.csv`. A clause counts as found if at least one requirement was extracted with that ID.
- D25. A labelled clause that was not extracted counts as a wrong verdict. Extracted clauses with no label are listed in the failures file but not scored.
- D26. The consistency metric runs only with `run_eval.py --consistency` (3 passes). Without the flag the column is left blank.
- D27. A Q&A answer is scored correct if the expected clause appears among its citations. A refusal is scored correct only if it matches the exact refusal string.
- D28. `baseline.py` returns one verdict per clause and vendor, in the same shape as `verdicts.csv`, and is scored by the same `score.py`.

## Rules for the coding agent

- Build only the milestone named in the session. Do not create files for later milestones.
- Before writing a new module, state its functions, inputs, outputs and design choices, and wait for approval.
- Use only the libraries in the stack table. Ask before adding a dependency.
- Only `llm.py` calls the LLM API.
- Never put arithmetic, unit conversion or final comparisons in a prompt.
- Never edit files in `eval/labels/` or change scoring logic to make a metric pass. Report failing rows and their likely cause instead.
- Write tests in the same session as the code they cover.
- End each session with: files changed, how to run them, test results, and any open issues.
- When there is a simpler and a more complex option, implement the simpler one and name the alternative.
