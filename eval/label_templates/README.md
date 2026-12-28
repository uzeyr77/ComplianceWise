# Label templates

Copy each file into `eval/labels/`, delete the example rows, and add rows for **your** test
documents. Only `verdicts.csv` is required; a missing file leaves that feature's metrics blank.

Write the labels from the documents **before** looking at any model output, and never change a
label to make a score pass. If a label turns out to be wrong, fix it and say why in `notes`.

Files are plain CSV (UTF-8). Put a value in double quotes if it contains a comma: `"UL, CE"`.

## requirements.csv — feature 1, spec extraction

One row per requirement you expect to be extracted from the spec.

| Column | What to write |
|---|---|
| `req_key` | A short name you invent, unique in this file, e.g. `5.2-ip`. `offers.csv` refers to it. |
| `clause_id` | Clause number as in the spec: `5.2` |
| `page` | Page the clause **starts** on (1-based) |
| `operator` | `>=` minimum, `<=` maximum, `==` exact value, `one_of` one of several allowed, `includes` must contain these items, `text` anything else (e.g. a duty point) |
| `value` | The number without unit (`110`), the text (`316 stainless steel`, `IP55`), or a list separated by `|` (`316 SS|duplex`) |
| `unit` | As in the spec (`kW`, `m3/h`, `%`); empty if none |
| `expected_confidence` | `high`, or `low` if the clause is unclear (no unit, ambiguous limit, garbled) |
| `notes` | Optional |

A clause with two requirements gets two rows with the same `clause_id` and different `req_key`s.
Rows are matched to the model's output within the clause, first by value, then in order.
A row passes only if operator, value, unit, page and confidence all match.

## offers.csv — feature 2, datasheet reading

One row per requirement and vendor: what that datasheet states for the requirement.

| Column | What to write |
|---|---|
| `req_key` | The `req_key` from `requirements.csv` |
| `vendor` | Vendor name = datasheet file name without `.pdf`, `_` and `-` read as spaces (`Vendor_A.pdf` → `Vendor A`). Case does not matter. |
| `value` | The value **as written in the datasheet**, without its unit (`150`, `304 SS`, `UL, CE`), or `NOT_STATED` |
| `unit` | As written in the datasheet (`HP`, not converted); empty if none |
| `page` | Datasheet page where the value is; empty for `NOT_STATED` |
| `expected_confidence` | `high`, or `low` if the value is unclear (no unit, two conflicting values, jumbled table) |
| `notes` | Optional |

Units match in any spelling of the same unit (`m3/h` = `m³/h`), and numbers match numerically
(`110` = `110.0`). Lists match as sets (`UL, CE` = `CE, UL`).

## verdicts.csv — feature 3, comparison

One row per clause and vendor: the verdict the matrix cell should show.

| Column | What to write |
|---|---|
| `clause_id` | Clause number |
| `vendor` | As in `offers.csv` |
| `expected_verdict` | `COMPLIES`, `DEVIATES`, `NOT_STATED` or `NEEDS_REVIEW` |
| `notes` | Optional, e.g. the reasoning |

For a clause with several requirements, give the combined verdict: any DEVIATES → DEVIATES,
else any NEEDS_REVIEW → NEEDS_REVIEW, else any NOT_STATED → NOT_STATED, else COMPLIES.
Anything low confidence (spec or datasheet) and duty points are NEEDS_REVIEW.

## qa.csv — feature 4, questions

| Column | What to write |
|---|---|
| `question` | The question as a user would type it |
| `expected_clause` | The clause that answers it, or `NOT_FOUND` if the spec does not answer it |

An answerable question passes if the answer cites that clause. A `NOT_FOUND` question passes only
if the answer is exactly `Not found in this spec.`
