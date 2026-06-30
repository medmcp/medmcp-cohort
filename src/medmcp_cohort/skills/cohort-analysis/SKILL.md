---
name: cohort-analysis
description: >
  Assemble a clinical cohort from tabular data (clinical scores, demographics),
  stratify it by imaging biomarkers (e.g. lesion volumes), and test associations.
  ehrapy-first: the cohort is carried between tool calls as an AnnData `.h5ad`
  file in the workspace.
license: Apache-2.0
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

## Workflow

The canonical object is an AnnData `.h5ad` file (patients = observations,
variables = clinical/demographic/biomarker columns) written to the workspace.
Each tool reads an `.h5ad`, performs one operation, and writes a new `.h5ad`
(plus any figure/CSV). Pass the output path of one step as the input of the next.

1. **Ingest** the clinical CSV (EDSS, age, sex, demographics) into an `.h5ad`.
2. **Merge biomarkers** (e.g. lesion volumes from a segmentation stack) onto the
   patient rows by the subject/session ID key.
3. **QC report** — review missingness, variable types, and ranges. The report
   includes *advisories* (e.g. "EDSS is ordinal → Spearman, not Pearson"); these
   are recommendations, not decisions.
4. **Define the cohort** — apply inclusion/exclusion criteria. This emits a
   CohortTracker flow diagram + a Table 1.
5. **Analyze** — correlation, regression, or survival. The statistical method is
   always an explicit parameter the user approves; the tool never picks silently.
6. **Plot** results to the workspace as needed.

## Joining across datasets (id conventions)

Subject ids are spelled differently in every dataset — clinical `1` vs imaging
`Patient-1` vs `1-Flair.nii`; `sub-001_ses-02` (BIDS); `BraTS20_Training_001`.
Do **not** hardcode or hand-configure a convention. The stack infers the
correspondence from the data (it tries several extraction strategies and keeps
the one yielding a clean 1:1 match). When merging:

1. Pass the two id sources as-is; let resolution run automatically.
2. **Always report the match coverage and the chosen strategy to the user.**
3. If coverage is below 100% or the result is flagged ambiguous, stop and ask —
   surface the unmatched ids; never silently drop or guess a mapping.
4. Tables may have a header below a title row, or arrive as `.xlsx`. Inspect
   first; pass the correct `header_row` rather than assuming the first line.

## Gotchas

- **Workspace confinement**: every output path must be within the `output_dir`
  passed by the agent. Never write outside it.
- **The user chooses the test, not the tool.** `method`/`model` are explicit
  parameters surfaced at the approval gate. Use the QC advisory to *propose* a
  sensible default (Spearman for ordinal/skewed data), but let the user decide.
- **EDSS is ordinal and non-linear** — prefer Spearman / ordinal regression over
  Pearson / OLS. **Lesion volume is right-skewed** — consider log-transform or
  non-parametric tests.
- **Multiple comparisons**: when running many associations, apply FDR correction.
- **No PHI in responses**: never log or display patient identifiers. Describe the
  cohort by aggregate characteristics (N, group sizes, summary stats) only.
- **Not for clinical use**: research software. Flag clearly if a clinical decision
  context is described.
- **Errors**: report and stop; do not retry with modified inputs without asking.
