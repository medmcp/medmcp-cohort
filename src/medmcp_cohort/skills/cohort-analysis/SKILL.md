---
name: cohort-analysis
description: >
  Assemble a clinical cohort from tabular data (clinical scores, demographics),
  merge imaging biomarkers (e.g. lesion volumes), describe it, and model it
  (regression, survival). Group comparisons, correlations and figures are done
  in medmcp-stats on the CSV that export_cohort writes.
  ehrapy-first: the cohort is carried between tool calls as an AnnData `.h5ad`
  file in the workspace.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

Questions about an imaging folder itself — what is in it, sessions and dates,
sequences, orientation, which series to take — belong to the `dataset-overview`
skill (`index_dataset`, `summarize_dataset`, `select_series`), not to this one.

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
4. **Define / subset the cohort** — to restrict it (e.g. "females aged 40-50"),
   call `define_cohort` with structured criteria; do **not** hand-write pandas. It
   returns a filtered `.h5ad` + a per-criterion flow (CONSORT counts). Example:
   `filters=[{"variable": "Age", "op": "between", "value": [40, 50]},
   {"variable": "Sex", "op": "==", "value": "F"}]`. Ops:
   `==, !=, >, >=, <, <=, in, between` (`in`/`between` take a list value).
5. **Characterize** — `summarize_cohort` for a Table 1 (optionally `groupby`).
6. **Model** — pick the tool to the question:
   - `regress` — a multivariable model adjusting for confounders (`model="ordinal"`
     for EDSS; `mixedlm` + `groups` for longitudinal repeated measures).
   - `survival` — time-to-event (e.g. time-to-EDSS-progression): Kaplan-Meier
     (per `groups`, with a log-rank test) or Cox hazard ratios. Needs a `duration`
     column and a 0/1 `event` column.
   The method/model is always an explicit parameter the user approves; the tool
   never picks silently.
7. **Hand off to medmcp-stats** for group comparisons (t-test, ANOVA,
   Mann-Whitney, ...), correlations and publication figures: call `export_cohort`
   without `scans_dir` and pass the returned `clinical_path` as `table_path` to
   the stats tools (`describe_table`, `compare_groups`, `correlate`,
   `contingency_test`, `make_figure`). The CSV holds every clinical, merged and
   imputed column, so do this after merging, imputing and subsetting.
8. **Materialize a sub-cohort as a directory** (e.g. "create a cohort of X and copy
   them into a folder") with `export_cohort` — it writes the *filtered* clinical CSV
   and copies the matching imaging folders (pass `scans_dir`). Do **not** hand-copy
   files with bash; the tool filters the CSV and id-resolves the imaging for you.

## Rolling a pipeline over a whole cohort (batch)

When the user wants the *same* per-subject pipeline applied to **many** subjects
or sessions (e.g. "segment lesions for every patient, then correlate to EDSS"),
do **not** hand-write a bash loop and do **not** try to iterate the tool call
yourself one subject at a time. Instead:

1. **Plan the roll-out first with `plan_batch`.** Pass the cohort `.h5ad`, the
   `scans_dir`, and an `inputs` map of role → glob (e.g. `{"flair":
   "*FLAIR*.nii.gz", "mask": "*MASK*.nii.gz"}`). It id-resolves every subject
   (and session) to its imaging folder, globs each role, and writes a reviewable
   `batch_plan.csv` — the input→output manifest, one row per map unit.
2. **Escalate before executing.** Naming can differ between subjects, and the
   deterministic roll-out has no LLM to adapt. If `needs_confirmation` is true,
   **stop**: show the flagged rows (`missing`/`ambiguous`) and their reasons, and
   ask the user to supply an `id_pattern`/`session_pattern`, edit `batch_plan.csv`,
   or exclude those rows. Never roll out over a cohort with unresolved items.
   - **Longitudinal imaging (the common flag):** if reasons say a role matches
     files across several sub-folders (e.g. `T1`, `T2` timepoints), the imaging is
     longitudinal but the cohort is cross-sectional. Do **not** hand-craft globs in
     bash — re-run `plan_batch` with `session="<timepoint>"` (e.g. `session="T1"`)
     to scope each subject to one timepoint folder. Watch the file naming: a file
     like `P12_T1_T1.nii.gz` has the modality (`T1`-weighted) *and* the session
     (`T1`) in the name, so `session="T1"` + `inputs={"t1": "*_T1.nii.gz"}` resolves
     cleanly once scoped to the folder.
3. **Roll out only once every unit is `ok`** (or the user approves the plan) — the
   manifest then drives one deterministic run per row.

The single-subject analysis is the *prototype*; `plan_batch` is how it scales to
the cohort without improvised file shuffling.

## Joining across datasets (id conventions)

Subject ids are spelled differently in every dataset — clinical `1` vs imaging
`Patient-1` vs `1-Flair.nii`; `sub-001_ses-02` (BIDS); `BraTS20_Training_001`.
Do **not** hardcode or hand-configure a convention. The stack infers the
correspondence from the data (it tries several extraction strategies and keeps
the one yielding a clean 1:1 match) — but it is **not** expected to handle every
convention silently. There is a human in the loop: auto-resolve the easy cases,
and **escalate the rest to the user**.

1. Pass the two id sources as-is; let resolution run automatically.
2. **Always show the user the `sample_mapping` and `id_strategy`** (e.g.
   `1 -> Patient-1` via `longest_int`) and briefly confirm it looks right before
   analysing — even at 100% coverage.
3. If `needs_confirmation` is true (coverage < 100% or ambiguous), **stop and
   ask**: present the unmatched ids and how they differ. Never silently drop or
   guess a mapping.
4. If the user states the convention (e.g. "the subject is the number after
   `sub-`"), pass it back as `id_pattern` (a regex like `sub-(?P<subject>\d+)`)
   and re-run — don't try to encode it in the data.
5. Tables may have a header below a title row, or arrive as `.xlsx`. Inspect
   first; pass the correct `header_row` rather than assuming the first line.
6. **Longitudinal (subject + session):** when there are several masks per subject
   (timepoints), pass `session_pattern` (e.g. `study(?P<session>\d+)` or
   `ses-(?P<session>\w+)`) to `extract_lesion_volume`, ingest the clinical table
   with `session_col`, and merge with `session_column`. Subject and session
   conventions are reconciled independently. Without a session pattern, a second
   mask per subject is an explicit error telling you to supply one.
7. Some datasets put the id only in the folder tree (not the filename), or hide it
   entirely; if you can't form a clean per-subject(-session) table, describe what
   you see and ask the user how to proceed.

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
