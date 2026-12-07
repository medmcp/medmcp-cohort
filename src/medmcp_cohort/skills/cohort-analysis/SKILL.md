---
name: cohort-analysis
description: >
  Assemble a clinical cohort from tabular data (clinical scores, demographics):
  ingest it, merge, join, combine or pivot tables and compute new columns
  (transform_table: ratios, per-patient counts, days between dates, pairing two
  time points, matching clinical visits to scan dates), derive per-subject EDSS
  follow-up, time to an EDSS milestone, confirmed disability accrual and PIRA/RAW
  (ms_disability_events), merge imaging biomarkers (e.g. lesion volumes from masks), select
  patients by inclusion/exclusion criteria, plan a batch roll-out, and export the
  cohort as a CSV (and its imaging folders). Selecting and assembling only: every
  test, model, Table 1 or figure is a medmcp-stats tool on the exported CSV.
  The cohort is carried between tool calls as an AnnData `.h5ad` file.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

Questions about an imaging folder itself — what is in it, sessions and dates,
sequences, orientation, which series to take — belong to the `dataset-overview`
skill (`index_dataset`, `summarize_dataset`, `select_series`), not to this one.

## Which tool first

The MedMCP core leaves the choice of tool to this skill: use the tool, not the
shell. `bash` and `python` in this environment cannot read `.h5ad` or NIfTI, so
those calls just fail, and a tool call is recorded and replayable.

| The user wants | Call |
|---|---|
| An overview of a clinical table (how many patients, age, sex, EDSS, missing values) | medmcp-stats `describe_table` on the file as it is: it reads `;`-separated exports, decimal commas and title rows. Do not `cat` it or parse it with Python first. |
| To turn a table into a cohort (to filter, merge or model it) | `ingest_table`. **Start here** for cohort work; do not `ls`/`cat`/`python` for an `.h5ad` first. |
| Lesion volumes from masks | `extract_lesion_volume`, then `merge_biomarkers` |
| To filter a cohort (sex, age, …) | `define_cohort`, not pandas or `awk` |
| To merge, join, combine, reshape or pivot tables, or compute a new column, before a merge or a test: many per-file tables (one `.cfg`/CSV/MAF per patient), long → wide (volumes per label or per time point → one row per case), a ratio or difference of two columns (e.g. an ejection fraction from two volumes), days between dates, any/count per patient (e.g. mutations per patient), a join of two tables | `transform_table`, not a script (see below). This includes the volume tables tptbox `label_statistics_cohort` writes. |
| To match clinical visits, ratings or treatments to scan dates (nearest visit within N days, last before, first after), or to exclude scans with an event shortly before them (e.g. steroids within 30 days) | `transform_table` join with `left_date`/`right_date` (see "Longitudinal outcomes") |
| Time to an EDSS milestone (e.g. EDSS 6.0), time to confirmed disability accrual / PIRA / RAW, baseline EDSS, visits and gaps per subject from a long EDSS table | `ms_disability_events` (`cda=True` for CDA/PIRA/RAW), then medmcp-stats `survival_analysis` |
| To find or loop a per-subject imaging file across many subjects | `plan_batch`, not `find` or a bash loop; flagged as ambiguous across timepoint folders → re-run with `session="<timepoint>"`, do not switch to bash |
| Any test, model, Table 1 or figure on the cohort | `export_cohort` without `scans_dir`, then the medmcp-stats tool on its `clinical_path` |
| A sub-cohort copied into a folder | `export_cohort` with `scans_dir` |
| What is in an imaging folder, or which series to take | the `dataset-overview` skill |

Never write a Python script to select, filter or sort a cohort. If the tools
cannot do what is needed, say so and ask the user.

## Which stack

- **This stack selects and assembles data**: datasets and series, the clinical
  table, merged biomarkers, the sub-cohort, the exported CSV and imaging folders.
- **medmcp-stats computes every statistic, table and figure**: `describe_table`
  (missingness, data quality), `table_one` (Table 1), `compare_groups`,
  `correlate`, `contingency_test`, `regress` (OLS, logistic, ordinal, mixed),
  `survival_analysis` (Kaplan-Meier, log-rank, Cox), `impute`, `adjust_pvalues`,
  `forest_plot`, `make_figure`. Nothing in this stack tests, models or plots.
- The hand-off is `export_cohort` without `scans_dir`: pass its `clinical_path`
  as `table_path`. A clinical table that needs no merging or selection goes to
  medmcp-stats directly, without ingesting it here.

## Workflow

The canonical object is an AnnData `.h5ad` file (patients = observations,
variables = clinical/demographic/biomarker columns) written to the workspace.
Each tool reads an `.h5ad`, performs one operation, and writes a new `.h5ad`
(plus any figure/CSV). Pass the output path of one step as the input of the next.

**Where files go** (MedMCP's file convention): leave `output_dir` out and every
tool writes to `results/medmcp/cohort/` in the workspace, each file with a
`.json` sidecar saying what made it: `<table>.h5ad` (ingest),
`<cohort>_merged.h5ad`, `<cohort>_filtered.h5ad` with `_flow.json` and
`_flow-figure.png`, `<cohort>_clinical.csv` (export without scans),
`<cohort>_export/` (export with scans: `clinical.csv` + the scan folders),
`<cohort>_batch_plan.csv`, `<masks folder>_lesion_volumes.csv`,
`<first input>_transformed.csv`. A folder the user names (`output_dir`) or a file
(`transform_table`'s `output_path`) is used as given. Always pass on the paths a
result returns; never guess them.
The `.h5ad` is for this stack only; medmcp-stats reads the exported CSV.

1. **Ingest** the clinical CSV (EDSS, age, sex, demographics) into an `.h5ad`.
2. **Merge biomarkers** (e.g. lesion volumes from `extract_lesion_volume`, which
   by default finds the masks MedMCP's segmentation stacks wrote beside each FLAIR,
   `*_label-lesion_desc-<method>_mask.nii.gz`; with two methods per patient pass
   `mask_glob` naming one, e.g. `"*_label-lesion_desc-lstai_mask.nii.gz"`; or a
   segmentation stack) onto the patient rows by the subject/session ID key.
3. **Define / subset the cohort** — to restrict it (e.g. "females aged 40-50"),
   call `define_cohort` with structured criteria; do **not** hand-write pandas. It
   returns a filtered `.h5ad` + a per-criterion flow (CONSORT counts). Example:
   `filters=[{"variable": "Age", "op": "between", "value": [40, 50]},
   {"variable": "Sex", "op": "==", "value": "F"}]`. Ops:
   `==, !=, >, >=, <, <=, in, between` (`in`/`between` take a list value).
   `define_cohort` also writes `flow_path`. For the paper's participant flow
   diagram — offer it once the cohort is final, before the analysis — call
   `flow_diagram` with the `select_series` flow first (if the images were
   selected), then exclusion lists (failed QC, failed segmentation) and this
   `flow_path`, in the order they happened. Counts come from the files only.
4. **Hand off to medmcp-stats** for every statistic, table and figure: call
   `export_cohort` without `scans_dir` and pass the returned `clinical_path` as
   `table_path`. The CSV holds every clinical and merged column of the cohort's
   rows, so export after merging and subsetting. Then, by question:
   - missingness / data quality → `describe_table`; Table 1 → `table_one`
     (`groupby`, skewed or ordinal variables in `nonnormal`);
   - group differences → `compare_groups`; associations → `correlate` (Spearman
     for EDSS); categorical × categorical → `contingency_test`;
   - adjusting for confounders → `regress` (`ordinal` for EDSS, `mixedlm` with
     `subject` for longitudinal repeated measures);
   - time to event (e.g. time to EDSS progression) → `survival_analysis`
     (Kaplan-Meier by `groups`; Cox hazard ratios with `covariates`);
   - missing values → `impute` (only when the user agrees), then analyse its
     `imputed_path`;
   - figures → `make_figure`, `forest_plot`.
5. **Materialize a sub-cohort as a directory** (e.g. "create a cohort of X and copy
   them into a folder") with `export_cohort` — it writes the *filtered* clinical CSV
   and copies the matching imaging folders (pass `scans_dir`). Do **not** hand-copy
   files with bash; the tool filters the CSV and id-resolves the imaging for you.

## Reshaping tables (transform_table)

When a table is not yet in the shape the next tool needs, call `transform_table`
with steps instead of writing Python, awk or a bash loop. It reads one file or a
glob (per-patient `Info.cfg`, one mutation `.maf.gz` per sample, a JSON list of
records) and writes one CSV plus a JSON log of every step. Typical chains:

- **Volumes per label → one row per case**: a segmentation tool's long table
  (case, label, volume) → `pivot` (index case, columns label, values volume) →
  `derive` a ratio, e.g. `{"column": "lesion_share", "expression": "lesion / organ"}`
  → `merge_biomarkers` onto the cohort.
- **Mutations per patient**: glob of MAF files → `derive` the patient id
  (`substr(Tumor_Sample_Barcode, 0, 12)` or `extract(col, "regex (group)")`) →
  `aggregate` by patient with `{"func": "any", "where": {"column":
  "Hugo_Symbol", "op": "==", "value": "<GENE>"}}` → `join` the clinical table.
  If the clinical table has several rows per patient, add `"reduce": "first"`
  to the join step.
- **Per-subject metadata files**: glob `*/Info.cfg` → one row per file, with the
  folder in `source_folder` → `join` onto the volumes by case id.
- **A join key the other table lacks** (a manifest naming files, a code holding
  the id): give the join step its own `"steps"`, run on the other table first,
  e.g. `[{"op": "derive", "column": "patient", "expression": "split(cases, ';', 0)"}]`.
- **Dates and intervals**: `days_between(start, end)` (in days; `/ 365.25` for
  years), `parse_date(col, "%Y%m%d")`, `add_days`, `year`; e.g. time from the
  first scan per subject: `aggregate` min date by subject, `join` it back, then
  `derive` `days_between(first_scan, scan_date)`.

Worked example, a ratio from two time points (e.g. an ejection fraction from
end-diastolic and end-systolic masks). `label_statistics_cohort` (tptbox)
writes one row per case and label with `mm3`; its `label` column is text,
because each case also has an `all` row:

1. `filter` `{"column": "label", "op": "!=", "value": "all"}`.
2. `derive` the subject and the frame from the case id, e.g.
   `split(case_id, '_', 0)` and `number(extract(case_id, 'frame(\\d+)'))`.
3. `join` the per-subject metadata files (`"table": "<dir>/*/Info.cfg"`,
   `"left_on": "subject"`, `"right_on": "source_folder"`) to get each subject's
   end-diastolic frame `ED`.
4. `derive` `{"column": "phase", "expression": "if_else(frame == number(ED), 'ED', 'ES')"}`.
5. `pivot` index `subject`, columns `[phase, label]`, values `mm3`, giving
   columns like `ED_3`, `ES_3`.
6. `derive` `{"column": "ef", "expression": "(ED_3 - ES_3) / ED_3"}`, then pass
   the CSV to medmcp-stats (`compare_groups`, `make_figure`).

It never computes statistics; pass its CSV to medmcp-stats. If a step does not
do what is needed, change the step and call again (`overwrite=True`); do not
switch to a script. Name columns with spaces, dots or dashes in backticks in
expressions.

## Longitudinal outcomes (baseline scan → events → survival)

For "does baseline lesion volume predict reaching EDSS 6.0, adjusted for age,
sex, …": one row per subject with the baseline scan, its covariates and the
time to the event, then `survival_analysis`. Each step is a tool call:

1. **Baseline scan per subject**: from the scan table (or `index_dataset`'s
   sessions), keep the eligible scans with `transform_table` `filter`, then
   take the earliest per subject (`sort` by date, `aggregate` by subject with
   `{"func": "first", "column": "scan_date"}`).
2. **Exclusions near the scan**: e.g. corticosteroids within 30 days before
   it: `join` the treatment table with `"left_date": "scan_date",
   "right_date": "steroid_date", "direction": "before", "within_days": 30`,
   then `filter` `steroid_date_days` `is_null`. Report how many rows it removed.
3. **Covariates at baseline**: `join` the clinical table by subject and
   nearest date (`"direction": "nearest", "within_days": 90`, or `before` for
   "last value before the scan"). Say how many found no match within the window
   (it is in the step notes) and the largest distance; ask before widening it.
4. **Events**: `ms_disability_events` with the visits table, the baseline
   table from step 1 (`baseline_path`, `baseline_date_column`) and the milestone
   (`milestone_edss`, e.g. 6.0). Put the study's rules into
   `min_followup_visits` (e.g. 2), `max_gap_days` (730 for "a visit at least
   every two years") and `min_followup_days` (182 for six months); nobody is
   dropped, `eligible` and `excluded_reason` say who fails which rule. The event
   is the first visit at or above the milestone, not confirmed at a later
   visit; say so.
   For confirmed disability accrual (CDA), PIRA and RAW pass `cda=True` and the
   relapses table (`relapses_path`, `relapse_date_column`): the R package msprog
   computes them (roving baseline by default, `cda_baseline="fixed"` as an
   option; confirmation `confirmation_days`, default 182; a visit from
   `relapse_window_before_days` (30) before to `relapse_window_after_days` (90)
   after a relapse onset is relapse-associated). Put the study's numbers in
   these arguments, and "two EDSS visits six months apart" in
   `min_visits_apart_days=182`. Report `cda_type` "undefined" (confirmation
   visit near a relapse) as its own count; do not fold it into RAW or PIRA
   without asking. Hand off `cda_time_days`/`cda_event` or
   `pira_time_days`/`pira_event`.
5. **Join** the covariates (steps 1–3) onto the events table by subject with
   `transform_table`, and lesion volumes with a plain `join`.
6. **Hand off**: medmcp-stats `survival_analysis` with `duration="time_days"`
   (or `time_years`, with `time_unit`), `event="event"`, `where=["eligible == 1"]`
   and the covariates. Report the eligible n and events from step 4.

Show the user the counts of every step (rows matched, unmatched, excluded and
why) before the analysis; never subject identifiers or dates.

## Rolling a pipeline over a whole cohort (batch)

When the user wants the *same* per-subject pipeline applied to **many** subjects
or sessions (e.g. "segment lesions for every patient, then correlate to EDSS"),
do **not** hand-write a bash loop and do **not** try to iterate the tool call
yourself one subject at a time.

**Images in an indexed folder (DICOM / NIfTI / BIDS):** select with
`select_series`; if the pipeline reads several series per session (T1 +
T1+contrast + FLAIR), call `review_selection(manifest_path, roles)`, show the
table and stop (never confirm in the same turn as the review); get the user's
decision for every `needs_decision` / `multiple_stations` row, then
`confirm_selection(review_path, user_reply=<their reply, verbatim>, overrides)`
and roll out over its `confirmed_path` only (see the `dataset-overview` skill). Never roll out a
multi-input pipeline over the `select_series` manifest. Never call a list
confirmed, final or done before `confirm_selection`, and never copy or process
images from an unconfirmed selection.

**Files matched by name next to a cohort table:** plan with `plan_batch`:

1. **Plan the roll-out first with `plan_batch`.** Pass the cohort `.h5ad`, the
   `scans_dir`, and an `inputs` map of role → glob (e.g. `{"flair":
   "*FLAIR*.nii.gz", "mask": "*MASK*.nii.gz"}`). It id-resolves every subject
   (and session) to its imaging folder, globs each role, and writes a reviewable
   `<cohort>_batch_plan.csv` (`plan_path`) — the input→output manifest, one row
   per map unit. Masks and registered images MedMCP tools wrote beside the scans
   (`*_desc-<method>*`) are not matched unless the glob names `desc-`
   (e.g. `{"mask": "*_label-lesion_desc-lstai_mask.nii.gz"}`).
2. **Escalate before executing.** Naming can differ between subjects, and the
   deterministic roll-out has no LLM to adapt. If `needs_confirmation` is true,
   **stop**: show the flagged rows (`missing`/`ambiguous`) and their reasons, and
   ask the user to supply an `id_pattern`/`session_pattern`, edit the plan CSV,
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
5. Tables may have a header below a title row, or arrive as `.xlsx` or legacy
   `.xls`. Inspect first; pass the correct `header_row` rather than assuming the
   first line, and `sheet` when the data is not on a workbook's first sheet.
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

- **Workspace confinement**: outputs go to `results/medmcp/cohort/` in the
  workspace, or to the `output_dir` the user named. Never write elsewhere, and
  never into a dataset folder.
- **Pass `tell_the_user` on**: say every line of a result's `tell_the_user` first.
- **No statistics here.** Do not compute summaries, tests or models with bash or
  python on the `.h5ad` or the CSV; export and use the medmcp-stats tool, which
  records the method and n for the paper.
- **EDSS is ordinal and non-linear** — when handing off, prefer Spearman / ordinal
  regression over Pearson / OLS. **Lesion volume is right-skewed** — mention it
  when proposing the test; the user decides.
- **No PHI in responses**: never log or display patient identifiers. Describe the
  cohort by aggregate characteristics (N, group sizes, summary stats) only.
- **Not for clinical use**: research software. Flag clearly if a clinical decision
  context is described.
- **Errors**: report and stop; do not retry with modified inputs without asking.
