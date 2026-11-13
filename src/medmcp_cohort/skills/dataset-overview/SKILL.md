---
name: dataset-overview
description: >
  Answer any question about what an imaging folder contains — what is in this
  folder, how many subjects / patients / sessions / timepoints / visits, on which
  dates, how far apart the sessions are, which sequences (T1, T2, FLAIR, DWI, CT
  ...), with or without contrast, in which orientation (axial, coronal,
  sagittal), which scans are missing — and select / filter series ("only the
  coronal ones", "T1 with contrast and FLAIR in one session"). Works on DICOM,
  NIfTI and BIDS folders through one table with a row per series.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

## Rule

For ANY question about a folder's contents, sessions, dates, sequences,
orientation, contrast or selection:

1. `index_dataset(dataset_dir)` — once per folder.
2. `summarize_dataset(index_path)` and/or `select_series(index_path, criteria)`.

Never answer these by listing folders, reading headers or JSON sidecars, or
writing a script (`ls`, `find`, `cat`, Python, nibabel, pydicom). The tools read
every header deterministically; a hand-written loop is how wrong tables get
shown. If the tools cannot answer, say so and ask — do not fall back to a script.

## Which tool for which question

| The user asks | Call |
|---|---|
| "What is in this folder?" / "How many subjects, sessions, timepoints?" | `index_dataset`, report its counts |
| "Which sequences are there?" / "How many coronal / axial / sagittal?" | `index_dataset` (`sequences`, `planes`) |
| "How far apart are the sessions?" / "Time between session 1 and 2?" / "Follow-up interval?" | `summarize_dataset` → `interval_days_*`, `intervals_path` |
| "Which sessions does each subject have, and when?" | `summarize_dataset` → `sessions_path` |
| "Who has which scans?" / "What is missing?" | `summarize_dataset(require=[...])` → `availability_path`, `missing_path` |
| "Only the coronal ones" / "only FLAIR" / "only the first session" | `select_series` |
| "Who has T1 with contrast and FLAIR in one session?" | `select_series` with `require_in_session` |

`summarize_dataset` and `select_series` accept the dataset folder in place of
`index_path` once the folder has been indexed. If `<dataset_dir>/.medmcp/dataset_summary.json`
already exists and the folder has not changed since (`newest_mtime`), the index
is current and need not be rebuilt.

## Worked examples

"Here is the folder /data/study — what's in it?"

```
index_dataset(dataset_dir="/data/study")
```

"What is the time between sessions? Please output a table."

```
summarize_dataset(index_path="/data/study")
```

Report `interval_days_by_session_pair` exactly as returned and give
`intervals_path` as the table.

"Select only the coronal series."

```
select_series(index_path="/data/study", criteria={"plane": ["coronal"]})
```

"Which subjects have both a T1 with contrast and a FLAIR in the same session?"

```
select_series(index_path="/data/study",
              criteria={"require_in_session": ["T1+contrast", "FLAIR"]})
```

Other criteria: `sequence`, `contrast` (`"yes"`/`"no"`), `modality`, `is_3d`,
`min_slice_thickness_mm` / `max_slice_thickness_mm`, `session_index` (1 = first
session), `subjects`, `include_localizers`, `include_derived`, `unknown_policy`.

## Reporting

- **Unknown is an answer.** `unknown` sequence, plane or contrast means the
  headers do not say; report it as unknown with its count. Never fill it in from
  a file name or from what is usual.
- **No contrast tag is not "no contrast".** Only series with `contrast = yes`
  count as enhanced; say how many are unknown.
- **No dates, no interval.** If `intervals_available` is false, say the time
  between sessions cannot be determined and repeat `interval_note`, which names
  where dates could come from (clinical table, sidecars). Never estimate.
- **Numbers come from the tools.** Quote counts and statistics as returned; do
  not add, average or convert them yourself.
- **Say what was left out.** `select_series` drops localizers and derived series
  (reformats such as coronal MPRs, maps, masks) by default and drops unknown
  values. Report `dropped_as_unknown` and
  `n_matching_if_localizers_and_derived_included`, and offer the re-run with
  `include_derived` / `include_localizers` / `unknown_policy`.
- **Low confidence is flagged.** Mention `n_low_confidence_sequence`; the index
  column `sequence_evidence` says why each label was given.
- **Tables are files.** Point to the CSV paths; show previews only as "first rows".
- **Be brief.** State the answer and the table path; do not narrate the steps.

## Gotchas

- Sessions are study dates for DICOM and `ses-*` labels (or timepoint folders)
  for BIDS/NIfTI. De-identified dates are usually shifted but consistent, so
  intervals are valid even when the calendar dates are not.
- Placeholder dates (year 1925 or earlier, e.g. `1900-01-01`) are ignored.
- `oblique` means the slice normal is more than 30° from every anatomical axis.
  An isotropic 3D NIfTI without sidecar has plane `unknown`.
- Outputs go to `<dataset_dir>/.medmcp/` unless `output_dir` is given; pass
  `output_dir` when the dataset folder is read-only.
- After selecting, hand `selection_path` (the manifest CSV) to the pipeline or
  batch step; do not copy or loop over files by shell.
