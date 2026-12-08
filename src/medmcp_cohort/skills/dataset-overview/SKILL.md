---
name: dataset-overview
description: >
  Answer any question about what an imaging folder contains — what is in this
  folder, how many subjects / patients / sessions / timepoints / visits, on which
  dates, how far apart the sessions are, which sequences (T1, T2, FLAIR, DWI, CT
  ...), with or without contrast, in which orientation (axial, coronal,
  sagittal), which scans are missing — and select / filter series ("only the
  coronal ones", "T1 with contrast and FLAIR in one session"), review and
  confirm one series per input before a multi-input pipeline roll-out ("pick
  the T1, T1+contrast and FLAIR for every session"), then draw the participant
  flow diagram (CONSORT / STARD) of that selection. Works on DICOM,
  NIfTI, BIDS, MetaImage and NRRD folders through one table with a row per series.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

This stack selects and assembles data (which series, which patients). Any test,
model, Table 1 or figure on a clinical table — including the tables this index
finds next to the images — is a medmcp-stats tool (`describe_table`, `table_one`,
`compare_groups`, `regress`, `survival_analysis`, `make_figure`).

## Rule

For ANY question about a folder's contents, sessions, dates, sequences,
orientation, contrast or selection:

1. `index_dataset(dataset_dir)` — once per folder.
2. `summarize_dataset(index_path)` and/or `select_series(index_path, criteria)` —
   one call each. Each result is complete; do not repeat the call, and do not
   open or reformat the CSV files it wrote.

**Which series per session = select → review → stop.** "Pick one T2 per
session", "which DWI would you use for each session", "the T1c and FLAIR for
every visit" are answered by `select_series` and then `review_selection` (its
`next_step` gives the exact call), never by `query_index` tables or by reading
the `select_series` manifest. Show the review, ask its `questions`, end your
turn.

**Nothing is confirmed until `confirm_selection` returns `confirmed_path`.**
Run `review_selection`, show its open questions to the user, then call
`confirm_selection` with the user's reply. Before that, never call a list
confirmed, final, done, ready or "Bestätigt", and never copy (`cp`, `write_file`)
or process images from the selection.

**Relay the tools' questions.** When a result has `questions` (a filter that
left sessions without a match — a description without the text asked for, only
a reformat under `exclude_derived`, a series only in another plane — or review
rows to decide), ask each one with its options and the affected ids, then wait.
Never pick an answer yourself.

Never answer these by listing folders, reading headers or JSON sidecars, or
writing a script (`ls`, `find`, `cat`, Python, nibabel, pydicom). The tools read
every header deterministically; a hand-written loop is how wrong tables get
shown. If the tools cannot answer, say so and ask — do not fall back to a script.

Whether a mask or segmentation fits its image ("which of these masks can I
use?") is not a contents question: `qc_segmentation` (medmcp-tptbox) checks
it; see the `dataset-audit` skill.

**A folder that already has a table of its scans.** When the chat context says
so (the MedMCP core quotes the folder's `dataset_summary.json` description),
do not index it again: call `summarize_dataset`, `select_series`, `query_index`
or `check_dataset` with the folder as `index_path`. When it says the folder
holds scans but has no table yet, call `index_dataset` first.

**Never read the index files.** `.medmcp/series_index.csv`,
`dataset_summary.json`, `tables.csv` and the other files the tools write are
read by the tools, not by you (`cat`, `head`, `jq`, `grep`, `awk`, pandas). Ask
the tool for what you need.

**Never compute dates, intervals or counts yourself.** Time between sessions,
follow-up, sessions per subject and how many have a scan come from
`summarize_dataset` (`interval_days_*`, `sessions_path`, `availability_path`);
other counts from `query_index`. If no tool gives the number, say so.

**Always pass the `tell_the_user` lines on.** Every result leads with up to five
short findings (a study stored twice, b-values to split, partial coverage, a name
the geometry contradicts). Say each one in your answer, first; never drop one.

**A truncated tool result is re-requested, never parsed.** If a result was cut
off in your context, call the tool again with a narrower request (`collection=`,
`subjects=`, a `require` list, `group_by`, one `sequence`) — never read the
saved result JSON or the `.medmcp/*.csv` files with `bash`, `jq`, `grep`, `awk`
or Python.

**A stale index is rebuilt, not used.** The query tools rebuild an out-of-date
index themselves (up to 20,000 files) and say so in `notice`: say that sentence
first, then answer from that result. A larger folder is refused with the exact
`index_dataset(...)` call: run it, then repeat your call. Either way the old
index and everything made from it (summaries, checks, selections, reviews,
confirmations) are moved to `.medmcp/archive/<time>_<what>/`. **Never read, list
or quote anything in an `archive` folder**, and never answer from an earlier
run's `.medmcp` files: results come from the tool you call now. When a result's
`notice` says an earlier selection, review or confirmation of the same name was
archived, say so; only the new one counts.

## Which tool for which question

| The user asks | Call |
|---|---|
| "What is in this folder?" / "How many subjects, sessions, timepoints?" | `index_dataset`, report its counts |
| "Which sequences are there?" / "How many coronal / axial / sagittal?" | `index_dataset` (`sequences`, `planes`) |
| "How far apart are the sessions?" / "Time between session 1 and 2?" / "Follow-up interval?" | `summarize_dataset` → `interval_days_*`, `intervals_path` |
| "Which sessions does each subject have, and when?" | `summarize_dataset` → `sessions_path` |
| "Who has which scans?" / "What is missing?" | `summarize_dataset(require=[...])` → `availability_path`, `missing_path` |
| "How many subjects in the cross-sectional part?" (folder with several collections) | `index_dataset` → `collections`; `summarize_dataset(collection=...)` |
| "Only the coronal ones" / "only FLAIR" / "only the first session" | `select_series` |
| "First and last session per subject" / "baseline and latest scan" | `select_series` with `session_index: ["first", "last"]`; never pick session numbers yourself |
| "Who has T1 with contrast and FLAIR in one session?" | `select_series` with `require_in_session` |
| "How many have both a pre-op and an intra-op study?" / "per visit type" | `summarize_dataset(group_by="study_description")` → `group_combinations` |
| "Series called 'tumor seg'" / "only the pre-op study" | `select_series` with `description` / `study_description` |
| "Who has a tumour segmentation pre-op AND a residual segmentation intra-op?" | `select_series` with `require_in_visits` |
| "Pick the T1, T1+contrast and FLAIR for every session" / "run this pipeline on every session" (several inputs) | `select_series` → `review_selection` → user confirms → `confirm_selection` (see below) |
| "Pick one TOF / T2 / DWI per session" / "which X would you use for each session?" (one input) | `select_series` → `review_selection` → stop and ask; `confirm_selection` after the reply |
| "How many series / sessions / subjects per X?" ("per scanner model", "series called 'seg' per study", "per session date") | `query_index(where=..., group_by=[...])` — counts only, never a per-session pick |
| "Is anything wrong / inconsistent?" / "Is a series stored twice?" / "Are the labels right?" | `check_dataset` (skill `dataset-audit`) |
| "What are these unknown series?" / "Can you look at the images?" (sequence `unknown`, no body part) | `pixel_second_opinion` → hints only ("header: unknown; pixels suggest FLAIR (0.91), unverified"); never relabel, select or count by them |
| "Flow diagram" / "CONSORT / STARD figure" / "how many were excluded and why?" | `flow_diagram` (see below) |

`summarize_dataset` and `select_series` accept the dataset folder in place of
`index_path` once the folder has been indexed. An existing index is checked on
every call (indexing rules and the folder's files); while it is current it need
not be rebuilt, and when it is not, the tool refuses and says to re-index.

## Worked examples

"Here is the folder /data/study — what's in it?"

```
index_dataset(dataset_dir="/data/study")
```

"What is the time between sessions? Please output a table."

```
summarize_dataset(index_path="/data/study")
```

Report `interval_days_first_to_second` (first to second session) and
`interval_days_all_consecutive` exactly as returned, say which is which, paste
`intervals_table_markdown` as the table and give `intervals_path` for the file.
Always add the `dates.note` sentence (sessions without a date are left out).
When `interval_basis` shows `label_weeks` (or days, months, years), the
intervals come from session labels such as LUMIERE's `week-012`, not from scan
dates: say so ("derived from the week labels, not from dates") and quote
`interval_in_label_unit_all_consecutive`, `interval_in_label_unit_excluding_zero`
(repeat scans in one week left out) and `followup_in_label_unit` in that unit.

"Select only the coronal series."

```
select_series(index_path="/data/study", criteria={"plane": ["coronal"]})
```

"Which subjects have both a T1 with contrast and a FLAIR in the same session?"

```
select_series(index_path="/data/study",
              criteria={"require_in_session": ["T1+contrast", "FLAIR"]})
```

Alternatives: an inner list in `require_in_session` (and in
`summarize_dataset(require=...)`) is satisfied by any one of its sequences.
"T1 and a fluid-sensitive sequence (T2 or STIR)" is one call, never two
selections combined by hand:

```
select_series(index_path="/data/study",
              criteria={"require_in_session": [["T2", "STIR"], "T1"]})
```

Names in the series or study description (segmentation names, "Preop" /
"Intraop", protocol names) are criteria too. NEVER grep, awk or read
`series_index.csv` to count them: `description` matches the series description,
`study_description` the visit (StudyDescription, or the session label such as
`ses-preop` when there is none); both take case-insensitive substrings, any of a
list, or a regular expression after `re:`. Segmentations are masks: add
`"include_masks": true` to have them in the manifest.

"How many patients have a pre-op and an intra-op MRI?"

```
summarize_dataset(index_path="/data/remind", group_by="study_description")
```

Report `groups_table_markdown` and `group_combinations` (`"Intraop + Preop": 114`
= patients with both).

"For how many is there a tumour segmentation pre-op and a residual-tumour
segmentation intra-op?" — one call; each item may be met in a different visit:

```
select_series(index_path="/data/remind",
              criteria={"require_in_visits": [
                  {"study_description": "preop", "description": "tumor seg"},
                  {"study_description": "intraop", "description": "tumor_residual seg"}]})
```

`visit_requirements` gives subjects per item and
`n_subjects_meeting_all_visit_requirements` those meeting all; the result
sentence says both. These are subjects, not series. An item takes
`description`, `study_description`, `sequence` (`"T1+contrast"` notation) and
`modality`, all for the same series.

Other criteria: `sequence`, `contrast` (`"yes"`/`"no"`), `modality`, `is_3d`,
`min_slice_thickness_mm` / `max_slice_thickness_mm`, `session_index` (1 = first
session; `"first"` / `"last"` = each subject's own first / last session, ordered
by date when every session has one, else by session label; `session_order` in
the result says which), `subjects`, `collection`, `include_localizers`, `include_masks`,
`exclude_derived`, `unknown_policy`.

## Before a roll-out that reads several series: review, then confirm

After `select_series`, for a pipeline that reads more than one series per
session (T1 + T1+contrast + FLAIR, T2 + FLAIR ...), ALWAYS review and confirm
before rolling out. Never hand the `select_series` manifest to a multi-input
roll-out: a session often holds two T1s (a repeat, a reformat, a second plane),
and the roll-out cannot choose.

```
select_series(index_path="/data/study", criteria={"sequence": ["T1", "FLAIR"]})
review_selection(manifest_path="<selection_path>", roles=["T1", "T1+contrast", "FLAIR"])
```

- Select broadly (the sequences of all roles, no `contrast` criterion): the
  roles narrow per session. `roles` use the `require_in_session` notation;
  `@plane` narrows one role (`"T2@sagittal"`). A bare `T1` next to
  `T1+contrast` means the unenhanced T1 (`T1-contrast`). A T1 role without
  a contrast state (`"T1"`) does not take a contrast-enhanced series when the
  session has another; when it has only one, the row asks (write
  `"T1+contrast"` if the pipeline wants it). Other roles (FLAIR, T2 ...) take
  any contrast state. Alternatives fill
  one role: `"T2|STIR"`, `"T2 or STIR"` or `["T2", "STIR"]` picks one series per
  session among both by the same rules; the role is then called `T2|STIR`
  (use that name in overrides and when assigning pipeline inputs).
- Filter by plane in the role (`"T2@axial"`), not in `select_series`: a
  session whose only T2 is a 3D sagittal then shows as `needs_decision` ("needs
  reslice") instead of missing.
- CT roles may name a kernel: `"CT@axial soft-tissue"` keeps ST / soft /
  standard / B30-B4x reconstructions over lung, bone or sharp ones (`"CT@axial
  lung"` the opposite). Without one, a session with several kernels needs a
  decision.
- Do not put a review or a confirmation into a plan that also rolls the pipeline
  out: a selection task is "select → review → stop and show".
- The review is a DRAFT: it describes each candidate (slices, thickness,
  coverage, overlap, time gap, kernel) and decides alone only where nothing is
  lost (localizers, a reformat next to its original, the requested plane or
  kernel, identical copies). Statuses: `ok`; `only_derived` (ask whether a
  reformat is acceptable); `needs_decision` (alternatives, with a suggestion;
  same-day studies marked `same_visit?`); `multiple_stations` (different parts:
  slabs, stations; not alternatives); `missing` (that session drops out).
- Ask each row's question with its facts; never pick for the user. A rule the
  user states goes back into the tool with their words:
  `review_selection(..., prefer=["most_slices"], user_words="<their words>")`;
  "take run-01" is `prefer=["run:1"]`; "highest CNR in the MRIQC table" is
  `rank_by={"table": ..., "column": "cnr", "order": "max", "join": ["subject",
  "session", "run"]}` (no script). Without `user_words` they only order the
  suggestions: never use `prefer` to answer a question yourself. Never say a
  rule was applied unless `rules_decided` is true.
- `multiple_stations` (sides, stations): offer one part, all parts together
  (override `series: "all_parts"`), or exclude. Say each part's side as the
  review gives it; never judge a side from the series name.
- Name every subject-session that would drop out (`missing`, or only derived
  copies the user may refuse) with its reason, not only the count.
- **Then stop and wait.** Never call `confirm_selection` in the same turn as
  `review_selection`: show the picks and end your turn. The tool refuses a call
  made seconds after the review.
- After the user replies, confirm with ALL their overrides and their reply
  quoted verbatim in `user_reply`. Never write it yourself: "User approved",
  "Automatic confirmation", "confirmed via chat on <date>" are refused. An
  acceptance ("ok", "ja, passt so") is a reply: call `confirm_selection` now;
  until it returns `confirmed_path` nothing is done. Override `series` may be
  `"suggested"`; "take the suggestions" is `take_suggestions=True`.

```
confirm_selection(review_path="<review_csv_path>",
                  user_reply="ok, but take series 7 for P02 and leave P05 out",
                  overrides=[{"subject_id": "P02", "session_id": "2020-03-01",
                              "role": "T1-contrast", "series": "7"},
                             {"subject_id": "P05", "role": "FLAIR", "series": "exclude"}])
```

- It refuses while a row to decide has no override, or when the reply does not
  answer it, and lists those rows: ask again, do not work around it. An
  `exclude` (or one part instead of all) needs the user's words for it. On success, roll out over `confirmed_path` (never the
  `select_series` manifest), assigning each pipeline input one of `roles`.
  `provenance_path` is the record of what was decided; for the flow diagram add
  `{"kind": "confirmed", "path": <provenance_path>}` after the selection.
- A pipeline that runs on EVERY selected series (each station, each series)
  needs no review: it runs over the `select_series` manifest. "One X per
  session" is a review, even with one input.
- A `missing` row whose reason says "removed by exclude_derived" (or another
  filter) names the series that filter removed: report it as "only a reformat:
  '<name>'", not as "no T2", and ask whether to include it (select again
  without that filter) or leave the session out.

## Reporting

- **Unknown is an answer.** `unknown` sequence, plane or contrast means the
  headers do not say; report it as unknown with its count. Never fill it in from
  a file name or from what is usual.
- **No contrast tag is not "no contrast".** Only series with `contrast = yes`
  count as enhanced; say how many are unknown.
- **Several collections in one folder.** If `collections` is not empty, the
  folder holds separate datasets (e.g. `cross_sectional/raw` and
  `longitudinal/raw`). Say so and answer per collection — never only the
  totals; if the question names one ("the cross-sectional dataset"), give that
  collection's counts (or call `summarize_dataset(collection=...)`). Equally
  named subjects in two collections are different people.
- **No dates, no interval — but name the tables.** If `intervals_available` is
  false, say the time between sessions cannot be determined from the image
  metadata and repeat `dates.note`. It names the clinical tables in the folder
  that may hold dates or intervals (e.g. `patient_info.csv`, column
  `days_between_studies`, or `participants.tsv` columns such as
  `months_time1_time2`). Then use medmcp-stats `describe_table` on that column
  (with `where` to split groups such as patients and controls, or
  `compare_groups`) or ask the user which column holds the visit dates. Never
  estimate, and never stop at "cannot be determined" when a table is named.
- **Some dates missing.** Statistics cover only sessions with a date; say how
  many were left out (`dates.note`).
- **Numbers come from the tools.** Quote counts and statistics as returned; do
  not add, average or convert them yourself.
- **Say what was left out.** Repeat the `summary` sentence of `select_series`.
  Reformatted series (coronal MPR, "COR BODY") are selected and marked
  `is_derived`; localizers, masks and non-image objects are held back and
  counted (`n_localizers_held_back`, `n_masks_held_back`); unknown values are
  dropped (`dropped_as_unknown`). Offer `include_localizers`, `include_masks`,
  `exclude_derived` or `unknown_policy` when the user wants it differently.
- **Name who dropped out, and why.** Whenever a selection, review or
  confirmation leaves subjects or sessions out, name them (up to ~30, else the
  CSV) with the reason the tool gives (e.g. "STS_009, STS_030: T1 stored only
  as DERIVED"; "7 sessions with only a T2 reformat, 9 without T2"), not only the
  count.
- **Name the tool behind each number.** Say which tool produced a count; never
  attribute numbers to a tool you did not call.
- **Low confidence is flagged.** Mention `n_low_confidence_sequence`; the index
  column `sequence_evidence` says why each label was given.
- **Tables come ready.** Paste `intervals_table_markdown`,
  `availability_table_markdown` or `selected_table_markdown` as they are and
  give the CSV path for the full table.
- **Be brief.** State the answer and the table path; do not narrate the steps.

## Offer the consistency check

The results of `index_dataset` and `summarize_dataset` end with the line "I can
also check this dataset for inconsistencies (names vs. image headers, dates,
protocol differences, missing scans) — want me to?". End your answer with it
**once per dataset**, not after every call. Run `check_dataset` only when the
user agrees; never run it unasked on a large dataset. See the `dataset-audit`
skill for how to report its findings.

## Offer the flow diagram

Papers need a participant flow diagram (CONSORT, STARD, STROBE, CLAIM), and in
imaging studies most exclusions happen here. Once the selection is final, and
before any analysis, offer it once: "Want a participant flow diagram of this
selection for the paper?" On yes:

```
flow_diagram(sources=[{"kind": "selection", "path": "<criteria_path of select_series>"},
                      {"kind": "exclusions", "path": "/work/qc_failed.csv"}],
             title="...")
```

  The figure and its counts go to `results/medmcp/cohort/` in the workspace
  (`flow_diagram.png/.svg/.pdf`, `flow_diagram_counts.csv`, each with a `.json`
  sidecar); pass `output_dir` only when the user names a folder.

- The `select_series` flow comes first, then the `confirm_selection` record if
  there was one (`{"kind": "confirmed", "path": "<provenance_path>"}`). Then, in
  the order they happened:
  exclusion lists the user has (a CSV with `subject_id` and `reason`, optionally
  `session_id` and `series_uid` or `path`: failed QC, failed segmentation),
  `check_dataset` findings the user chose to exclude (`{"kind": "findings",
  "path": "<discrepancies_path>", "kinds": [...]}`), and a `define_cohort` flow
  (`{"kind": "cohort", "path": "<flow_path>"}`).
- Never type counts or write an exclusion CSV from memory: every count comes
  from the files. If the user names exclusions without a file, ask for the file
  (or for the subject / session ids and the reason, written to a CSV in the
  workspace, never into the dataset folder).
- An exclusion of one series leaves the rest of its session in the flow; for
  "session unusable" list the session (no series column).
- Show `counts_table_markdown` and give `png_path`; the SVG and PDF are the same
  figure for the manuscript.

## Gotchas

- Sessions are exams for DICOM (a study; copies, fragments and one exam split
  into studies count once, `study_relation` says which; `visit_id` groups the
  exams of one day) and `ses-*` labels (or timepoint folders) for BIDS/NIfTI. A subject without any date whose labels name a time
  (`week-012`, `day-30`, `month-06` / `M06`, `baseline` / `followup1`,
  `pre` / `post`) is ordered by it; units give day offsets (week = 7, month = 30.44, year = 365.25
  days; `days_basis` says `label_weeks` ...), order-only labels give none. De-identified dates are usually shifted but consistent, so
  intervals are valid even when the calendar dates are not.
- Placeholder dates (`1900-01-01`, `1899-12-30`, `0001-01-01`, `1970-01-01`)
  are ignored. Other dates before 1926 are kept when they form a shifted
  timeline (two or more dates of one subject; in a dataset dated entirely
  before 1931, all of them once one subject has such a timeline); a lone one
  without any timeline is treated as a placeholder.
- Visit folders named by dates in any common format (`15.01.2021`,
  `2021_01_15`, `2021-01-15 MRT Kopf`, `ses-2021-01-15`) are dated visits of the
  folder above them, never subjects.
- A PatientID shared by different people (`ANONYMOUS` with different
  PatientNames, a reused id with two birth dates) is split into `<id>-p1`,
  `<id>-p2`; `check_dataset` reports `shared_patient_id`. Say so when counting
  subjects.
- BIDS `sourcedata/`, `code/`, `stimuli/` and `.bidsignore`d files are not
  indexed (listed under `problems` of the summary); a `.bidsignore`d table is
  still listed in `tables`.
- A follow-up stored as its own BIDS subject (`sub-009fu` next to `sub-009`)
  is visit `fu` of `sub-009` (whose images are visit `baseline`). Say that the
  people count follows this convention (each row notes it).
- Besides DICOM (also `.dcm.gz` and DICOM under other extensions), NIfTI,
  MetaImage and NRRD, the index reads MGH/MGZ, MINC, Analyze, PAR/REC and ECAT
  headers; CIFTI-2 files are non-image rows; AFNI, MRtrix, NumPy, GIFTI and
  tractography files are listed as `unsupported_image_format`, not indexed.
- Per-subject key-value files (ACDC `Info.cfg`) appear in `tables` as one
  table `key_values_<name>.csv` next to the index (subject = folder name); a
  JSON list of records (e.g. a per-case metadata `.json`) as `json_table_<path>.csv`.
- Files named by a DICOM UID (LUNA16) are one scan and one subject each: the
  patient behind them is unknown, so do not call them patients. Masks stored as
  PNG slice stacks are `mask_slice_stack` problems, not series.
- `oblique` means the slice normal is more than 30° from every anatomical axis.
  An isotropic 3D NIfTI without sidecar has plane `unknown`. A multi-plane
  localizer has plane `mixed`.
- The index and everything the dataset tools write next to it (summaries,
  selections, reviews, findings) go to `<dataset_dir>/.medmcp/` unless
  `output_dir` is given; pass `output_dir` when the dataset folder is read-only.
- Masks, label maps, registered images and set folders `<stem>_desc-<method>/`
  that other MedMCP stacks write beside the scans are not indexed as series
  (nor their `.json` sidecars and `_dseg.tsv` tables); the index's problems
  count them as `medmcp_derivatives_skipped`. Writing one does not make the
  index out of date.
- After selecting, hand `selection_path` (the manifest CSV) to a one-input
  pipeline, or `confirmed_path` of `confirm_selection` to a multi-input one; do
  not copy or loop over files by shell.
- A DICOM session is an exam, not a raw StudyInstanceUID: a study stored twice,
  a one-image fragment and one exam split into studies (UPenn-GBM) count once;
  an abdomen CT and a chest CT on one day are two sessions with one `visit_id`.
  When summarize_dataset gives a same-day note, say it with the session count.
