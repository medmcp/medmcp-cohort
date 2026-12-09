# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `transform_table` expressions take `contains(text, part)`: whether the text holds `part` (plain text, case-sensitive; empty values give false), e.g. `if_else(contains(dx, 'SP'), 1, 0)`; `includes`, `instr`, `like` and `str_contains` are refused with `contains`. Before, an expression had no substring test and failed with "there is no function contains()".
- `select_series` `session_index` takes `"first"` / `"last"` (e.g. `["first", "last"]`): each subject's own first and last session, ordered by date when every session has one, else by session label; `session_order` says which and how many subjects have one session only. Before, only session numbers worked, and the assistant guessed which number was each subject's last session.

### Changed

- `transform_table` expressions take `null`, `true` and `false` (any case), `replace(text, old, new)` and `lpad(text, width, char)`; `extract` without a (group) returns the whole match; `number` reads a decimal comma (`1,5`); two dates compare as dates. Before, these were "unknown column" or "only these functions are allowed" errors.
- `transform_table` refuses other spellings with the fix: `is null` / `is not null` → `is_null(x)` / `not is_null(x)`, `=` → `==`, `<>` → `!=`, `&&` / `||` / `!` / `&` / `|` → `and` / `or` / `not`, `if(...)`, `CASE WHEN` and `a if b else c` → `if_else`, `x in (...)`, and common function names (`isnull`, `datediff`, `trim`, `zfill` ...) → the function to use. Before, it only listed what is allowed.
- `transform_table` filter: `value_column` compares two columns, and a date `value` (`"2015-01-31"`) compares with a date column; a column name given as `value` says to use `value_column`. Before, both were "compares numbers" errors.
- The `cohort-analysis` skill says to start a long imaging batch first and build the tables while it runs. Before, it did not say.
- `compare_groups`, `correlate_many` and `plot` (script-only) take `output_dir` as an optional keyword after the required arguments, default `<workspace>/results/medmcp/cohort/`, and write a `.json` sidecar like the other tools. Before, it was the second, required argument.
- Every table tool says in `notice` when an explicitly given output folder is a data folder (the input's folder, inside an input folder, or inside a dataset with a `.medmcp` index) and writes there as asked. Before, nothing was said.
- `review_selection` rules v6: a T1 role without a contrast state (`"T1"`) skips contrast-enhanced series when the session has another (`unenhanced_for_plain_role`); a session with only an enhanced one is `needs_decision`; other roles are unchanged. Before, `T1W` and `T1WKS` tied as "differ only in contrast certainty" and every such session needed a decision.
- `transform_table` join: `left_date`/`right_date` match each row to the other table's row with the same key and the nearest (or last before, first after) date within `within_days`, with the matched date and the distance in days. Before, scan dates and visit dates could only be joined on equal values.

### Fixed

- `transform_table`: `text()` of a column made with `number()` is text, and whole numbers read `7`, not `7.0`. Before, `lpad(text(...))` on it failed with a pandas error.
- `transform_table` aggregate `min` / `max` of a date column gives the earliest / latest date. Before, text dates gave empty values and parsed dates nanoseconds since 1970.
- `transform_table` join: a joined column whose suffixed name is already taken (e.g. a second join by `Patient`) is numbered (`Patient_joined_2`). Before, the table got two columns of one name and the step after the join failed with "The truth value of a Series is ambiguous".
- `transform_table` dates (date joins, `parse_date`, `days_between`, `add_days`, `year`): a `dd.mm.yyyy` column is read day-first for every value, a column whose numbers decide the order is read in that order, and an undecidable slashed column (`01/02/2020`) asks for `date_format`. Before, pandas guessed the order from the first value, so `06.05.2012` became 5 June and every day above 12 was dropped (8 of 16 therapy starts in the rehearsal).
- `transform_table` join with `on` naming a column the other table lacks suggests `left_on` / `right_on`. Before, it only listed the other table's columns.
- An index whose folder is too large to check in 10 s is reported as not checked: the query, review and table tools say so in `notice` and offer the `index_dataset` call. Before, it was taken as current without a check.
- The index fingerprint also records a digest of every file's relative path, size and modification time, so a file renamed, resized or rewritten with an older time (`cp -p`, a restore from backup) makes the index stale; an index recorded with the older fingerprint is still compared on its file count and newest time, and gets the digest at its next `index_dataset`. Before, only added or removed files and newer times were seen.
- `ingest_table` reads a table with its own `subject_id` column and several rows per subject, such as a `select_series` manifest; the row index is then named `row`. Before, it failed with "DataFrame.index.name ('subject_id') is also used by a column whose values are different".
- `plan_batch`, `ingest_table`, `transform_table` and `merge_biomarkers` refuse a selection (`_series.csv`) or confirmed (`_confirmed.csv`) manifest whose index is gone, was rewritten since, or is stale, as `review_selection` and `confirm_selection` already did. Before, they read it.
- `check_dataset` reports a NIfTI mask whose shape, spacing, orientation or origin matches no image of its session (`mask_grid_mismatch`, warning), and its description and the `dataset-audit` skill say it checks headers only and send "which mask fits this image" to `qc_segmentation` (medmcp-tptbox). Before, a mask with another origin had no finding, and the assistant called a content-shifted mask usable after "no discrepancies".
- `merge_biomarkers` with `id_pattern`: a table the pattern does not fit keeps its ids as written, and all-digit ids compare as integers (`patient(\d+)` on `patient01` matches cohort id `1`); `id_strategy` says so. Before, nothing matched.
- Every tool refuses an `output_dir` / `output_path` (and `plan_batch` `output_root`) outside the workspace (`MEDMCP_WORKSPACE`, or the container's workspace mount), before reading anything. Before, the file was written into the container's own filesystem and lost.
- `merge_biomarkers` writes the cohort when no subject matches (e.g. an `id_pattern` that fits no id) and reports coverage 0 for confirmation. Before, it crashed with "Can't implicitly convert non-string objects to strings".

## [0.3.0] - 2026-12-09

### Changed

- MedMCP's file convention (`_outputs.py`, copied unchanged from medmcp-template).
  The cohort tools write to `<workspace>/results/medmcp/cohort/` when `output_dir`
  is left out (it was required), each file with a `.json` sidecar (sources, tool,
  version, settings; `<name>_provenance.json` for a JSON result), and return the
  sidecar paths. A folder the user names is used as it is, with the names below
  inside it; `transform_table`'s `output_path` (now optional) is used exactly.
  The dataset index, summaries, selections, reviews and findings stay in
  `<dataset>/.medmcp/`, as before.

  | Tool | Before (in the required `output_dir`) | Now (default `results/medmcp/cohort/`) |
  |---|---|---|
  | `ingest_table` | `<table>.h5ad` | `<table>.h5ad` |
  | `define_cohort` | `<name>.h5ad`, `<name>_flow.png`, `<name>_flow.json` | `<name>.h5ad`, `<name>_flow-figure.png`, `<name>_flow.json` |
  | `merge_biomarkers` | `<cohort>_merged.h5ad` | `<cohort>_merged.h5ad` |
  | `export_cohort` (no scans) | `clinical.csv` | `<cohort>_clinical.csv` |
  | `export_cohort` (scans) | `clinical.csv` + scan folders | folder `<cohort>_export/` (or `output_dir`): `clinical.csv` + scan folders |
  | `flow_diagram` | `<name>.png/.svg/.pdf`, `<name>_counts.csv` | same names |
  | `plan_batch` | `batch_plan.csv` | `<cohort>_batch_plan.csv` |
  | `extract_lesion_volume` | `lesion_volumes.csv` | `<masks folder>_lesion_volumes.csv` |
  | `transform_table` | `output_path` (required) | `output_path`, default `<first input>_transformed.csv` |

  `define_cohort` takes `filters` before `output_dir` now (`output_dir` became
  optional); callers passing arguments by name are unaffected.
- The dataset index no longer counts what MedMCP tools write beside the scans:
  an image or folder with a `desc-<method>` part in its name whose source lies
  beside it or whose sidecar carries `MedMCPConvention`
  (`FLAIR_label-lesion_desc-lstai_mask.nii.gz`, `T1w_desc-hdbet.nii.gz`, set
  folders `CT_desc-totalseg/`), with its sidecar and `_dseg.tsv` table. The index
  problems count them once (`medmcp_derivatives_skipped`). BIDS derivatives
  (fMRIPrep's `desc-preproc` without its source beside it) and converted scans
  are still indexed.
- The index freshness check counts files only (and a hash of their names): a
  mask written into a subject folder changed that folder's time and made the
  index out of date; a renamed file now does.
- `extract_lesion_volume`: `mask_glob` is optional; left out, it finds the lesion
  masks the segmentation stacks write beside each FLAIR
  (`*_label-lesion_desc-<method>_mask.nii.gz`, else the older `*_seg-lst` /
  `*_seg-flames` names). A glob that also matches sidecars reads only the
  `.nii`/`.nii.gz` files; `id_from="stem"` takes the source's stem from a
  convention name (`sub-01` for `sub-01_label-lesion_desc-lstai_mask.nii.gz`).
- `plan_batch`: a role glob no longer matches masks or registered images MedMCP
  tools wrote beside the scans (they made `*FLAIR*` ambiguous) unless it names
  `desc-`.

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.


## [0.2.0] - 2026-12-01

### Changed

- `transform_table`: a step that needs a column an earlier step removed says which step removed it. Before, it only said the column was unknown, and the assistant gave up on the tool.
- `transform_table` is easier to find: its description and the cohort skill lead with merging, combining, pivoting and computing columns, and `index_dataset` points to it for a folder's tables. Before, the assistant searched for those tasks, missed the tool and wrote scripts.
- `transform_table` join: `steps` runs steps on the other table first, e.g. derive its key from a code or a manifest. Before, that took a separate call.
- `transform_table` derive: `parse_date`, `days_between`, `add_days` and `year` for dates and intervals. Before, follow-up times needed a script.
- `transform_table`: `source_file` is the file's absolute path, plus `source_name` for the file name. Before, `source_file` was relative to the glob's common folder.

## [0.1.0] - 2026-11-29

### Added

- Releases: pushing `vX.Y.Z` checks the tag against `pyproject.toml` and CHANGELOG, publishes `:X.Y.Z`, `:X.Y` and `:latest` (signed, with a GitHub Release); the image and the MCP handshake report the stack's version. Before, only `:main` existed and the server reported the mcp library's version.

- `transform_table`: stack many tables (CSV, Excel, JSON, JSON Lines, `Key: value` files, `.maf.gz`) and reshape them with named steps (filter, derive, pivot, aggregate, join), with a log of every step. Before, combining or reshaping tables meant the assistant wrote a script.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- Legacy Excel 97-2003 `.xls` tables (pandas with xlrd): `ingest_table` and
  `merge_biomarkers` read them, and the dataset table inventory describes
  them (it used to list "legacy .xls not read"). Both tools take `sheet=`
  (default: the first sheet; a cover sheet first is refused with the sheet
  names), and the inventory names a workbook's other sheets. An Excel-named
  file is read by what its bytes hold: an HTML page or a CSV saved as `.xls`
  (common exports) is read as its table, an `.xlsx` renamed `.xls` as an
  `.xlsx`. Encrypted, damaged, truncated or Excel 2003 XML files are refused
  with a specific message (the inventory lists it as the table's note).

- Tool annotations for a stack-agnostic core: every tool declares
  `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`
  explicitly (reasons per tool in `server.py`). No tool is
  `destructiveHint: true`: none writes into or deletes from the data it reads,
  and re-creating a tool's own result files is not destructive, since the core
  asks before overwriting an existing output path. The image label lists
  `"requires_user_reply": ["confirm_selection"]` so a plan's approval never
  stands in for the user's reply. `tests/test_tool_annotations.py` pins every
  value as an MCP client lists it; the image workflow checks the label.

- Compatibility with the MedMCP core's stack-agnostic contract (medmcp#179):
  the image label declares `dataset_index` (summary
  `.medmcp/dataset_summary.json`, build `index_dataset`, query
  `summarize_dataset`, `select_series`, `query_index`, `check_dataset`);
  `dataset_summary.json` has a one-line `description` the core quotes;
  `confirm_selection` records carry the core's marker
  `medmcp_selection_confirmation: 1` and `role_labels` (`kind` and
  `core_role_labels` are still written for older cores, and older records
  still read). `tests/test_core_contract.py` reads them back with the core's
  readers (mirrored from core 2dcf176, or the real core via `MEDMCP_CORE_SRC`).
- Skills carry the routing the core prompt no longer has: which tool first for
  tables and cohorts (`ingest_table`, `define_cohort`, `plan_batch`,
  `extract_lesion_volume`, `export_cohort`), never read the index files, never
  compute dates, intervals or counts, and how to answer for a folder the core
  says is already indexed.
- `pixel_second_opinion`: for brain MR series whose header sequence is
  `unknown` or low-confidence, BiomedCLIP suggests T1, T2 or FLAIR (seven
  prompts compete, DWI/ADC/STIR/PD are never named) at probability ≥ 0.71, and
  a body region where header and name state none. Calibrated with
  `scripts/evaluate_pixel_sequence.py` on 1,658 open brain MR series from 22
  datasets: 837 of 842 hints right (99.4 %, Wilson 98.6–99.7 %), 57 % of
  T1/T2/FLAIR series hinted, 199 of 200 DWI/ADC/perfusion/BOLD series not.
  Stored apart from the index (`pixel_hints.csv`, `pixel_source = "pixels,
  unverified"`); the header label is never overwritten. `summarize_dataset`
  (`pixel_hints`), `review_selection` (a missing row names a hinted series as
  "not counted") and `check_dataset` (`pixel_hint`, info) show them as hints.
  `index_dataset(pixel_hints=True)` runs it after indexing (default off) and
  otherwise offers it when sequences are unknown. Without the `pixels` extra
  the tool says so instead of failing.

- `review_selection` sets two kinds of subject-session aside instead of
  reviewing them (`set_aside` in the result and record, a list in the HTML):
  sessions with no cross-sectional imaging (radiographs only, CR/DX …), which
  are not "missing" an MR or CT role, and repository copies: sessions whose
  every image series is also stored in another session (same SeriesInstanceUID,
  or same modality, series number, description and geometry with acquisition
  times within 60 s, 15 min between a DICOM series and its conversion; at least
  two such series; never two visits of one subject, blanked times or differing
  PatientIDs or dates), counted once under the original (DICOM first).
  `select_series` names copy sessions in its sentence
  (`n_selected_sessions_repository_copies`). Rehearsal U3 (CMB-MML sagittal
  T2): 47 sessions, 10 missing (was 58 / 21); U9 (dcm_qa DWI): 9 sessions with
  DWI (was 14), the 7 `Ref/` folders set aside.

- Dataset batch 5 (48 open datasets): a follow-up stored as its own BIDS
  subject (`sub-009fu`) is visit `fu` of the base subject (visit `baseline`)
  and joins its participants row, only when the base subject exists and
  neither has sessions; files named by a DICOM UID (LUNA16) are one scan each,
  masks in a `seg-*` folder paired by name; PNG mask slice stacks (CHAOS
  `Ground/`) are listed (`mask_slice_stack`) and noted on their series; JSON
  record lists (KiTS23 `kits23.json`) are offered as tables
  (`json_table_<path>.csv`); tables listed in `.bidsignore` are still offered;
  `BIDS_ID` is a subject column.
- Index notes and `check_dataset` findings for dates: `implausible_date` (a
  date after today), several dates under one SeriesInstanceUID (in
  `shared_series_uid`), and `acquired_apart_from_study` (a series acquired 2+
  days away from its StudyDate; the session stays the study).
- Siemens TWIST / `fldyn3d` and `dyn` names are DCE (`perfusion`); the
  deprecated BIDS suffix `_FLASH` is `T1` (low); `M3D` objects are `non_image`.

- Stale-index detection: `dataset_summary.json` records a hash of the indexing
  code (`engine`) and the folder's file count and newest modification time
  (`fingerprint`); every tool that reads the index refuses a stale one (other
  rules, files added, removed or changed) and names the `index_dataset` call
  that rebuilds it, instead of answering from it (rehearsal D2: 3,774 subjects
  for LUMIERE's 91). Schema 7.
- `confirm_selection(user_reply=...)`: the user's reply to the review, verbatim,
  is required and recorded; notes written about the user ("User approved
  selection as is", "Automatic confirmation", "confirmed via chat on <date>"),
  placeholders, text copied from the review and calls within 20 s of the review
  (the same turn) are refused. The review's display rules end the turn.
- `review_selection` rules v3: `requested_kernel` (CT roles such as `"CT@axial
  soft-tissue"` keep soft-tissue reconstructions over lung / bone / sharp ones;
  without a kernel, differing kernels need a decision); a pick covering under
  80 % of the widest candidate needs a decision; b0 and high-b series of one
  diffusion protocol (`..._B0` / `..._B1500_BW1672`) are complementary; a
  `T2@axial` session holding only a 3D series in another plane is
  `needs_decision` ("needs reslice"), and series the selection filtered out are
  named in missing rows.
- `check_dataset`: `duplicate_series` now means one acquisition stored more than
  once (same SeriesNumber and AcquisitionTime under several UIDs, often in
  parallel studies, sometimes renamed), one finding per acquisition, localizers
  included; repeats with another series number or time are `repeated_series`
  (info). The result lists both per session (`stored_twice`,
  `repeated_acquisitions`). CMB-MML: 5 sessions / 60 acquisitions, as the
  ground truth.
- `query_index`: counts of series, sessions and subjects by any index column,
  filtered and grouped, so "how many X per Y" needs no script.
- `select_series` flow steps name the subjects they removed
  (`subjects_removed_ids`); the display rules ask to name drop-outs.

- `select_series` criteria `description` and `study_description`: match the
  series description and the visit (study description, or the session label
  where there is none) by case-insensitive substrings or `re:` regular
  expressions, combined with the other criteria.
- `select_series` criterion `require_in_visits`: keep subjects that have one
  series matching each item (description, study description, sequence,
  modality), each item possibly in a different visit, judged on every series
  including masks. The result counts subjects per item and for all items
  together (`visit_requirements`, `n_subjects_meeting_all_visit_requirements`),
  says them in its sentence, and adds one flow step per item. Answers "pre-op
  tumour segmentation and intra-op residual segmentation" in one call instead of
  grepping the index.
- `summarize_dataset(group_by="study_description" | "session_id")`: subjects,
  sessions and series per value, subjects per combination of values
  (`group_combinations`, e.g. `Intraop + Preop`), as markdown and
  `groups_by_<field>.csv`.

- Layout-robustness corpus for the dataset index (`tests/layouts/`,
  `tests/test_layout_corpus.py`): 76 synthetic layouts (PACS DICOM exports, BIDS,
  nested NIfTI, longitudinal naming, corrupted and odd files) whose ground truth
  is recorded while they are written, compared per aspect (crash, series,
  subjects, scan visits, dates, order, labels, findings, fault reporting,
  selection). Current gaps are strict xfails listed in `tests/layouts/known_gaps.py`;
  `python -m tests.layouts.report` prints the comparison as markdown. Pytest
  marker `slow` for the 20 000-file stress layout.
- `review_selection` and `confirm_selection`: a review-and-confirm step between
  `select_series` and a multi-input roll-out. The review picks one series per
  subject × session × role by named rules (localizers and derived dropped,
  requested plane, identical copies counted once, complementary AP/PA or b-value
  series flagged, different body stations flagged, partial coverage dropped,
  3D, thinnest slices, in-plane resolution, latest series), writes the reason in
  words and marks `ok`, `only_derived`, `needs_decision`, `multiple_stations` or
  `missing` (CSV, HTML, JSON). The confirmation applies overrides, refuses while
  a decision is open, and writes a manifest with exactly one series per role
  per subject-session in the layout the core's `runs_from_selection` reads, plus
  a provenance record (SHA-256 of the manifest, selection and index, rule
  version and order, every decision and override with its time, a note, counts).
- `flow_diagram` source kind `confirmed`: the subject-sessions left out at the
  review and the series not chosen for a role.
- Series index columns `acquisition_time` (DICOM SeriesTime / AcquisitionTime,
  sidecar AcquisitionTime, scans.tsv `acq_time`) and `extent_mm` (through-plane
  coverage from the slice positions, so repeated needle-check passes over three
  positions are not mistaken for a 21-slice scan); schema version 4. A version 3
  index still loads with the columns empty.
- `select_series` `require_in_session` and `summarize_dataset` `require` accept
  alternatives: an inner list (`[["T2", "STIR"], "T1"]`), `"T2|STIR"` or
  `"T2 or STIR"` is satisfied by any one sequence. The criteria JSON stores the
  inner list; the flow step reads "session holds all of (T2 or STIR), T1".
- Series index columns `study_description` and `n_frames`; schema version 5. An
  older index still loads with them empty.
- `check_dataset` kinds `same_date_studies_merged` (warning: one DICOM session
  holds studies with different descriptions whose scan times do not
  interleave, e.g. routine and spectroscopy, or C- and L-spine exams),
  `same_date_studies_kept_apart` (info) and `invalid_session_date` (warning).
- `review_selection` roles accept alternatives like `require_in_session`:
  `"T2|STIR"`, `"T2 or STIR"` or `["T2", "STIR"]` is one role, filled by one
  series per session chosen among both sequences by the same rule order. The
  role is labelled `T2|STIR`, and the confirmed manifest carries that label in
  `sequence` and `role` (the index's own label in `index_sequence`), so the
  core's role binding finds exactly one row. A contrast mark or plane holds for
  every alternative (`T1|PD+contrast`, `T2|STIR@sagittal`).
- Sessions without dates are timed by their labels: `week-012` (LUMIERE),
  `week-000-2`, `day-30`, `month-06` / `M06`, `year-1` order the sessions and
  give `days_since_first_session` (week = 7, month = 30.44, year = 365.25 days);
  `baseline` / `followup1` give the order only. New index column `days_basis`
  (`date`, `label_weeks` ...); schema version 6. `summarize_dataset` reports
  such intervals marked as derived from labels (`interval_basis`, a sentence in
  `interval_note` and `dates.note`) and in the label unit
  (`interval_in_label_unit_all_consecutive`, `..._excluding_zero`,
  `followup_in_label_unit`). LUMIERE: median 11 weeks between visits, 12
  without same-week repeats, follow-up median 51 weeks (all as the ground
  truth). New for every dataset: `followup_days_first_to_last`,
  `interval_days_excluding_zero`, `n_zero_intervals`.
- Sequences from header facts when no name matches (low confidence): an EPI
  time series (ScanningSequence `EP` or ImageType `EPI`, 2+ volumes, TE < 50 ms,
  TR >= 500 ms, no diffusion) is `bold`, a DiffusionBValue above 0 is `DWI`,
  ImageType `FIELDMAP` / `FIELDMAPHZ` is `fieldmap`. dcm_qa: unknown sequences
  135 -> 69 of 235 series; the rest (single-volume or long-TE EPI references,
  Philips B0 maps, Philips EPI marked only `GR`) have no clear rule.
- `index_dataset` reads MetaImage (`.mha`, `.mhd`) and NRRD (`.nrrd`, `.nhdr`)
  headers (`input_kind` `metaimage` / `nrrd`; geometry, plane and spacing from
  the text header, no pixels, no new dependency). SPIDER lumbar MR: 0 -> 894
  series, 218 subjects, T1 / T2 from `1_t1.mha`, `1_t2_SPACE.mha`, the
  `masks/` files segmentations of the image of the same name.
- `index_dataset` says why a folder gave no images: `n_archives`, `archives`
  and `no_images_note` ("found 2 archives: extract them first" / "only tables,
  no images"), and `check_dataset` reports `archive_not_indexed` and
  `no_images` (warnings) instead of an empty result.
- `select_series` records the index's SHA-256 and the time in
  `<name>_criteria.json`; `review_selection` refuses a manifest whose index
  changed since. Its result now points multi-input roll-outs to the review.
- `check_dataset(deep_check=True)` reads every NIfTI file to the end, in
  chunks: `damaged_file` for a stream that cannot be read to its end (bad gzip
  CRC, cut data) and `non_finite_voxels` for NaN or infinite voxels, which no
  header shows. Off by default; the dataset-audit skill uses it only when asked
  for a thorough check.
- Damaged and unusual files are reported, never silently skipped (no crash
  existed and none does now). Headers are read with the PixelData located but
  not loaded: a DICOM file ending inside its PixelData, PixelData shorter than
  Rows x Columns x Frames x Samples x BitsAllocated, or an image storage class
  without PixelData is a `damaged_dicom` problem; raw DICOM without preamble or
  `DICM` (with or without `.dcm`) is read with `force=True` and noted; a `.nii`
  shorter than its header promises or a `.nii.gz` whose gzip trailer records
  another size is `damaged_nifti`. Zero-byte and non-DICOM files without
  extension next to DICOM (`empty_file`, `unrecognised_file`) and folder
  symlinks (`symlink_loop`, `symlink_not_followed`; never followed, loops
  cannot hang) are listed. Series notes name missing geometry, text that does
  not fit SpecificCharacterSet or exceeds 64 characters, one stack split over
  two SeriesInstanceUIDs, instances of one UID that disagree on description or number, mixed matrix sizes,
  invalid NIfTI scaling and a degenerate affine. `check_dataset` turns them
  into findings: `damaged_file`, `degenerate_affine`, `shared_patient_id`
  (errors), `missing_geometry`, `split_series`, `shared_series_uid`,
  `mixed_matrix`, `invalid_scaling`, `empty_file`, `symlink_loop` (warnings),
  `text_encoding`, `raw_dicom`, `unrecognised_file`, `symlink_not_followed`
  (info). `unreadable_*` problems now give the error message, not only its type.

- `flow_diagram`: the participant flow diagram that CONSORT 2025, STARD 2015,
  STROBE and CLAIM ask for, with the imaging exclusions that never reached
  `define_cohort`'s flow. It chains, in the order given, the `select_series`
  flow (all series → localizers → plane / sequence → same-session
  requirement), exclusion lists the user exports (subject / session / series
  UID or path + reason: failed QC, failed segmentation), the `check_dataset`
  findings of the kinds the user chose, and a `define_cohort` flow (ids matched
  to the imaging subjects as `merge_biomarkers` does). Each step is counted
  against what the previous steps left, in subjects, sessions and series; a
  unit listed under several reasons counts under the first. Writes PNG, SVG and
  PDF (matplotlib, CONSORT layout: main boxes down, exclusion boxes to the
  side, source file tags) and `<name>_counts.csv` per step and reason; the
  result carries the counts and the source of every box. Exclusion rows that
  match nothing still in the flow are reported, not counted. No STARD layout:
  its index-test branches need test results no source records.
- `identify_body_regions`: which body region each series shows, from its pixels (BiomedCLIP,
  MIT, zero-shot on 1–3 slices, CPU, offline). Kept only at ≥ 0.8 confidence (95 % right on
  159 open-data series); otherwise "unsure". `check_dataset` then reports series whose
  header or description says one region while the image clearly (≥ 0.9) shows another.
- `check_dataset`: finds discrepancies in an indexed dataset (names vs image headers, folder subject vs PatientID, session order and dates, sex and age across sessions, protocol outliers and drift, missing scans and sidecars, broken and duplicate series, NIfTI header vs sidecar) and writes `discrepancies.csv` with a severity and a suggested action per finding. The index stores the raw header fields it needs (schema version 3). `index_dataset` and `summarize_dataset` offer the check; new skill `dataset-audit`.
- Dataset index: `index_dataset` walks a DICOM / NIfTI / BIDS folder (headers only) and writes `series_index.csv` — one row per series with subject, session and date, sequence, contrast and plane, each derived label with an evidence column — plus `dataset_summary.json` in `<dataset_dir>/.medmcp/`. `summarize_dataset` reports sessions, an availability table, intervals between sessions (pandas statistics) and missing sequences from it; `select_series` filters it by structured criteria and writes a manifest with per-criterion counts. The index reports separate collections inside one folder, lists clinical tables found next to the images, and marks multi-plane localizers as `mixed`; selection keeps reformatted series and holds back localizers, masks and non-image objects. New skill `dataset-overview`. Adds `pydicom` as a dependency; the three tools carry MCP tool annotations (non-destructive, idempotent, closed-world).
- Container scaffold: `Dockerfile` + `.dockerignore` + `.devcontainer` + `just docker-build`; `org.medmcp.stack` label; `rename.sh` also renames the Dockerfile and devcontainer.json; dev-container-first contributor docs.

- Initial template scaffold: pyproject + uv, ruff + pyright strict, pytest, just, pre-commit
- GitHub Actions CI workflow (lint, format-check, pyright, pytest on py3.12 / 3.13)
- Contributor docs: README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY
- Issue and PR templates with medical-context PHI warnings
- Rename helper script for one-shot placeholder replacement

### Changed

- `ingest_table` reads JSON, JSON Lines, `Key: value` files, gzipped tables and MAF-style files, and numbers written as text (or with `'--` for missing) count as numbers. Before, it read only CSV/TSV/Excel and misread a one-column CSV.
- `transform_table` join: `reduce` cuts the other table to one row per key in the same step (first, last, or aggregates). Before, a clinical table with several rows per patient needed a separate call.
- Cohort skill: a worked example from per-label volumes to a ratio per subject, and neutral example names. Before, the examples named one specific study's organs and gene.
- Dataset index: a DICOM session is one exam, so a study stored twice or a one-image fragment counts once, two different exams on one day are two sessions on one visit day, and high-b diffusion, CT kernel, head-foot coverage, BIDS runs, MP2RAGE inversion images and T1 maps and a gradient echo named T2 are told apart. Before, all studies of a day were merged into one session and these facts were missing or read as plain T1/T2.
- Series review: only you decide the open questions, and you can ask for all parts together, run-01, or the best value from a table; true repeat runs and partial coverage are named as such. Before, the assistant's own rule could decide open rows, and a reply that missed the question was accepted.
- Series review: each series says which side of the body it shows (left, right or both sides, from where the image lies), and a name that says another side is flagged; leaving out a subject or keeping one part instead of all needs your words for it. Before, the side was only in the series name, and the assistant could exclude a subject you never asked to drop.
- `review_selection` describes and decides alone only where nothing is lost
  (localizers and masks, a reformat next to its original, the requested plane
  or CT kernel, identical copies). Every other row with several candidates is
  `needs_decision` with a facts line per candidate (slices, thickness, plane,
  coverage along the slice normal, 3D overlap and time gap to the others,
  kernel, derived flag, study and series) and a *suggestion* with its reason.
  Quality preferences decide only when passed: `prefer=["most_slices"]` (new),
  `full_coverage`, `prefer_3d`, `thinnest_slices`, `highest_inplane_resolution`,
  `latest_series`, `earliest_series` (new). Rule version 4.
- Parts of the body are found in 3D for any orientation (coverage boxes from
  centre, extent along the normal and field of view): sagittal or coronal slabs
  side by side are `multiple_stations`, not alternatives.
- Same-day studies of one subject that the index keeps as separate sessions
  (timepoint descriptions, other scanners, or no date at all) are compared:
  their rows are `needs_decision` marked `same_visit?` (`check_same_visit=False`
  once the user said they are separate visits).
- The review is a DRAFT on disk: `<name>_review_DRAFT.csv/.json/.html`, a
  `draft_status` column, `draft: true` / `confirmed: false` in the result with
  the exact `confirm_selection` call as `next_step`. Only `confirm_selection`
  writes the final list (confirmation record unchanged). Reviews written by
  rule version 3 are refused at confirmation (review again).
- `confirm_selection`: override `series: "suggested"` and `take_suggestions=True`.
- `ingest_table`, `merge_biomarkers`, `define_cohort`, `export_cohort`,
  `plan_batch` and `flow_diagram` refuse a draft review (also renamed copies,
  recognised by content) and name the `confirm_selection` call.

- `summarize_dataset` lists `participants.tsv` / `*_sessions.tsv` columns such as
  `months_time1_time2`, `days_*`, `*_interval*` or `age_at_*` (and dates in
  `participants.tsv`) in `tables_that_may_hold_dates`; a plain `age` column
  does not count.
- A bare sequence next to the same sequence with a contrast state is the other
  state in `summarize_dataset(require=...)` and `require_in_session`, as in
  `review_selection`: LUMIERE `["T1", "T1+contrast", "T2", "FLAIR"]` gives T1 617
  and all four 599 (was 637 and 603).
- `summarize_dataset` on a multi-collection folder lists each collection's counts
  in its display rules and asks for a per-collection answer.
- Skills: never confirm in the same turn as the review; quote the user's reply;
  name every dropped subject or session and why; answer per collection; re-request
  a truncated result with a narrower call instead of parsing it by shell.

- `select_series` also writes its per-criterion flow into `<name>_criteria.json`;
  `flow_diagram` recomputes it from the index for older files.

- `define_cohort` also writes `<name>_flow.json` (`flow_path`): each
  criterion's count and the subject (and session) ids it excluded.

- The cohort-analysis and dataset-overview skills say which stack does what:
  selecting and assembling data here, any test, model, table or figure in
  medmcp-stats, with `export_cohort` as the hand-off. Tool results point to the
  stats tools by name.

- `correlate`, `correlate_many`, `compare_groups` and `plot` are no longer
  registered as tools: group comparisons, correlations and figures moved to
  medmcp-stats. `export_cohort` (without `scans_dir`) writes the CSV that stats
  works on; the skill hands off to it. The engine code stays for the
  validation scripts.
- Licensed GPL-3.0-or-later, because the stack builds on pingouin (GPL-3.0).
- Analysis dependencies (ehrapy, anndata, pandas, statsmodels) now load on first use instead of at import. Starting the MCP server no longer pays for them, cutting `import medmcp_cohort.server` from ~8.5s to ~0.8s and the stack-discovery handshake from ~9.3s to ~1.2s on aarch64. `medmcp_cohort.engine` resolves its exports lazily (PEP 562), so its public API is unchanged.

### Removed

- `summarize_cohort`, `qc_report`, `regress`, `survival` and `impute`: moved to
  medmcp-stats, so every statistic, table and figure is in one stack. They work
  there on the CSV that `export_cohort` writes: `table_one` (Table 1),
  `describe_table` (missingness and data quality, with skewness), `regress`
  (mixed models take `subject`), `survival_analysis` (Kaplan-Meier; Cox with
  `covariates` or `cox=True`) and `impute` (writes an imputed CSV). Their engine
  code and tests went with them (history imported into medmcp-stats). The
  non-binding ordinal/skew advisories of `qc_report` are replaced by
  `describe_table`'s type and skewness columns and the advisories of stats'
  `compare_groups` and `correlate`.

- Dependencies ehrapy, lifelines, tableone and scikit-learn (direct): nothing
  imports them any more (ehrapy only computed `qc_report`'s metrics). Without
  ehrapy the lock no longer contains scikit-misc, which has no aarch64 wheel, so
  the arm64 image no longer installs a C/Fortran toolchain and `uv sync` works on
  aarch64 hosts without gfortran. scipy, imported by `extract_lesion_volume`, is
  now declared directly.

### Fixed

- Dataset tools only move or delete files they wrote themselves; a file of yours with a matching name is left alone.
- Tool results: what you need to hear (a study stored twice, b-values to split, partial coverage, a file name the image contradicts) now comes first as a few short lines the assistant passes on. Before, these facts were buried in long outputs and often not mentioned.
- Workbook date columns and columns mixing numbers and text (`1.5` next to
  `<1`) no longer stop `ingest_table`/`merge_biomarkers` with an `.h5ad` write
  error; they are kept as text, as the CSV path gives them, and decimal-comma
  columns in a workbook become numbers as in the CSV path.

- `define_cohort` never overwrites its input cohort. The default output name
  is `<input name>_filtered` (it was `cohort`, which in the input's own folder
  replaced `cohort.h5ad` with its filtered subset), and a `name` whose `.h5ad`
  is the input (or a link to it) is refused with the alternative.
- The selection tools steer the model instead of relying on a plan-first core.
  Every result that is not a confirmation carries `confirmed: false`
  (`confirm_selection`: `true`); `select_series` and `review_selection` end
  with a `next_step` (the exact `review_selection` / `confirm_selection` call
  and "nothing is confirmed until confirm_selection returns confirmed_path"),
  and their `_render` says NOT CONFIRMED. Rehearsal answers had said
  "Confirmed" without calling `confirm_selection`.
- Questions instead of silent filters: `select_series` returns `questions`
  when one filter alone (description / visit text, `exclude_derived`, plane,
  3D, slice thickness) removes every match of sessions the other criteria
  keep (e.g. an angiogram whose description lacks the text asked for), with
  the session ids, the removed series and the options. `review_selection`
  returns `questions` too: one per row to decide with its series and
  `exclude`, one for sessions a filter left without a series, one for
  derived-only picks.
- A `missing` review row names the series a selection filter removed and the
  filter ("only #201 'T2 COR MPR' (derived/reformatted, coronal, 3D), removed
  by exclude_derived") instead of "no T2 series"; the `confirm_selection`
  exclusion reason (and so the flow diagram) says "no T2 series left: only one
  removed by exclude_derived".
- `query_index` accepts `session_date`, `days_since_first_session`,
  `acquisition_time`, `series_number` and `series_uid` (and reads
  `acquisition_date` / `study_date` as `session_date`), takes up to four
  `group_by` fields, and an unknown field's error points per-session picks to
  `select_series` + `review_selection`; a per-session grouping says it is no
  pick.
- `notice`, `confirmed`, `summary`, `questions`, `next_step` and `_render`
  lead every result (text and structured output), so truncated outputs keep
  them.
- Every index-reading tool failed over MCP with "Output validation error: None is not of type 'string'": `notice` now allows null, and a test checks all output schemas for fields that default to None.

- `check_dataset` crashed (`ValueError: could not convert string to float:
  ''`) on copies with an AcquisitionTime but no SeriesNumber (IDC
  VAREPOP-APOLLO, MIDI-B synthetic validation).
- MRIQC JSON results below `derivatives/` were reported as orphan sidecars
  (ds007345: 20 false `sidecar_without_image`).
- `nifti_vs_sidecar` compared ReconMatrixPE along the NIfTI axis of the same
  letter as PhaseEncodingAxis; a resliced sagittal 3D (Philips, ds005713) was
  compared along the slice axis. The axis now follows
  ImageOrientationPatientDICOM.

- Visit folders named by dates in any common format were not visits: every
  visit of a person collapsed into one session, and with study-code subject
  folders (`MSB-0231/15.01.2021/`) each visit became a person. One recogniser
  now reads `YYYYMMDD`, `YYYY-MM-DD`, `YYYY_MM_DD`, `YYYY.MM.DD` and
  `DD.MM.YYYY`, after `ses-` / `visit-` / `scan-` / `date-` and before free text
  or a time (`2021-01-15 MRT Kopf`, `20210115_143000`), inside BIDS or not; a
  date folder is never the subject. An impossible date stays an undated visit
  with the `invalid_session_date` note.
- A PatientID shared by different people (`ANONYMOUS`, `0000`, a reused id)
  merged them silently. Different PatientNames (different family names,
  neither containing the other) or, without names, birth dates (for
  placeholder ids also sex or the patient folder) now split the subject into `<id>-p1`,
  `<id>-p2` ..., noted per row and reported as `shared_patient_id`; one person
  exported twice stays one subject.
- BIDS: `sourcedata/`, `code/` and `stimuli/` were indexed as raw data (the
  source DICOMs added subjects and sessions) and `.bidsignore` was not read.
  Both are now left out and listed (`bids_folder_skipped`, `bidsignored`).
  Sidecar fields follow the BIDS inheritance principle (dataset-, subject- and
  session-level JSON merged top-down, nearest wins), so inherited TR, field
  strength and dates are read and inherited files no longer cause false
  `image_without_sidecar` / `sidecar_without_image` findings.
- Dates up to 1925 were all dropped as placeholders, also anonymiser-shifted
  real visits (CTP DateShift). Now only the placeholder values 1900-01-01,
  1899-12-30, 0001-01-01 and 1970-01-01 are rejected per value; other early
  dates are kept when the subject has a plausible timeline of several distinct
  dates, or the dataset is shifted as a whole and some subject has one, so
  intervals and order survive. A lone early date without any timeline is still
  a placeholder (openneuro-ds003688 unchanged).
- Undated `pre` / `post` sessions were ordered alphabetically (post first);
  `screening` < `baseline` / `pre` < `intra` < `post` < `followupN` now.
- The DICOM date fallback ends with ContentDate (secondary captures and
  post-processing exports); the order StudyDate, AcquisitionDate,
  AcquisitionDateTime, SeriesDate, ContentDate is documented.
- Siemens MOSAIC: `n_slices` was the number of files (volumes); it is now
  NumberOfImagesInMosaic or the CSA header's count, empty and noted without
  either.
- Flat names with visit codes (`P001_V1_T1.nii.gz`, also `day`, `month`, `fu`)
  give subject and visit.
- DICOM files never opened: AGFA exports named `011-0001.img` (any file whose
  extension is not plainly something else is now checked for the DICM magic;
  an `.img` next to an `.hdr` stays Analyze) and gzip-compressed `.dcm.gz`
  instances (dcm_qa's Philips enhanced exports, 7373 files).
- Media directories under other names (Philips `DIRFILE`, `DICOMDIR-bigEnd`,
  `DICOMDIR-empty.dcm`) became phantom series; they are recognised by their
  SOP class now.
- Unrelated instances without SeriesInstanceUID in one folder were one
  pseudo-series; they are grouped by study, SOP class, modality, matrix,
  description and number, and reported as `missing_series_uid`.
- MGH/MGZ, MINC, Analyze, PAR/REC and ECAT images were silently ignored; they
  are indexed from their headers. CIFTI-2 files were `unreadable_nifti`; they
  are non-image rows. AFNI, MRtrix, NumPy, GIFTI and tractography files are
  listed as `unsupported_image_format`.
- One person under several PatientIDs (CBIS-DDSM puts side and view in the
  id) is reported as `split_patient_id`; nothing is merged.
- A BIDS file without `ses-` folder next to sessions of its subject is a
  subject-level file, not a visit (openneuro-ds004869: 8 PET visits).
- A sidecar SeriesDescription naming another sequence wins over the BIDS
  suffix (openneuro-ds004265 `acq-FLAIR1_T1w`), noted.
- Per-subject key-value files (ACDC `Info.cfg`) are collected into
  `key_values_<name>.csv` and listed in the tables; `BodyPartExamined` is no
  longer taken for a date column.
- Mask series under an image modality (CBIS `ROI mask images`, 1-bit pixels)
  are masks.
- `nifti_vs_sidecar` for ReconMatrixPE is info, not an error (Philips,
  resampled or cropped data differ legitimately).
- The layout-robustness corpus has no known gaps left
  (`tests/layouts/known_gaps.py`: 42 -> 0) and seven new variants.

- Subject ids in file names: a folder named like a sequence, split or
  container (`T1/`, `images/`, `imagesTr/`, `labelsTr/`) whose files start with
  varying case ids takes the subject from the file name. IXI: 2 subjects (the
  `T1/`, `T2/` folders) -> 582, as the file names; MSD tasks: 3 -> one per
  case (Heart 30, Hippocampus 390, Prostate 48, Spleen 61), `imagesTs` a `test`
  collection, `labelsTr` linked segmentations, nnU-Net channels named from
  `dataset.json`.
- WMH 2017: 630 subjects -> 170 cases (60 training, 110 test). `orig/` and
  `pre/` are versions of one case (`pre` derived), `wmh.nii.gz` and the
  observer `result.nii.gz` are segmentations, and the
  `additional_annotations/observer_*` tree adds masks to the existing cases;
  `3DT1` is T1 (was unknown).
- Segmentations by folder: an unlabelled file below a label, mask or
  annotation folder is `segmentation`; `wmh` and `lesion` in a file name mark a
  mask. FSL `*_brain` copies are derived, `FLAIR_to_T1_warped` is FLAIR (was
  T1), and `day0` / `day7` folders are sessions.
- ReMIND: all 670 MR series (ImageType `ORIGINAL\PRIMARY\MPR`, Siemens 3D
  sequences reconstructed in their acquisition plane) were marked derived, so
  `exclude_derived` dropped every scan. `ORIGINAL\PRIMARY\MPR` with no other
  derived ImageType value, no reformat word in the description and regular
  slices is now an acquisition; vs-bids' `MPR cor` and `Reformatted` and every
  `DERIVED\SECONDARY\MPR` series stay derived.
- DICOM without PatientID and PatientName grouped all such studies under one
  empty subject; each study is now its own subject `study-<StudyInstanceUID>`.
  Same-date studies whose MR series come from scanners of different
  manufacturers are separate visits (dcm_qa `DEV`: a GE and a Siemens study on
  2018-09-18). dcm_qa now has 26 DICOM subject-visits, as the ground truth.
- BIDS session labels holding a date (`ses-20181104`, openneuro-ds005096) were
  ignored, so a dataset dated only by its folder names had no intervals. The
  label is now the session date when no sidecar or table gives one; an
  impossible date (`ses-20181404`) is noted and reported, never parsed into
  another date. Date-named session folders outside BIDS are read the same way.
- Nested NIfTI layouts with processed copies (LUMIERE:
  `Patient-001/week-044/{T1,CT1,T2,FLAIR}.nii.gz` plus
  `HD-GLIO-AUTO-segmentation/registered/…` and `DeepBraTumIA-segmentation/…`)
  gave one subject per processing folder: 3,774 subjects and 4,232 sessions
  instead of 91 patients and 638 timepoints. Processing folders below a subject
  or session folder now keep their files with that subject and session and mark
  them derived; timepoint folders with a suffix (`week-000-1`) are sessions; a
  container folder below the session (`.../week-010/nifti/`) is not the subject.
- `CT1` (contrast-enhanced T1) was labelled CT. It is now T1 with contrast `yes`.
- ReMIND's pre-operative and intra-operative studies (both on the shifted date
  1982-12-25) were merged into one session per patient. Same-date studies whose
  descriptions name different treatment timepoints and whose scan times do not
  interleave are now separate sessions; one visit stored as many studies
  (UPENN-GBM: 158 study UIDs, 30 visits) stays one session.
- Enhanced multi-frame DICOM reported frames as slices (520, 64, 256 for
  dcm_qa_enh). `n_slices` now counts slice positions from the per-frame
  functional groups (40, 32, 32), `n_frames` the frames, and `problems` says
  what the rest are; slice spacing and coverage are measured for these series too.
- Sequence names of the soft-tissue-sarcoma collection: `T2ST` (Philips STIR) was
  T2, `Aligned_STIRtoPET_BOX` (an MR registered to PET) was PET, and `AXT1`,
  `AXIALT1`, `AXIALT2 FSE FS`, `*AXT2SP` and `AX IR` were unknown.
- `select_series` with `sequence: ["unknown"]` returned nothing: the series
  asked for by name were dropped as unknown values.
- `select_series` with `subjects` matched ids exactly only, so `"001"` found no
  BIDS subject `sub-001` and nothing said so. Case and a `sub-` prefix are now
  ignored, and ids matching nothing are returned as `subjects_not_found`.
- Localizers without a localizer word were selected: vertebra-counting scouts
  (`COUNTING`, `T1 SAG COUNTING`) and Hitachi `L-Spine_*` scanograms (2D, at most
  5 slices spaced at least twice their thickness apart).
- Reformats marked only by name or by ImageType `PROJECTION IMAGE` were not
  derived (cmb-mml `COR T1 MPR`, ORIGINAL\PRIMARY\PROJECTION IMAGE). Names with
  `MPR`, `MIP`, `reformat` or `Processed_CaPTk` now mark a series derived.

### Changed (stale index)

- A query tool (`summarize_dataset`, `select_series`, `query_index`,
  `check_dataset`, `identify_body_regions`, `pixel_second_opinion`,
  `review_selection`, `confirm_selection`) that finds a stale index rebuilds it
  in the same call when the folder holds at most 20,000 files
  (`MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES`) and says so in a new `notice` key
  (said first via `_render`); above that it still refuses with the exact
  `index_dataset` call. Rehearsal R3/U5: after a refusal the model read the old
  `.medmcp/dataset_summary.json` and an old `<name>_confirmed.csv` instead.
- The old index, its summary and side files, the files computed from it and
  every selection, review and confirmation whose recorded index hash no longer
  matches are moved to `<index folder>/archive/<UTC time>_<what>/` with an
  `ARCHIVED.txt`, on a rebuild, on a refusal and on an `index_dataset` call
  whose rows changed (an unchanged re-index keeps everything). Archived
  summaries get `stale: true`, an "OUT OF DATE" `note` and description;
  archived confirmations lose `medmcp_selection_confirmation`, so the core
  refuses to roll them out.
- `select_series`, `review_selection` and `confirm_selection` writing a name
  that exists from an earlier run archive the earlier files (a new manifest
  supersedes its review and confirmation) and say so, instead of overwriting
  them or leaving them beside the new ones.
- `review_selection` and `confirm_selection` refuse a selection made against
  another version of the index, archive it and name the `select_series` call
  (with its criteria) that makes it again; `confirm_selection` did not check
  the index before.
- A stale `<dataset>/.medmcp` index is rebuilt from `<dataset>` even when the
  folder was moved or copied since; `index_problems.csv` of an earlier index no
  longer outlives a re-index without problems.

