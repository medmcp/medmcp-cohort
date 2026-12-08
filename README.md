# medmcp-cohort

An [MCP](https://modelcontextprotocol.io) stack for **imaging datasets and clinical
cohort assembly** in the [medmcp](https://github.com/medmcp) ecosystem. A local LLM plans and sequences the
tools; every call is gated behind an explicit user approval.

It indexes an imaging folder (DICOM, NIfTI, BIDS or a mix) into one table with a
row per series — subject, session and date, sequence, contrast, plane — so that
"what is in this folder", "how far apart are the sessions" and "only the coronal
ones" are answered by a tool, not by a script. It assembles a cohort from tabular clinical data (EDSS, age, demographics), folds
in imaging-derived biomarkers (e.g. MS lesion volumes from segmentation masks),
selects patients by inclusion/exclusion criteria — cross-sectional or
longitudinal — and exports the cohort as a CSV (and its imaging folders).

It selects and assembles data; it does not test it. Every statistic, table and
figure — Table 1, missingness report, comparisons, correlations, regression,
survival, imputation, plots — is a tool of
[medmcp-stats](https://github.com/medmcp/medmcp-stats), which reads the CSV that
`export_cohort` writes.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are
> **not licensed for clinical use**.

---

## Design

- **AnnData cohort.** The cohort is an [AnnData](https://anndata.readthedocs.io)
  `.h5ad` (patients/visits = observations) carried through the workspace between
  stateless, approval-gated tool calls — so the assembly is replayable and the
  provenance travels with the file. `export_cohort` turns it into the CSV that
  medmcp-stats reads.
- **Statistics in one place.** Nothing here tests, models or plots; a tool that
  computes a statistic from a table belongs in medmcp-stats, so there is one
  place for each kind of answer.
- **Subject ids are resolved from the data, not hardcoded.** Clinical `1` vs
  imaging `Patient-1` vs `sub-001_ses-02` vs `BraTS20_Training_001` are reconciled
  by inferring the extraction that yields a clean 1:1 match. Confident cases match
  automatically; ambiguous ones are **escalated to the user** (with a sample
  mapping + an `id_pattern` override), never guessed.
- **Outputs stay in the workspace.** An `output_dir` / `output_path` outside the
  workspace (`MEDMCP_WORKSPACE`, or the one bind mount of the stack container) is
  refused before anything runs; without either (a development install) nothing is
  enforced. An explicit output in a data folder (next to the input, inside an
  indexed dataset) is written with a `notice` that later work may take it for
  source data.
- **Longitudinal aware.** Subject × session (timepoint) is first-class across
  ingestion, extraction, and merging.

## Tool inventory

| Tool | Description |
|---|---|
| `index_dataset` | Walk a DICOM / NIfTI / BIDS folder (headers only) and write `series_index.csv`, one row per series, plus `dataset_summary.json`. |
| `summarize_dataset` | From the index: sessions and dates per subject, availability table, intervals between sessions (first → second and all consecutive pairs, pandas statistics) with the tables as markdown, plane/scanner/modality tallies, missing required sequences, and with `group_by="study_description"` (or `"session_id"`) subjects / sessions / series per visit description plus subjects per combination (`Intraop + Preop`). Names the clinical tables that may hold dates when the images have none. |
| `select_series` | Filter the index by sequence, contrast, plane, modality, 3D, slice thickness, session (a number, or `first` / `last` per subject), subjects, collection, series description and study (visit) description text (`description`, `study_description`: case-insensitive substrings or `re:` regular expressions), same-session co-occurrence (`require_in_session`) and per-subject requirements across visits (`require_in_visits`: e.g. a 'tumor seg' in the pre-op study and a 'tumor_residual seg' in the intra-op study, with subjects counted per item and for all together) → manifest CSV + per-criterion counts. Reformats are selected by default; localizers, masks and non-image objects are held back and counted. When one filter (description or visit text, `exclude_derived`, plane, 3D, slice thickness) alone leaves sessions without any match that the other criteria keep, `questions` asks the user whether to include them (with the session ids and the removed series); a filter removing at least as many sessions as it keeps is taken as deliberate. `next_step` gives the `review_selection` call. |
| `query_index` | Count series, sessions and subjects of the index matching a filter on any index column (`series_description` / `study_description` / `path` / `image_type` by substring or `re:`, the others exactly), per combination of up to four `group_by` fields (dates and times: `session_date`, `acquisition_time`; `acquisition_date` / `study_date` read as `session_date`) → markdown + `query_groups.csv`. Answers "how many X per Y" without grepping the index; an unknown field lists the valid ones and points per-session picks to `select_series` + `review_selection`. |
| `review_selection` | Before a roll-out of a pipeline that reads several series per session: a DRAFT table, one row per subject × session × role (e.g. `T1`, `T1+contrast`, `FLAIR`), that describes every candidate (slices, thickness, plane, coverage along the slice normal, 3D overlap and time gap to the others, kernel, derived flag, study and series). It decides alone only where nothing is lost (localizers and masks, a reformat next to its original, the requested plane or CT kernel, identical copies); quality preferences (`most_slices`, `full_coverage`, `prefer_3d`, `thinnest_slices`, `highest_inplane_resolution`, `latest_series`, `earliest_series`) decide only when passed as `prefer`, else they make a suggestion. Statuses — `ok`, `only_derived` (only a reformat / processed copy exists), `needs_decision` (alternatives with a suggestion, complementary AP/PA or b0 + b-value series, file name vs header conflict, unconfirmable contrast, CT kernels to choose, a 3D series in another plane to reslice, same-day studies kept as separate sessions: `same_visit?`), `multiple_stations` (different parts of the body — slabs or stations in any orientation: not alternatives) or `missing` → `<name>_review_DRAFT.csv` + `.html` + `.json`. Sessions with radiographs only (CR/DX) are set aside as "no cross-sectional imaging", not counted as missing an MR/CT role; sessions whose every image series is also stored in another session (dcm2niix `Ref/` NIfTI next to its `In/` DICOM, a study exported twice) are set aside as repository copies and counted once. |
| `confirm_selection` | Only with the user's reply quoted verbatim (`user_reply`; self-written notes such as "User approved" or "Automatic confirmation" and calls seconds after the review are refused). Apply the user's overrides (a series, or `exclude`), refuse an `exclude` or a single part of a `multiple_stations` row the reply does not ask for (no sentence that leaves out that subject, session, series or side), refuse while a `needs_decision` / `multiple_stations` row is open, write `<name>_confirmed.csv` (exactly one series per role per subject-session, the layout the core's roll-out binds by role) and `<name>_confirmed.json` (the core's confirmation record, `medmcp_selection_confirmation: 1` with `confirmed_csv` and `role_labels`, plus this stack's provenance: SHA-256 of the manifest, source selection and index, rule version and order, every decision and override with time, the user's reply, note, counts). |
| `check_dataset` | Find discrepancies from the index: names vs image headers, folder subject vs PatientID, session order and dates, sex/age across sessions, protocol outliers and drift, missing scans and sidecars, broken series, series stored twice (same SeriesNumber + AcquisitionTime under other UIDs, listed per session in `stored_twice`) apart from repeated acquisitions, NIfTI header vs sidecar, NIfTI masks whose grid (shape, spacing, orientation, origin) matches no image of their session → `discrepancies.csv` with severities. Headers only: whether a mask fits its image in content is `qc_segmentation` (medmcp-tptbox). |
| `identify_body_regions` | Ask an image model (BiomedCLIP, CPU, local; the `pixels` extra) which body region each series shows (head, neck, chest, heart, breast, abdomen, pelvis, spine or extremity), from one to three slices per series. A guess is kept only at probability ≥ 0.8, otherwise the series is `unsure`; afterwards `check_dataset` reports series whose header names another region than the image shows. |
| `pixel_second_opinion` | Ask an image model (BiomedCLIP, CPU, local; the `pixels` extra) about series whose headers say nothing: for brain MR with an `unknown` or low-confidence sequence a T1 / T2 / FLAIR hint (only at probability ≥ 0.71: on 1,658 open brain MR series 837 of 842 such hints were right, 57 % of T1/T2/FLAIR series got one; DWI/ADC/STIR/PD looks get none), and a body region where the header names none → `pixel_hints.csv` (`pixel_source = "pixels, unverified"`). Header labels are never changed and selection never uses hints; `summarize_dataset`, `review_selection` (missing rows) and `check_dataset` (`pixel_hint`, info) quote them as "header: unknown; pixels suggest FLAIR (0.91), unverified". `index_dataset(pixel_hints=True)` runs it after indexing (off by default). |
| `ingest_table` | Read a CSV/TSV/XLSX (clinical scores, demographics) into an AnnData cohort; optional `session_col` for longitudinal data. |
| `define_cohort` | Select a sub-cohort by inclusion/exclusion criteria (e.g. females 40–50) → filtered cohort + a CONSORT-style flow. |
| `flow_diagram` | Participant flow diagram (CONSORT-style: main boxes down, exclusion boxes to the side) for CONSORT / STARD / STROBE / CLAIM, chained from the files the selection tools wrote: the `select_series` flow, the `confirm_selection` record (sessions left out at review, series not chosen for a role), exclusion lists (subject / session / series + reason, e.g. failed QC or failed segmentation), chosen `check_dataset` findings and a `define_cohort` flow. Counts per box in subjects, sessions and series, all computed from those files → PNG + SVG + PDF + `<name>_counts.csv` (per step and reason). |
| `export_cohort` | Materialize a cohort as a directory: filtered clinical CSV + the matching imaging folders (id-resolved). The CSV alone is the hand-off to medmcp-stats. |
| `extract_lesion_volume` | Voxel-spacing-aware lesion volume (mL) + lesion count from NIfTI masks; longitudinal via `session_pattern`. Without `mask_glob` it finds the masks MedMCP's segmentation stacks write beside each FLAIR (`*_label-lesion_desc-<method>_mask.nii.gz`, or the older `*_seg-lst` / `*_seg-flames` names). |
| `merge_biomarkers` | Join a biomarker table onto the cohort by auto-resolved subject (and session) id; reports coverage + unmatched ids. |
| `transform_table` | Read one table or a glob of many (CSV/TSV/Excel, JSON, JSON Lines, `Key: value` files such as `Info.cfg`, `#`-commented TSV such as a GDC MAF, each optionally `.gz`) and reshape it with named steps: filter, select/drop/rename, derive (arithmetic and string functions over columns, no free code), pivot long → wide, aggregate per group (count/sum/mean/any …, optionally over rows meeting a condition), join (also by key and nearest date within N days: matched date, distance in days, unmatched rows counted), concat, sort, distinct → one CSV + `<name>.transform.json` (inputs with SHA-256, every step, rows before/after). Use it instead of a script; it computes no statistics. |
| `plan_batch` | Plan a per-subject (and session) pipeline roll-out over the cohort: id-resolve each subject to its imaging folder, glob each input role (not matching masks or registered images MedMCP tools wrote beside the scans unless the glob names `desc-`), write a reviewable `<cohort>_batch_plan.csv`, flag missing or ambiguous rows. |

`qc_report`, `summarize_cohort`, `regress`, `survival` and `impute` moved to
medmcp-stats as `describe_table`, `table_one`, `regress`, `survival_analysis`
(Cox with `covariates`) and `impute`, working on the exported CSV.

### Where outputs go

This stack follows MedMCP's file convention (`src/medmcp_cohort/_outputs.py`,
copied from medmcp-template; NAMING.md there):

- The **dataset index** and everything the dataset tools write next to it
  (summaries, selections, reviews, confirmations, findings, pixel hints) stays
  in the data folder's `.medmcp/` (or the `output_dir` given), as before.
- **Everything else** goes to `<workspace>/results/medmcp/cohort/` when
  `output_dir` is left out, each file with a `.json` sidecar (`Sources`,
  `GeneratedBy`, `Parameters`, `Created`; a JSON result gets
  `<name>_provenance.json`). A folder the user names (`output_dir`) is used as it
  is, and a file name the user gives (`transform_table`'s `output_path`) exactly.

| Tool | Writes (default folder `results/medmcp/cohort/`) |
|---|---|
| `ingest_table` | `<table>.h5ad` |
| `define_cohort` | `<cohort>_filtered.h5ad`, `<cohort>_filtered_flow.json`, `<cohort>_filtered_flow-figure.png` (or `<name>…` with `name`) |
| `merge_biomarkers` | `<cohort>_merged.h5ad` |
| `export_cohort` | without `scans_dir`: `<cohort>_clinical.csv`; with `scans_dir`: the folder `<cohort>_export/` holding `clinical.csv` and the copied or linked scan folders (its sidecar `clinical.json` lists them) |
| `flow_diagram` | `<name>.png/.svg/.pdf` (one sidecar `<name>.json`), `<name>_counts.csv` |
| `plan_batch` | `<cohort>_batch_plan.csv` |
| `extract_lesion_volume` | `<masks folder>_lesion_volumes.csv` |
| `transform_table` | `<first input>_transformed.csv` + `.transform.json` (the step log) |

Masks, label maps, registered images and set folders that other stacks write
beside the scans (`<stem>…_desc-<method>[_<suffix>]`, `<stem>_desc-<method>/`)
are not indexed as series, nor are their sidecars and `_dseg.tsv` tables; see
`engine/derivatives.py` for the rule.

### Dataset index

`index_dataset(dataset_dir)` writes into `<dataset_dir>/.medmcp/` (or `output_dir`):

| File | Content |
|---|---|
| `series_index.csv` | One row per DICOM series or NIfTI image. |
| `dataset_summary.json` | The compact summary the tool returns. The MedMCP core quotes its `description` when a chat names the folder (see `dataset_index` in the image label). |
| `index_problems.csv` | Unreadable or damaged files (`unreadable_dicom`, `damaged_dicom`, `unreadable_nifti`, `damaged_nifti`), zero-byte or unrecognised files without extension next to DICOM (`empty_file`, `unrecognised_file`), folder symlinks (`symlink_loop`, `symlink_not_followed`; never followed), BIDS folders and files left out (`bids_folder_skipped`, `bidsignored`), what MedMCP tools wrote beside the scans (`medmcp_derivatives_skipped`: one line with the count), empty folders, sidecars without image, session folders without images (only when there are any). |
| `tables.csv` | Tabular files (CSV/TSV/XLSX) found in the folder: path, rows, column names and which columns look like a subject id, a date, a time span or a visit label. Header rows only; nothing is computed from them. |

`check_dataset` adds `discrepancies.csv` (see below). `summarize_dataset` adds `sessions.csv`, `availability.csv`,
`session_intervals.csv`, `sessions_without_date.csv`, `missing_required.csv` and `groups_by_<field>.csv` (with `group_by`); `select_series` adds
`<name>_series.csv` and `<name>_criteria.json` (the criteria as applied, the
per-criterion flow, which `flow_diagram` reads, and the index's SHA-256);
`review_selection` adds `<name>_review_DRAFT.csv/.html/.json` and `confirm_selection`
`<name>_confirmed.csv/.json` next to them. Both accept the dataset folder in
place of the index path. `.medmcp/` and other hidden folders are never indexed.

**Columns of `series_index.csv`** (stable names): `dataset`, `collection`, `subject_id`,
`session_id` (one exam: a DICOM study with its copies and fragments, or a BIDS / folder
session), `session_date`, `session_index`, `days_since_first_session`,
`days_basis` (`date`, or `label_weeks` / `label_days` / `label_months` / `label_years` when the days
come from a session label such as `week-012` rather than from dates; empty without days), `visit_id`
(the day for DICOM exams sharing one, else the session), `study_relation`, `related_study_uid`
(see *Several studies on one date*), `study_uid`, `study_description`, `series_uid`, `series_number`, `acquisition_time` (`HH:MM:SS`), `path`, `input_kind`
(dicom\|nifti\|bids\|metaimage\|nrrd), `modality`, `body_part`, `series_description`, `sequence`,
`sequence_evidence`, `sequence_confidence` (high\|medium\|low), `contrast`
(yes\|no\|unknown), `contrast_evidence`, `plane`
(axial\|coronal\|sagittal\|oblique\|mixed\|unknown), `plane_evidence`, `obliquity_deg`,
`is_3d`, `voxel_x_mm`, `voxel_y_mm`, `voxel_z_mm`, `slice_thickness_mm`,
`n_slices` (distinct slice positions for enhanced multi-frame DICOM; slices per mosaic for Siemens
MOSAIC), `n_frames` (images: DICOM instances, MOSAIC volumes, or all frames of an enhanced series), `tr_ms`, `te_ms`, `ti_ms`, `image_type`, `is_localizer`,
`is_derived`, `object_kind` (image\|mask\|non_image), `manufacturer`, `model`, `field_strength_t`, `age_at_scan`, `sex`,
then the raw header fields `check_dataset` compares — `bids_suffix`, `name_text` (file-name tokens of a
non-BIDS NIfTI), `protocol_name`, `scanning_sequence`, `contrast_agent` (empty when the tag is absent,
`(empty)` when present but blank), `header_patient_id`, `matrix`, `plane_nearest`, `n_orientations`,
`instance_gaps`, `slice_spacing_spread_mm`, `center_mm` (stack centre `x;y;z` in mm), `extent_mm`
(through-plane coverage: span of the slice positions plus one slice), `z_min_mm` / `z_max_mm`
(head-foot range of the stack's corners in patient space, + = head; DICOM and NIfTI agree),
`z_coverage_share` (that range over the widest of its exam and modality: 0.24 for lung bases
in an abdominal CT), `x_min_mm` / `x_max_mm` (left-right range in patient space, + = patient
left as in DICOM; empty for a NIfTI whose affine is not in scanner coordinates), `laterality`
(`left`, `right`, `both sides` or `unknown`: from that range against the midline x = 0, else
from DICOM Laterality / ImageLaterality / FrameLaterality or side words in the name),
`laterality_evidence`, `laterality_conflict` (the name or header says another side than the
geometry: ACRIN 721 "LEFT/T2_" stations on the right), `kernel` (CT ConvolutionKernel), `b_values` (diffusion shells, `0;1400`,
b-values within 50 s/mm² are one shell; from DiffusionBValue, the GE / Siemens / Philips
private tag under its creator, or a `.bval` file; empty for ADC maps), `n_b_values`,
`max_b_value`, `images_per_position` (2 for b0 and b1400 in one series; volumes of a 4D
NIfTI), `diffusion_role` (`acquired`, `trace`, `computed`, `ADC`, `map`), the BIDS entities
`run`, `acq`, `ses` and all of them as `bids_entities` (`ses-01_acq-mp2rage_run-01`), `header_issues`
(NIfTI vs sidecar, qform vs sform) — and `problems`.

**Keys of `dataset_summary.json`** (stable; `schema_version` is bumped when they
change):

| Key | Meaning |
|---|---|
| `schema_version`, `tool`, `tool_version`, `created` | Index layout version, writer, stack version, UTC timestamp. |
| `dataset`, `dataset_dir`, `index_path`, `summary_path`, `problems_path` | Name (BIDS `Name` or folder name) and absolute paths (`problems_path` is null without problems). |
| `newest_mtime`, `n_files_seen` | Newest modification time found in the folder (UTC) and files visited. |
| `engine`, `fingerprint` | Hash of the indexing code, and `{version, n_files, newest_mtime, digest, names}` of the folder (only files count; `digest` covers every file's relative path, size and modification time, `names` their relative paths; an index from before the digest is compared on count, newest time and `names` where it has them until it is re-indexed; dot folders, the index's own folder and what MedMCP tools wrote beside their sources skipped). Every tool that reads the index compares both; a folder too large to walk in 10 s is reported as not checked in the result's `notice`, never taken as current. Selection and confirmed manifests are refused by the table and batch tools when their index is gone, rewritten or stale. A stale index (other rules, files added, removed or changed) is rebuilt in the same call when the folder holds at most 20,000 files (`MEDMCP_COHORT_AUTO_REINDEX_MAX_FILES`, 0 turns it off; the result's `notice` says so); a larger one is refused with the `index_dataset` call that rebuilds it. Either way the old index and every summary, check, selection, review and confirmation made against it move to `<index folder>/archive/<UTC time>_<what>/` (with `ARCHIVED.txt`); an archived summary carries `stale: true` and an "OUT OF DATE" `note`, an archived confirmation loses the core's roll-out marker. Only files the stack wrote itself move, are deleted or marked (size and SHA-256 recorded in `.medmcp-cohort/written.json` of the folder); a file of yours with such a name, or one you changed since, stays where it is. |
| `n_subjects`, `n_sessions`, `n_series` | Counts; a session is one exam: a DICOM study (with its copies and fragments, or the studies one exam was split into) or a session label (BIDS/NIfTI). |
| `same_day_studies` | DICOM studies sharing a patient and day: `{n_days, n_separate_exams, n_same_exam, n_copies, n_fragments, note}`; `note` is one plain sentence (empty when no day holds two studies). |
| `sessions_per_subject` | `{min, median, max}`. |
| `n_subjects_with_2plus_sessions` | Subjects with follow-up. |
| `input_kinds`, `modalities`, `sequences`, `planes`, `contrast` | `{value: n_series}` each. |
| `date_coverage` | Text: "n sessions with a usable date / n sessions". |
| `n_sessions_with_date`, `first_session_date`, `last_session_date` | Date coverage as numbers (dates null when there are none). |
| `n_unknown_sequence`, `n_low_confidence_sequence`, `n_unknown_plane`, `n_unknown_contrast` | Series whose label is unknown or low-confidence. |
| `n_localizer`, `n_derived` | Localizer/calibration series; derived series (reformats, vendor-processed images, maps). |
| `object_kinds` | `{image, mask, non_image: n_series}`; masks are segmentations, non-image objects are reports, dose records and screenshots. |
| `collections` | `{collection: {n_subjects, n_sessions, n_series, max_sessions_per_subject}}` when subjects lie under several branches of the folder (e.g. `cross_sectional/raw`, `longitudinal/raw`); `{}` otherwise. |
| `collections_note` | Plain sentence to show with the totals when there are collections; empty otherwise. |
| `n_tables`, `tables`, `tables_path` | Tabular files found; up to 8 of them as `{path, n_rows, n_columns, subject_columns, date_columns, time_columns, session_columns}` (those with date or time columns first); path of `tables.csv` or null. |
| `n_series_with_problems`, `n_problems`, `problems`, `problem_examples` | Series with a note; dataset-level problems in total, per kind, and up to three example paths per kind. |
| `description` | One line for the MedMCP core to quote: subjects, sessions and series, the most frequent modalities and sequences, tables and unopened archives; never a folder, file or patient name; header labels that are not plain words count as `other`; at most 400 characters. |

`schema_version` is 8: version 8 made a DICOM session one exam and added `visit_id`,
`study_relation`, `related_study_uid`, the coverage, kernel, b-value and BIDS entity
columns and the sequences `T1map`, `MP2RAGE_INV1` and `MP2RAGE_INV2`; version 7 added `engine` and `fingerprint` (an index without
them is stale); version 2 added `collection`, `object_kind` and the plane
value `mixed`; version 3 added the raw header fields for `check_dataset`; version
4 added `acquisition_time` and `extent_mm`, version 5 `study_description` and
`n_frames`, version 6 `days_basis` (an index of version 3 to 5 still loads, with
the newer columns empty). An index of an older version is refused with a request to re-run
`index_dataset`.

**Localizers and derived series.** A series is a localizer by its name (scout,
survey, topogram, counting ...), by ImageType `LOCALIZER`, or when it is a 2D MR
stack of at most 5 slices spaced at least twice their thickness apart (Hitachi
`L-Spine_SAG` scanograms carry no localizer word). Several orientations alone
never make a localizer (angled multi-block axial spine stacks are diagnostic).
A series is derived by ImageType (`DERIVED`, `SECONDARY`, `MPR`, `REFORMATTED`,
`MIP`, `PROJECTION IMAGE`, subtraction) or by a description naming `MPR`, `MIP`,
a reformat or `Processed_CaPTk`. Exception: `ORIGINAL\PRIMARY\MPR` with no other
derived ImageType value, no reformat word in the description and regular slices
(one orientation, even spacing, no missing instances) is an acquisition — Siemens
3D sequences reconstructed in their acquisition plane (every ReMIND MR series) —
not a reformat; `MPR cor` or `Reformatted` (vs-bids) stays derived.

**Sessions without dates.** A subject without any date whose session labels name
a time is ordered by it: `week-012`, `week-000-2` (second scan of week 0),
`day-30`, `month-06` / `M06` / `6months`, `year-1`, `baseline`, `followup1` /
`fu-2`. A unit gives `days_since_first_session` (week = 7, month = 30.44 =
365.25 / 12, year = 365.25 days) with `days_basis` `label_weeks` etc.;
`summarize_dataset` then reports intervals marked as derived from labels
(`interval_basis`, `interval_in_label_unit_*`, `followup_in_label_unit`), never
as dates. Order-only labels give an order, no days: `screening` < `baseline` /
`pre` (`preop`, `pre-treatment`) < `intra` < `post` (`post-op`) < `followup1` <
`followup2`.

**DICOM subjects and visits.** The subject is the PatientID (else PatientName);
with neither, nothing links a study to another, so each study is its own
subject `study-<StudyInstanceUID>`. A PatientID shared by different people is
split: when its series carry different PatientNames (different family names,
neither name containing the other: ISPY1's `1033^6657^ISPY1` and `1033^I-Spy1`
are one person) or, without names, different PatientBirthDates (one name with
jittered birth dates, as in MIDI-B, stays one person), the subject becomes `<id>-p1`,
`<id>-p2` ... by that key; for a generic placeholder (`ANONYMOUS`, `0000`,
`UNKNOWN`) PatientSex and the top patient folder (`Patient_A/`, `Patient_B/`,
when no study lies in two) are tried too. The rows get a `shared PatientID`
note naming the key, never the values, and `check_dataset` reports
`shared_patient_id`. One person exported twice (same name and birth date) stays
one subject; a real id differing only in sex stays one subject too
(`sex_differs`). A session is an exam (see *Several studies on one date*),
and `visit_id` the study date that groups the exams of one day. The date is the first usable of
StudyDate, AcquisitionDate, AcquisitionDateTime, SeriesDate and ContentDate:
the acquisition dates come before SeriesDate because a derived series is dated
when it was made, and ContentDate (secondary captures, post-processing
exports) is the last resort.

**Visit folders named by dates.** One recogniser reads `20210115`,
`2021-01-15`, `2021_01_15`, `2021.01.15` and `15.01.2021`, after an optional
`ses-` / `visit-` / `scan-` / `date-` prefix and before free text or a time
(`2021-01-15 MRT Kopf`, `20210115_143000`, `2021-01-15T14:30`), inside BIDS or
not. A date folder is a visit wherever it sits and never the subject: in
`MSB-0231/15.01.2021/T1.nii.gz` the subject is `MSB-0231`. A date that does
not exist (`31.02.2021`) leaves the visit undated with a note
(`invalid_session_date`).

**BIDS.** In a folder holding `dataset_description.json`, `sourcedata/`,
`code/` and `stimuli/` are not walked, nor anything its `.bidsignore` lists
(gitignore syntax); each is listed in `index_problems.csv`
(`bids_folder_skipped`, `bidsignored`), except that a table it lists
(`participants.xlsx`) is still offered as a table. `derivatives/` is indexed as
derived; a JSON below it (MRIQC quality metrics) is never an orphan sidecar.
A follow-up stored as a subject of its own (`sub-009fu`, `sub-olf07fu`, as the
READMEs of ds005713 and ds007345 document) becomes visit `fu` of the base
subject, whose own images become visit `baseline`, and joins the base
subject's `participants.tsv` row (the age there is the first visit's, so the
follow-up takes its age from the sidecar only). Conservative: only when the
base subject exists in the dataset and neither has session folders; each row
says so.
Sidecar fields follow the BIDS inheritance principle: every JSON between the
dataset folder and the image whose entities the image has and whose suffix it
shares (`T1w.json` at the root, `sub-01/sub-01_T1w.json`) is merged top-down,
the nearest value winning; such files are not orphans, and their images are
not "without sidecar".

**More file names and formats.** Any file whose extension is not plainly
something else is opened for the DICM magic, so AGFA exports named
`011-0001.img` are DICOM (an `.img` next to an `.hdr` stays Analyze);
`.dcm.gz` instances are read through gzip. Media directories (DICOMDIR,
Philips `DIRFILE`, `DICOMDIR-bigEnd`) are recognised by their SOP class and
never become series. Instances without SeriesInstanceUID are grouped by
folder, study, SOP class, modality, matrix, description and number
(`missing_series_uid`). MGH/MGZ, MINC, Analyze, PAR/REC (header only) and ECAT
images are indexed from their headers (`input_kind` `mgh`, `minc`, `analyze`,
`parrec`, `ecat`); CIFTI-2 files (`.dscalar.nii` ...) are `non_image` rows
(`input_kind` `cifti`); AFNI, MRtrix, NumPy, GIFTI and tractography files are
listed as `unsupported_image_format`. A series described as a mask (CBIS-DDSM
`ROI mask images`) or with 1-bit pixels is a mask whatever its modality.
Encapsulated 3D models (modality `M3D`) are `non_image`. Files named by a DICOM
UID (LUNA16 `subset0/<SeriesInstanceUID>.mhd`) are one scan each, the UID the
subject; such files in a folder whose name says masks (`seg-lungs-LUNA16`) are
masks, paired with the image of the same name. Masks stored as a stack of 2D
pictures (CHAOS `Ground/*.png`) are not series (pictures carry no geometry):
each folder is listed as `mask_slice_stack` and noted on the series beside it.
A JSON list of records (KiTS23 `kits23.json`) is offered as a table, flattened
into `json_table_<path>.csv` next to the index (nested fields as
`parent.child` columns).
Per-subject key-value files (ACDC `Info.cfg`) are collected into
`key_values_<name>.csv` next to the index (one row per folder) and listed in
`tables`.

**One person under several ids.** The same PatientName and birth date under
different PatientIDs, or ids that share a person part once side, view and
abnormality are taken out (CBIS-DDSM `Calc-Training_P_00016_LEFT_CC_2`), are
noted and reported as `split_patient_id`; nothing is merged.

**BIDS suffix vs description.** When a sidecar's SeriesDescription names
another sequence with a sequence word (`cs_3D_Brain_VIEW_FLAIR_SHC` in an
`acq-FLAIR1_T1w` file), the description wins with medium confidence and a
note; `check_dataset` still reports `sequence_name_vs_content`. A BIDS file
without `ses-` folder next to sessions of the same subject (`sub-01/anat/`
beside `sub-01/ses-*/pet/`) is a subject-level file, not a visit. The
deprecated suffix `_FLASH` gives `T1` at low confidence.

**Dynamic series.** Siemens TWIST and dynamic 3D FLASH (`twist_20s_dyn_TRA
..._TT=49.6s`, SequenceName `fldyn3d1`) and names with `dyn` / `dynamic` are
DCE: sequence `perfusion`, medium confidence. A TWIST MRA stays `angio`. Each
time phase stays its own series row.

**Siemens MOSAIC.** A MOSAIC file is one volume with its slices tiled in one
image: `n_slices` is NumberOfImagesInMosaic (or the CSA header's count),
`n_frames` the number of files (volumes); without either count `n_slices` is
empty and noted.

**Damaged files.** Headers are read with the PixelData located but not
loaded, so a DICOM file that ends inside its PixelData, or whose PixelData is
shorter than Rows x Columns x Frames x Samples x BitsAllocated (uncompressed
transfer syntaxes), or an image storage class without PixelData, is a
`damaged_dicom` problem and a note on its series. Raw DICOM datasets without
preamble or `DICM` prefix (with or without `.dcm`) are read with `force=True`
and noted. A `.nii` shorter than its header promises, or a `.nii.gz` whose gzip
trailer records another size, is `damaged_nifti`. Also noted: image series
without ImageOrientationPatient / ImagePositionPatient, text that does not fit
SpecificCharacterSet or exceeds 64 characters, one stack split over two
SeriesInstanceUIDs (same number, description and geometry, consecutive
positions), instances of one SeriesInstanceUID that disagree on description
or number (two series under one UID, or inconsistent headers), mixed matrix sizes in one series, invalid NIfTI
scaling (infinite `scl_slope` / `scl_inter`) and a degenerate affine. A bad
gzip CRC and NaN voxels need every byte read: `check_dataset(deep_check=True)`.

**Sequences from the header alone.** When no name rule matches: ImageType
`ADC` / `DIFFUSION` / `PERFUSION`, a DiffusionBValue above 0 (DWI), ImageType
`FIELDMAP` (field map), and an EPI time series (ScanningSequence `EP` or
ImageType `EPI`, 2+ volumes, TE < 50 ms, TR ≥ 500 ms, no diffusion: `bold`);
then spin-echo TR/TE/TI ranges. These labels have `low` confidence.

**Flat and challenge layouts.** MetaImage (`.mha`, `.mhd`) and NRRD (`.nrrd`,
`.nhdr`) are read from their text header (size, spacing, origin, directions; no
pixels, no extra dependency). A folder that holds many cases — named like a
sequence (`T1/`), a split or a container (`images/`, `imagesTr/`, `labelsTr/`,
`masks/`) — whose files start with varying case ids (IXI
`T1/IXI002-Guys-0828-T1.nii.gz`, SPIDER `images/1_t1.mha`, MSD
`imagesTr/la_003.nii.gz`, nnU-Net `case_0001_0000.nii.gz`) takes the subject from
the file name, not the folder; beside a `dataset.json` one case is enough.
Files in a label folder with the name of an image (`labelsTr/la_003`,
`masks/1_t1`) are segmentations of that image; any unlabelled file below a
label, mask or annotation folder is a segmentation. `imagesTs` is a separate
collection (`test`). nnU-Net channel files take their sequence from the
`dataset.json` channel names; a multi-channel MSD file names its channels in
`sequence_evidence` and stays `unknown`. A case folder holding both an `orig`
and a `pre` version (WMH 2017) is one case, the `pre` copy derived; annotation
trees (`additional_annotations/observer_o3/...`) add segmentations to the cases
of the same path, not new subjects. FSL `*_brain` copies are derived;
`FLAIR_to_T1_warped` is named after its source (FLAIR). Archives (`.zip`,
`.tar`, `.tar.gz` ...) are never opened: `index_dataset` says how many it found
(`n_archives`, `archives`, `no_images_note`: "extract them first", or "only
tables, no images"), and `check_dataset` reports `archive_not_indexed` and
`no_images` (warnings).

**Collections.** When subjects sit under different branches of the indexed
folder, the branch above the subject folder is the `collection`, and
folder-named subjects carry it as a prefix (`longitudinal/raw/patient01`), so
equally named subjects of two collections stay two people. DICOM subjects keep
their PatientID. `summarize_dataset(collection=...)` and the `collection`
criterion of `select_series` restrict to one of them.

**Review and confirm before a multi-input roll-out.** A pipeline that reads
several series per session needs exactly one per input; the core skips a
session where a role is absent or present twice. `review_selection` applies,
per subject × session × role, these named rules in order (configurable with
`prefer`; rules v6): `unenhanced_for_plain_role` (a T1 role without a
contrast state, `"T1"`, skips contrast-enhanced series when the session has
another; only enhanced ones left is `needs_decision`; FLAIR, T2, CT and other
roles are not affected) →
`drop_localizers_derived` (derived kept, flagged
`only_derived`, when nothing else exists) → `requested_plane` →
`requested_kernel` (CT: a role such as `"CT@axial soft-tissue"` keeps ST / soft /
standard / B30-B4x over LG / lung / bone / sharp reconstructions; without a
kernel in the role, candidates of different kernels are `needs_decision`) →
`identical_copies` (one acquisition stored twice, also across StudyInstanceUIDs,
counts once) → `complementary_series` (AP/PA or b0 + b1500 partners:
`needs_decision`) → `same_station` (z-extents overlapping < 80 %:
`multiple_stations`) → `full_coverage` (drop < 50 % of the largest
through-plane extent; a pick under 80 % of it is `needs_decision`, so a 52 mm
needle-guidance series never beats the 100 mm scan) → `prefer_3d` →
`thinnest_slices` → `highest_inplane_resolution` → `latest_series`. A tie after
all rules, a file name contradicting the header, or a pick whose contrast is
unknown is `needs_decision`, never a silent pick. A role with a plane
(`T2@axial`) whose session holds only a 3D series in another plane gets
`needs_decision` ("needs reslice") with that series, not `missing`; a 2D one, or
one the selection's criteria left out, is named in the missing row's reason. A bare role next to the same
sequence with contrast means the other state (`["T1", "T1+contrast"]` reads as
`T1-contrast`, `T1+contrast`). A role may name alternatives — `"T2|STIR"`,
`"T2 or STIR"` or `["T2", "STIR"]` — one series per session chosen among both by
the same rules; its label (and the confirmed manifest's `sequence` and `role`)
is `T2|STIR`, which the core binds as one role. `confirm_selection` writes the roll-out manifest
with the role in the `sequence` / `contrast` / `plane` columns the core matches
(the index's own labels kept as `index_sequence`, `index_contrast`,
`index_plane`) and refuses while a decision is open, without the user's verbatim
reply (`user_reply`), or within 20 s of the review (the same turn).

**What `select_series` leaves out by default.** Localizers / scouts / topograms
(`include_localizers`) and masks or non-image objects (`include_masks`).
Derived image series — reformats such as a coronal MPR, vendor-processed images
— are selected like any other and marked `is_derived`; `exclude_derived` drops
them.

**Selecting by description, per visit.** `description` matches the series
description and `study_description` the visit (the DICOM StudyDescription, or
the session label where there is none, e.g. BIDS `ses-preop`); each takes a list
of case-insensitive substrings, or regular expressions after `re:`.
`require_in_visits` keeps subjects that have, for every item, one series
matching all of the item's keys (`description`, `study_description`,
`sequence`, `modality`); different items may be met in different visits, and
masks count, so segmentations can be required. On ReMIND (114 patients, a
`Preop` and an `Intraop` study each):

```python
select_series(index_path, {"require_in_visits": [
    {"study_description": "preop", "description": "tumor seg"},
    {"study_description": "intraop", "description": "tumor_residual seg"},
]})
# Of 114 subjects, 113 have a series described as 'tumor seg' in a visit described
# as 'preop'; 58 have a series described as 'tumor_residual seg' in a visit described
# as 'intraop'; 57 have all of these.
```

### Discrepancy check

`check_dataset(index_path, collection?, output_dir?, deep_check?)` reads the index (and
`index_problems.csv`) only and writes `discrepancies.csv`, one row per finding:
`severity`, `kind`, `subject_id`, `session_id`, `series`, `path`, `what`,
`value_a`, `value_b`, `action`. Nothing is changed or chosen, and an unknown
value is never a finding: a rule only fires when both sides it compares are known.
With `deep_check=True` it also reads every NIfTI file to the end (in chunks):
`damaged_file` for a stream that cannot be read to its end (bad gzip CRC, cut
data) and `non_finite_voxels` for NaN or infinite values. DICOM pixel data is
not decoded (uncompressed data is checked against its header at index time;
compressed data would need codecs), nor are MetaImage / NRRD files.

| Severity | Meaning | Kinds |
|---|---|---|
| `error` | Two headers contradict each other about identity or geometry, or the image data is damaged; results built on the series may be wrong. | `subject_id_vs_header`, `shared_patient_id`, `sex_differs`, `age_backwards`, `nifti_vs_sidecar`, `qform_sform_mismatch`, `damaged_file`, `degenerate_affine` |
| `warning` | Probably needs a human look. | `sequence_name_vs_content`, `plane_name_vs_orientation`, `contrast_name_vs_tag` (agent set but name says pre/nativ, or tag says none), `body_part_vs_description`, `session_order_vs_dates`, `same_date_sessions`, `same_date_studies_merged`, `invalid_session_date`, `missing_sequence`, `missing_instances`, `mixed_orientation`, `duplicate_series` (one acquisition stored more than once: same SeriesNumber and AcquisitionTime under several UIDs, or files sharing a UID; also same-geometry series without a recorded number or time and the same name), `archive_not_indexed` (info when the folder also holds images), `no_images`, `missing_geometry`, `split_series`, `shared_series_uid`, `mixed_matrix`, `invalid_scaling`, `non_finite_voxels`, `empty_file`, `symlink_loop`, `missing_series_uid`, `split_patient_id` |
| `info` | Often legitimate; listed so nothing is hidden. | `protocol_outlier`, `placeholder_date`, `same_date_studies_kept_apart`, `contrast_name_vs_tag` (name says contrast, tag present but empty), `irregular_slice_spacing`, `repeated_series` (same protocol and position, another series number or time: a repeat, not a copy), `duplicate_series` (no number or time recorded, different names: possible repeat), `image_without_sidecar`, `sidecar_without_image`, `empty_folder`, `text_encoding`, `raw_dicom`, `unrecognised_file`, `symlink_not_followed`, `unsupported_image_format`, `nifti_vs_sidecar` for ReconMatrixPE (Philips, resampled or cropped data differ legitimately) |

Rules and tolerances:

- **Sequence names** — BIDS suffix or file name vs the sidecar SeriesDescription;
  name vs TR/TE/TI where they clearly contradict the weighting (spin-echo-like
  series only). Dixon images are compatible with T1/T2/PD.
- **Plane names** — `ax`/`tra`/`cor`/`sag` in the description, file name or
  `acq-` entity vs the plane from the geometry (for oblique slices, the nearest
  plane). Only when exactly one plane is named.
- **Body part** — `BodyPartExamined` vs region words in the description; only
  non-adjacent regions (head vs lumbar spine, chest vs skull).
- **Subject vs PatientID** — only in layouts where at least 80 % of folder names
  match their PatientID; anonymised values and ids shared by three or more
  subjects are skipped.
- **Protocol** — groups of at least 5 original series with the same modality,
  sequence, contrast and plane. Outlier: in-plane voxel size beyond ±max(0.15 mm,
  25 %), slice thickness beyond ±max(0.5 mm, 25 %), TR beyond ±max(2 ms, 30 %),
  TE beyond ±max(3 ms, 30 %) of the group median, or matrix / field strength
  different from the group's most frequent value. When more than 20 % of a group
  differs, a `protocol_notes` sentence describes the drift instead.
- **Same-date studies** — `same_date_studies_kept_apart` (info): separate exams
  of one day that the index made separate sessions (see *Several studies on one
  date*). `same_date_studies_merged`: a session still holds studies with
  different StudyDescriptions and scan times that do not interleave (only an
  index of older rules, or a copy whose description differs).
- **Invalid session date** — a session label shaped like a date that is not one
  (`ses-20181404`); the session has no date.
- **Shared PatientID** — one finding per PatientID the index split because its
  series carried different PatientNames, birth dates (or, for a placeholder,
  sexes or patient folders); see *DICOM subjects and visits*.
- **Damaged files and header faults** — the index notes listed under *Damaged
  files* become findings on their series (`damaged_file`, `missing_geometry`,
  `text_encoding`, `split_series`, `shared_series_uid`, `mixed_matrix`,
  `invalid_scaling`, `degenerate_affine`, `raw_dicom`), and the file-level
  problems `empty_file`, `unrecognised_file`, `symlink_loop`,
  `symlink_not_followed`, `mask_slice_stack` become findings of their own.
- **Dates** — a date after today (`implausible_date`, warning: NEMA WG12 has
  scans dated 2154); one SeriesInstanceUID whose instances carry several dates
  is part of `shared_series_uid`; an image series acquired two or more days
  away from its StudyDate (`acquired_apart_from_study`, info: Pancreatic-CT-CBCT-SEG keeps
  a planning CT and the cone-beam CTs of later treatment days in one study).
  The session stays the study: its StudyDate is the visit, and the RT
  structures and doses of the study refer to its images; the note keeps each
  acquisition day visible.
- **Missing sequence** — a sequence held by at least 80 % (but not all) of at
  least 5 sessions of a collection.
- **Duplicates** — same SeriesInstanceUID in two files; or same subject,
  session, sequence, contrast, plane, matrix, voxel size (0.1 mm), slice count
  (±5 %) and stack centre (±10 mm).
- **NIfTI vs sidecar** — `SpacingBetweenSlices` vs the voxel size along the
  slice axis (±max(0.05 mm, 5 %)), `ReconMatrixPE` vs the size along
  `PhaseEncodingAxis` (the NIfTI axis most parallel to that DICOM in-plane
  direction, so a resliced sagittal 3D is compared along the right axis); qform vs sform when both are set (corners more than 1 mm
  apart).

`index_dataset` and `summarize_dataset` end their display rules with an offer
of this check, which the assistant passes on once per dataset.

`index_dataset`, `summarize_dataset`, `query_index`, `select_series` and
`review_selection` lead their result with `tell_the_user`: up to five one-line
findings (at most 120 characters each, most important first) for the assistant to
pass on: a study stored twice, two exams on one day, a file name the geometry
contradicts, several b-values in one series to split, CT series covering under
half of their exam head to foot, a name the acquisition parameters contradict.
The detail stays in the other fields.

How the labels are derived:

- **Plane** — dominant axis of the slice normal from `ImageOrientationPatient`
  (DICOM tag, enhanced multi-frame functional groups, or `ImageOrientationPatientDICOM`
  in a sidecar); more than 30° off every axis is `oblique`. Without orientation
  metadata the thickest NIfTI voxel axis is the slice direction; a near-isotropic
  volume is `unknown` and flagged 3D. A series whose instances lie in different
  planes is `mixed` when it is a localizer or when no plane holds 90 % of the
  instances; tilted stacks of one plane stay that plane.
- **Sequence** — explicit BIDS suffix, else name rules over description /
  protocol / file name (vendor and German terms), cross-checked against TR/TE/TI;
  parameters alone or a name/parameter conflict give `low` confidence. A plane
  glued to the weighting is split (`AXT1`, `AXIALT2`, `*AXT2SP`); Philips `T2ST`
  is a STIR; `CT1` (LUMIERE, BraTS-style names) is a T1 with contrast, not a CT;
  a bare `IR` is FLAIR / STIR / IR-T1 by TI, and low-confidence STIR without one;
  in an MR series `PET` or `CT` in the name (`Aligned_STIRtoPET`) never names
  the sequence.
- **Contrast** — BIDS `ce-`, a non-empty `ContrastBolusAgent`, or keywords
  (`+C`, `post`, `Gd`, `KM` → yes; `pre`, `nativ`, `ohne KM` → no). A missing tag
  never means "no": it stays `unknown`.
- **Sessions and dates** — study date (DICOM) or session label. The values
  anonymisers write instead of a date (1900-01-01, 1899-12-30, 0001-01-01,
  1970-01-01) are ignored and noted. Other dates up to 1925 are kept when the
  subject has two or more distinct dates, all in 1930 or before and at most 30
  years apart (date-shifting anonymisers keep the intervals), or when the
  dataset is shifted as a whole (every date in 1930 or before) and at least one
  subject shows such a timeline; a lone early date without any timeline is
  still treated as a placeholder (openneuro-ds003688 stays undated). When a sidecar or
  `scans.tsv` / `sessions.tsv` gives no date, a session label that is a date
  (`ses-20181104`, a folder `15.01.2021` or `2021-01-15 MRT Kopf`; see *Visit
  folders named by dates*) is the session date; a label shaped like a date that
  does not exist (`ses-20181404`) is noted and left undated, never read as
  another date. Intervals are pandas date differences between
  consecutive sessions; sessions without a date are left out and listed.
- **Several studies on one date (DICOM)** — a session is one exam, so each
  study is its own session, except: a **copy** (every image series also in
  another study of that day with the same description, number, slice count,
  time, scanner and position: ACRIN 300 stored twice) and a **fragment** (at
  most 3 images beside a study with ten times as many: CPTAC C3L-03622) join
  the study they belong to; studies with only reports or segmentations join
  the exam; and studies with one StudyDescription, interleaving scan times, or
  scans on one scanner model within 15 minutes of each other are **one exam**
  split into several studies (UPENN-GBM routine + spectroscopy; C/T/L-spine).
  Studies with different descriptions and scan times that do not interleave (an
  abdomen CT and a chest CT 48 minutes apart, CPTAC C3L-03743; ReMIND `Preop` and
  `Intraop`; head and C-spine two hours apart), or MR series from scanners of different makers, are **separate
  exams**: sessions `<date>_<StudyDescription>`, ordered by time, with the
  same `session_date`. `study_relation` says `separate exam`, `same exam`,
  `copy` or `fragment` (empty for a study alone on its day),
  `related_study_uid` names the study a copy or fragment belongs to, and
  `visit_id` keeps the date grouping (count visits by it). Masks and derived
  series, made later, are left out of the scan times.
- **Nested NIfTI folders** — below a subject- or session-like folder, a
  processing folder (`segmentation`, `registered`, `skull_strip`, `atlas`,
  `processed`, `masks`, `labels`, `results` ...) holds processed copies: they
  stay with that subject and session and are `is_derived`, as are files named
  like a copy (`_bet`, `skull_strip`, `_reg`, `r2s`, `mni` ...). The subject is
  the nearest subject-like folder (`Patient-001`, `sub01`, `case_12`, `P7`), the
  session the timepoint folder below it (`week-000-1`, `ses-02`, `visit3`, a
  date). LUMIERE: 91 patients and 638 timepoints, not one subject per
  segmentation folder.
- **Enhanced multi-frame DICOM** — `n_slices` counts distinct slice positions
  from the per-frame functional groups, `n_frames` all frames; `problems` spells
  out the rest (`520 frames = 40 slice positions x 13 (volumes, echoes or image
  types)`).

### Typical workflow

```text
index_dataset       folder/ ──────────────────▶ .medmcp/series_index.csv + dataset_summary.json
summarize_dataset   index  ───────────────────▶ sessions, availability, intervals
select_series       index + criteria ─────────▶ selection_series.csv (manifest)
review_selection    manifest + roles ─────────▶ selection_review_DRAFT.csv/.html (one row per session x role)
confirm_selection   review + overrides ───────▶ selection_confirmed.csv (roll-out) + .json (provenance)
flow_diagram        selection + confirmed ────▶ flow_diagram.png/.svg/.pdf + counts CSV
```

```text
ingest_table        cohort.csv ───────────────▶ cohort.h5ad
extract_lesion_volume  masks/    ─────────────▶ masks_lesion_volumes.csv
merge_biomarkers    cohort + volumes ─────────▶ cohort_merged.h5ad  (shows id mapping)
define_cohort       cohort_merged + criteria ─▶ cohort_merged_filtered.h5ad + CONSORT flow (+ _flow.json)
export_cohort       cohort ───────────────────▶ cohort_merged_filtered_clinical.csv
                    (all in results/medmcp/cohort/, each with a .json sidecar)
                    → medmcp-stats: describe_table, table_one, compare_groups,
                      correlate, regress, survival_analysis, make_figure
```

The rule: selecting and assembling data (datasets, series, patients, merged
biomarkers, counts and volumes from masks) belongs here; any test, model, table
or figure belongs in [medmcp-stats](https://github.com/medmcp/medmcp-stats),
which works on any table. The participant flow diagram is the exception: it
draws the selection's own bookkeeping (who was excluded where, and why), so it
stays with the tools that wrote it. The engine functions behind the former `correlate`,
`correlate_many`, `compare_groups` and `plot` tools remain for the validation
scripts.

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| BiomedCLIP weights | `identify_body_regions`, `pixel_second_opinion` | [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), baked into the image | MIT |
| open_clip | `identify_body_regions`, `pixel_second_opinion` | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip), package dependency (`pixels` extra) | MIT |
| AnnData | the cohort file every cohort tool reads and writes | [scverse/anndata](https://github.com/scverse/anndata), package dependency | BSD-3-Clause |
| pingouin | validation scripts (partial correlation) | [raphaelvallat/pingouin](https://github.com/raphaelvallat/pingouin), package dependency | GPL-3.0 |
| pydicom | `index_dataset`, `check_dataset` | [pydicom](https://github.com/pydicom/pydicom), package dependency | MIT |
| nibabel | `index_dataset`, `extract_lesion_volume` | [nipy/nibabel](https://github.com/nipy/nibabel), package dependency | MIT |

### Citation

Results produced with these methods should cite the underlying work, not this package:

- **BiomedCLIP** — Zhang S, et al. A Multimodal Biomedical Foundation Model Trained from
  Fifteen Million Image–Text Pairs. *NEJM AI* (2025).
  [doi:10.1056/AIoa2400640](https://doi.org/10.1056/AIoa2400640)
- **AnnData** — Virshup I, et al. anndata: Access and store annotated data matrices.
  *J Open Source Softw* (2024). [doi:10.21105/joss.04371](https://doi.org/10.21105/joss.04371)
- **pingouin** — Vallat R. Pingouin: statistics in Python. *J Open Source Softw* (2018).
  [doi:10.21105/joss.01026](https://doi.org/10.21105/joss.01026)

### Hardware requirements

CPU only, no GPU. `identify_body_regions` and `pixel_second_opinion` run BiomedCLIP on
the CPU (about half a second per series); every other tool reads headers, masks and tables.

---

## Skill inventory

| Skill | What it is for |
|---|---|
| `dataset-overview` | Answer what an imaging folder contains (subjects, sessions, dates, sequences, contrast, orientation, missing scans) and select, review and confirm series. |
| `dataset-audit` | Check an imaging dataset for discrepancies: names against image headers, subject against PatientID, session dates and order, protocol outliers, missing or duplicated scans, broken files. |
| `cohort-analysis` | Assemble a clinical cohort from tables: ingest, merge and reshape, add imaging biomarkers, select patients by criteria, plan a batch roll-out, and export the cohort. |

Skills live in `src/medmcp_cohort/skills/<task-name>/SKILL.md`: the workflow steps and
the gotchas for a task, not a description of the tools. The `name:` field must
match the directory name.

---

## Validation

The pipeline is validated end-to-end on fully-open datasets (scripts in `scripts/`):

- **Mendeley MS** (60 patients, cross-sectional): FLAIR lesion volume ~ EDSS is a
  near-null (Spearman r ≈ −0.08) — the clinico-radiological paradox; every
  computational step cross-checked against independent references.
- **MSLesSeg** (53 train patients, 93 subject-timepoints, longitudinal): our
  mask-derived volume matches the authors' tabulated volumes at **r = 1.000**, and
  lesion volume ~ EDSS gives **Spearman r ≈ 0.31 (p ≈ 0.002)** — the canonical
  association. Together the two span the known meta-analytic range.

Access-gated cohorts (BraTS, iDPP/BRAINTEASER) are reserved for external paper
validation, not development.

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/medmcp-cohort.toml` manifest (`docker run -i …`), so deployment nodes
need no host Python install. CI builds and smoke-tests the image.

The `org.medmcp.stack` image label drives one-click install.
Its `dataset_index` entry tells the core where `index_dataset` leaves
`dataset_summary.json` and which tools build and answer from the index, so the core
can quote the summary's `description` when a chat names an indexed folder.
Its `requires_user_reply` entry names `confirm_selection`: in plan-first mode the
core never runs it on a plan's approval alone, only with the user's own reply.
Every tool also declares its effect for the core's approval card (`writes_new`,
as `_meta["org.medmcp/effect"]`) and the standard MCP hints (`readOnlyHint`,
`destructiveHint`, `idempotentHint`, `openWorldHint`) explicitly; `server.py` says
why each is set as it is. No tool is read-only (each writes a table, record or
figure), none uses the network, and none is destructive: no tool writes into or
deletes from the data it reads (`define_cohort` refuses an output that is its
input). Re-creating a tool's own result files is not destructive; the core asks
before overwriting an existing output path.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[GPL-3.0-or-later](LICENSE). Unlike most MedMCP stacks (Apache-2.0), this one is
GPL because it builds on [pingouin](https://pingouin-stats.org) (GPL-3.0) for
correlations. The stack runs as its own process and talks to the MedMCP core
only over MCP, so the licence covers this stack, not the core or other stacks.
