---
name: dataset-audit
description: >
  Check an imaging dataset for discrepancies — "check the dataset", "is anything
  wrong / inconsistent / implausible", "are the labels right", "quality of the
  data", "Unstimmigkeiten", "Plausibilität", "Plausibilitätsprüfung": names that
  contradict the image headers, subject vs PatientID, session dates and order,
  sex or age changing between visits, protocol outliers, missing scans,
  duplicates, broken or damaged files, shared PatientIDs, NIfTI headers vs
  sidecars. Uses check_dataset on the series index.
license: GPL-3.0-or-later
compatibility: Requires the medmcp-cohort MCP server (console script medmcp-cohort).
---

## When

- The user asks whether a dataset is consistent, plausible or correctly
  labelled, or what is wrong with it.
- After `index_dataset` or `summarize_dataset`, their result ends with an offer
  to check the dataset. Pass that offer on **once per dataset**. Run the check
  when the user says yes.
- Do not run it unasked on large datasets. On a small one you may run it
  unasked, if the user is about to select or analyse series.

## How

1. `index_dataset(dataset_dir)` if the folder has no index yet (the
   `dataset-overview` skill).
2. `check_dataset(index_path)` — once. Pass `collection` when the folder holds
   several collections and the user means one of them. Pass `deep_check=True`
   only when the user asks for a thorough or integrity check (are the files
   intact, corrupt downloads): it reads every NIfTI file to the end, which is
   slow on large datasets, and finds bad gzip CRCs and NaN voxels.

Never look for discrepancies by shell, by reading sidecars or by script: the
check compares every series deterministically and records both values. Do not
`head` / `grep` `discrepancies.csv` either: the result already lists the
sessions per kind that questions ask about (`stored_twice`,
`repeated_acquisitions`, `by_kind`).

## Reporting

- Say the `summary` sentence, then paste `findings_table_markdown` as it is
  (errors first) and give `discrepancies_path`. That CSV has every finding with
  both values and a suggested action.
- Severity: **error** = two headers contradict each other about identity or
  geometry (PatientID, a PatientID shared by different people, sex, age, NIfTI
  vs sidecar, qform vs sform), or the image data is damaged (`damaged_file`,
  `degenerate_affine`); **warning** = probably needs a look (name vs header,
  session order or date, missing instances, mixed geometry, duplicates, a
  sequence most sessions have, missing geometry, a stack split over two UIDs,
  two series under one UID, mixed matrices, invalid scaling, NaN voxels, empty
  files, symlink loops); **info** = often legitimate (protocol outliers,
  placeholder dates, empty contrast tag, missing sidecars, empty folders, text
  encoding, raw DICOM without preamble, symlinks not followed).
- **Stored twice vs repeated.** `duplicate_series` (warning) is one
  acquisition stored more than once: same SeriesNumber and AcquisitionTime
  under several SeriesInstanceUIDs, often in parallel studies and sometimes
  renamed (`QS - Sag T2` vs `Sag T2>`). `stored_twice` lists every such
  session with the number of acquisitions; name them all, and say the copies
  count once (not as extra sessions). `repeated_series` (info) is a different
  acquisition with the same protocol and position (a repeat or rescan), listed
  in `repeated_acquisitions`; do not call those copies.
- `shared_patient_id`: the index split one PatientID into `<id>-p1`, `<id>-p2`
  because the series carry different names or birth dates. Ask whether they
  are different people; the subject counts depend on it.
- `split_patient_id`: one person may be filed under several PatientIDs (same
  name and birth date, or ids that differ only by side and view). Nothing was
  merged; ask before counting people.
- `damaged_file`: the file is cut short or corrupt. Name the files and say they
  must be re-copied or re-exported before use.
- `same_date_studies_merged`: one DICOM session holds studies that may be
  separate exams on one date (different study descriptions, scan times that
  do not interleave). Name them and ask whether they are one visit; the
  `study_description` column of `series_index.csv` tells them apart.
  `same_date_studies_kept_apart` (info) lists studies the index already split
  (e.g. ReMIND `Preop` / `Intraop` on one shifted date): intervals of 0 days
  between them are expected.
- Mention up to three `protocol_notes`: they describe protocol drift across the
  whole group (several scanners, varying slice thickness), not single series.
- Findings are not verdicts. Say that a person should look at the flagged
  series. Do not rename, relabel, move or delete anything, and do not pick
  between duplicates.
- Unknown values are never findings; "no findings" means none of the checks
  fired, not that the data is correct.
- Offer the next step: exclude flagged series with `select_series` (e.g. by
  `subjects`), or go through the errors one by one.
