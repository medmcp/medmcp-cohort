# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

### Changed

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

### Added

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
