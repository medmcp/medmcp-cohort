# medmcp-cohort

An [MCP](https://modelcontextprotocol.io) stack for **clinical cohort assembly,
imaging-biomarker stratification, and association analysis** in the
[medmcp](https://github.com/medmcp) ecosystem. A local LLM plans and sequences the
tools; every call is gated behind an explicit user approval.

It assembles a cohort from tabular clinical data (EDSS, age, demographics), folds
in imaging-derived biomarkers (e.g. MS lesion volumes from segmentation masks),
and tests associations — cross-sectional or longitudinal.

> [!WARNING]
> Research software, **not licensed for clinical use**.

---

## Design

- **ehrapy-first.** The cohort is an [AnnData](https://anndata.readthedocs.io)
  `.h5ad` (patients/visits = observations) carried through the workspace between
  stateless, approval-gated tool calls — so the analysis is replayable and the
  provenance travels with the file. Numeric feature metrics, QC and survival lean
  on [ehrapy](https://github.com/theislab/ehrapy) (Nature Medicine 2024).
- **The user chooses the statistical test, never the tool.** `method`/`model` are
  explicit parameters surfaced at the approval gate; tools attach a non-binding
  `advisory` (e.g. "EDSS is ordinal → prefer Spearman") that informs without
  overriding.
- **Subject ids are resolved from the data, not hardcoded.** Clinical `1` vs
  imaging `Patient-1` vs `sub-001_ses-02` vs `BraTS20_Training_001` are reconciled
  by inferring the extraction that yields a clean 1:1 match. Confident cases match
  automatically; ambiguous ones are **escalated to the user** (with a sample
  mapping + an `id_pattern` override), never guessed.
- **Longitudinal aware.** Subject × session (timepoint) is first-class across
  ingestion, extraction, and merging.

## Tools

| Tool | Description |
|---|---|
| `ingest_table` | Read a CSV/TSV/XLSX (clinical scores, demographics) into an AnnData cohort; optional `session_col` for longitudinal data. |
| `define_cohort` | Select a sub-cohort by inclusion/exclusion criteria (e.g. females 40–50) → filtered cohort + a CONSORT-style flow. |
| `impute` | Fill missing numeric values (mean/median/most-frequent/KNN), reporting how many were filled. |
| `export_cohort` | Materialize a cohort as a directory: filtered clinical CSV + the matching imaging folders (id-resolved). The CSV alone is the hand-off to medmcp-stats. |
| `qc_report` | Per-variable missingness, types, ranges (ehrapy `qc_metrics`) + ordinal/skew advisories. |
| `summarize_cohort` | Publication Table 1 via `tableone`, optionally stratified by a group. |
| `extract_lesion_volume` | Voxel-spacing-aware lesion volume (mL) + lesion count from NIfTI masks; longitudinal via `session_pattern`. |
| `merge_biomarkers` | Join a biomarker table onto the cohort by auto-resolved subject (and session) id; reports coverage + unmatched ids. |
| `regress` | Multivariable regression (OLS, logistic, **ordinal** for EDSS, mixed-effects for longitudinal) → coefficient table. |
| `survival` | Time-to-event: Kaplan-Meier (per group, log-rank) and Cox proportional hazards (lifelines). |

### Typical workflow

```text
ingest_table        clinical.csv ─────────────▶ cohort.h5ad
qc_report           cohort.h5ad  ─────────────▶ missingness + advisories
extract_lesion_volume  masks/    ─────────────▶ lesion_volumes.csv
merge_biomarkers    cohort + volumes ─────────▶ cohort_merged.h5ad  (shows id mapping)
summarize_cohort    cohort_merged ────────────▶ Table 1
export_cohort       cohort_merged ────────────▶ clinical.csv
                    → medmcp-stats: compare_groups, correlate, make_figure
```

Group comparisons, correlations and figures live in
[medmcp-stats](https://github.com/medmcp/medmcp-stats), which works on any table.
The rule: a tool that needs to know what a patient, subject or visit is belongs
here; a tool that works on any table of numbers belongs in stats. The engine
functions behind the former `correlate`, `correlate_many`, `compare_groups` and
`plot` tools remain for the validation scripts.

### Hardware

CPU-only. No GPU, no pretrained weights.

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

## Develop

Recommended via the dev container (`.devcontainer/`, same toolchain as deploy):
build the shared base once (`just docker-base` in the core repo), then "Reopen in
Container"; `uv sync` runs on first start.

```bash
just check     # ruff lint + format-check + pyright (strict) + pytest
just test      # pytest
just fix       # ruff --fix + format
```

`uv` is the package manager (`uv sync`, `uv run <cmd>`). CI runs the gate on Python
3.12 + 3.13 and builds/smoke-tests the container image.

## Ship as a container

`just docker-build` builds the stack image (`FROM medmcp-base`, a stdio MCP
server). The core launches it via a `stacks.d/medmcp-cohort.toml` manifest
(`docker run -i …`). The `org.medmcp.stack` image label drives one-click install.

## License

[GPL-3.0-or-later](LICENSE). Unlike most MedMCP stacks (Apache-2.0), this one is
GPL because it builds on [pingouin](https://pingouin-stats.org) (GPL-3.0) for
correlations. The stack runs as its own process and talks to the MedMCP core
only over MCP, so the licence covers this stack, not the core or other stacks.
