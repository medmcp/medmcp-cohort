# medmcp-cohort — function roadmap

> **Historical.** Since November 2026 statistics live in one place: Table 1,
> QC/missingness, correlations, group comparisons, regression, survival,
> imputation and plots are medmcp-stats tools (`table_one`, `describe_table`,
> `correlate`, `compare_groups`, `regress`, `survival_analysis`, `impute`,
> `make_figure`). This stack selects and assembles the data. The list below is
> kept as the record of what was built and validated here.

The target use case: assemble a clinical cohort from tabular data (EDSS, age,
demographics), stratify it by imaging-derived biomarkers (e.g. MS lesion volume),
and test associations — developed on **fully-open** data, validated on
access-gated benchmarks in the paper.

Design rules (load-bearing):
- The canonical object is an AnnData `.h5ad` carried through the workspace
  between stateless, approval-gated tool calls (replay-safe).
- The stack **never silently picks a statistical test**: `method`/`model` are
  explicit params; tools attach a non-binding `advisory`.
- Each tool is a thin adapter over the importable `engine/`, returns a typed
  dict with a `_render`, and confines writes to `output_dir`.

## Priority tiers

Each function lists: status · what validates it.

### v1 — smallest publishable unit: cross-sectional association
The complete "lesion volume ↔ EDSS, adjusted, with a Table 1 and a figure" story.

1. `ingest_table` — CSV/TSV → AnnData. **DONE** · synthetic + Mendeley/MSLesSeg.
2. `merge_biomarkers` — join imaging-derived volumes onto clinical rows by
   subject/session id; report rows in/out, unmatched ids (no silent drops).
   **NEXT** · Mendeley meta + lesion volumes from masks.
3. `qc_report` — missingness, dtypes, ranges, distribution flags + advisories
   (ordinal/skew). ehrapy `pp.qc_metrics`. **DONE** · validated on Mendeley.
4. `summarize_cohort` — Table 1 via `tableone`, grouped. **DONE** · reproduced the
   Mendeley published cohort characteristics (n=60, age 32.6, EDSS 2.3, 46 F).
5. `correlate` — (partial) correlation + advisory. **DONE**; add batch + FDR
   correction for many associations. · reproduce literature r≈0.3 on real data.
6. `plot` — scatter+regression / box / violin / hist → PNG (seaborn). **DONE** ·
   rendered on real MSLesSeg data; viewer displays the PNG.

### v1.5 — cohort provenance + stratification
7. `define_cohort` — inclusion/exclusion filtering → filtered cohort + per-criterion
   flow (CONSORT counts). **DONE** · validated on MSLesSeg (females 40-50 → 17).
   TODO: render the flow as a figure (CohortTracker `plot_flowchart`).
8. `compare_groups` — bin by biomarker quantile (or category), run between-group
   tests (Mann-Whitney/Kruskal/t/ANOVA/chi²). **DONE** · MSLesSeg lesion-load
   tertiles vs EDSS, Kruskal p=0.0004.

### v2 — regression
9. `regress` — `statsmodels`: OLS, logistic, **ordinal** (EDSS via `OrderedModel`),
   and `mixedlm` for longitudinal. **DONE** · validated on MSLesSeg (ordinal EDSS ~
   volume + age + sex; Age p=0.002, volume p=0.004).

### v3 — longitudinal / survival (validate on gated benchmarks)
10. `survival` — Kaplan-Meier (+ log-rank) + Cox PH (`lifelines`). **DONE**
    (tested on synthetic) · real validation pending **BraTS** overall survival /
    **iDPP** EDSS progression (gated; MSLesSeg demo has no event labels).
11. `mixedlm` — repeated-measures for multi-visit data. · iDPP longitudinal EDSS.

### Cross-cutting
- `correlate_many` — screen many variables vs one outcome with Benjamini-Hochberg
  FDR. **DONE**.
- `report` — assemble results into `report.md` (fits the provenance pipeline).
- `impute` — mean/median/most-frequent/KNN over numeric features (scikit-learn),
  reports counts. **DONE**.
- still open polish: CONSORT flow figure for `define_cohort`; `report.md` assembler.

## Validation data map

| Function group | Develop/validate on | Open? |
|---|---|---|
| ingest, merge, qc, Table 1, correlate, plot, stratify, regress | Mendeley `8bctsm8jz7` (60 pts, EDSS + masks); MSLesSeg (75 pts, EDSS + lesion volume/count) | Yes |
| generic tabular robustness | UCI diabetes-130 CSV (ehrapy 0.14 dropped bundled loaders) | Yes |
| survival, mixedlm | BraTS (overall survival), iDPP/BRAINTEASER (EDSS progression) | Gated (paper validation) |

"Validated" means a concrete check, not just "runs": correlate reproduces the
literature lesion-volume↔EDSS effect size; Table 1 matches published cohort
stats; merge accounts for every input row; survival approximates benchmark numbers.
