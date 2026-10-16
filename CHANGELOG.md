# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `correlate`, `correlate_many`, `compare_groups` and `plot` are no longer
  registered as tools: group comparisons, correlations and figures moved to
  medmcp-stats. `export_cohort` (without `scans_dir`) writes the CSV that stats
  works on; the skill hands off to it. The engine code stays for the
  validation scripts.
- Licensed GPL-3.0-or-later, because the stack builds on pingouin (GPL-3.0).

### Added

- Container scaffold: `Dockerfile` + `.dockerignore` + `.devcontainer` + `just docker-build`; `org.medmcp.stack` label; `rename.sh` also renames the Dockerfile and devcontainer.json; dev-container-first contributor docs.

- Initial template scaffold: pyproject + uv, ruff + pyright strict, pytest, just, pre-commit
- GitHub Actions CI workflow (lint, format-check, pyright, pytest on py3.12 / 3.13)
- Contributor docs: README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY
- Issue and PR templates with medical-context PHI warnings
- Rename helper script for one-shot placeholder replacement
