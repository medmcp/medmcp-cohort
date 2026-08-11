# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Analysis dependencies (ehrapy, anndata, pandas, statsmodels) now load on first use instead of at import. Starting the MCP server no longer pays for them, cutting `import medmcp_cohort.server` from ~8.5s to ~0.8s and the stack-discovery handshake from ~9.3s to ~1.2s on aarch64. `medmcp_cohort.engine` resolves its exports lazily (PEP 562), so its public API is unchanged.

### Added

- Container scaffold: `Dockerfile` + `.dockerignore` + `.devcontainer` + `just docker-build`; `org.medmcp.stack` label; `rename.sh` also renames the Dockerfile and devcontainer.json; dev-container-first contributor docs.

- Initial template scaffold: pyproject + uv, ruff + pyright strict, pytest, just, pre-commit
- GitHub Actions CI workflow (lint, format-check, pyright, pytest on py3.12 / 3.13)
- Contributor docs: README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY
- Issue and PR templates with medical-context PHI warnings
- Rename helper script for one-shot placeholder replacement
