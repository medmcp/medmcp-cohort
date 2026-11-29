"""medmcp-cohort: dataset indexing, series selection and cohort tables for MedMCP."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the only place the version is written; this reads it back
# from the installed distribution.
try:
    __version__ = version("medmcp-cohort")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0.0.0+local"
