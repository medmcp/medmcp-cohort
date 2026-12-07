# syntax=docker/dockerfile:1
#
# medmcp-cohort — stack packaged as a fixed-environment MCP stdio server.
# Derives from the shared `medmcp-base` image (built in the medmcp-dev core repo:
# `just docker-base`). CPU stacks just use it; GPU stacks request the GPU in their
# stacks.d manifest (`--device nvidia.com/gpu=all`, CDI). Add any system packages
# or baked model weights your tools need before `uv sync`.
ARG BASE_IMAGE=medmcp-base:dev
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`, never
# by executing the image). Keep name/skills_path in sync with the package; set
# "gpu": true for GPU stacks (the core then launches with --device nvidia.com/gpu=all).
# "dataset_index" tells the core where index_dataset leaves its summary (relative to
# the indexed folder) and which tools build and answer from it; the core then quotes
# the summary's "description" when a chat names that folder (medmcp#179,
# docs/stack-dataset-index.md in the core). "requires_user_reply" names the tools
# that may run only with the user's own reply quoted verbatim (confirm_selection);
# the core then never runs them on a plan's approval alone (docs/plan-first.md in
# the core). tests/test_core_contract.py and tests/test_tool_annotations.py check it.
LABEL org.medmcp.stack='{"name": "medmcp-cohort", "gpu": false, "tool_timeout_sec": 1800, "skills_path": "/app/src/medmcp_cohort/skills", "dataset_index": {"summary": ".medmcp/dataset_summary.json", "build": "index_dataset", "query": ["summarize_dataset", "select_series", "query_index", "check_dataset"]}, "requires_user_reply": ["confirm_selection"]}'

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-cohort"

WORKDIR /app

# R and the MIT-licensed R package msprog (Montobbio et al.), for the confirmed
# disability accrual and PIRA/RAW events of ms_disability_events. R runs as a
# separate program (Rscript); see NOTICE. Ubuntu's r-base-core and its r-cran
# packages (both architectures, no compiler needed); msprog itself is pure R,
# pinned by version and SHA-256 (CRAN moves the current tarball to Archive/ once
# a newer version appears, so both places are tried).
ARG MSPROG_VERSION=1.0.1
ARG MSPROG_SHA256=df7b2dcfbea91406289587eaa0378e991e179d50747c27dbf82f4aabcb71454f
RUN apt-get update \
    && apt-get install -y --no-install-recommends r-base-core r-cran-dplyr r-cran-rlang curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && cd /tmp \
    && ( curl -fsSL -o msprog.tar.gz "https://cran.r-project.org/src/contrib/msprog_${MSPROG_VERSION}.tar.gz" \
         || curl -fsSL -o msprog.tar.gz "https://cran.r-project.org/src/contrib/Archive/msprog/msprog_${MSPROG_VERSION}.tar.gz" ) \
    && echo "${MSPROG_SHA256}  msprog.tar.gz" | sha256sum -c - \
    && R CMD INSTALL --no-docs --no-html msprog.tar.gz \
    && rm msprog.tar.gz \
    && Rscript -e 'library(msprog); v <- as.character(packageVersion("msprog")); cat("msprog", v, "\n"); stopifnot(v == Sys.getenv("MSPROG_VERSION"))'

# Frozen install from the committed lock (build-time network; runtime offline).
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra pixels

# BiomedCLIP (identify_body_regions) baked into a Hugging Face cache inside the
# image; at run time the stack has no network, so the cache is read offline.
ENV HF_HOME=/opt/hf
RUN /app/.venv/bin/python -c "import open_clip; m='hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'; open_clip.create_model_from_pretrained(m); open_clip.get_tokenizer(m)" \
    && chmod -R a+rX /opt/hf

ENV PATH=/app/.venv/bin:$PATH \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    UV_NO_SYNC=1

# stdio MCP server. tini reaps the process and forwards signals; stdio passes through.
ENTRYPOINT ["tini", "--", "medmcp-cohort"]
