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
LABEL org.medmcp.stack='{"name": "medmcp-cohort", "gpu": false, "tool_timeout_sec": 1800, "skills_path": "/app/src/medmcp_cohort/skills"}'

WORKDIR /app

# scikit-misc (pulled in by ehrapy) ships no linux aarch64 wheel — not in any
# release, only x86_64/win/macos — so on arm64 uv falls back to the sdist and its
# meson build needs a C/Fortran toolchain. The base image has no compiler, so the
# build fails with "Unknown compiler(s): cc, gcc, clang, ...". amd64 installs a
# prebuilt wheel and needs none of this, hence the arch gate.
RUN if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends build-essential gfortran python3-dev && \
        rm -rf /var/lib/apt/lists/*; \
    fi

# Frozen install from the committed lock (build-time network; runtime offline).
COPY pyproject.toml uv.lock README.md LICENSE ./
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
