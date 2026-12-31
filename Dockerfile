# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a AS build
# hadolint ignore=DL3008 # Debian deletes old versions of its packages, so a fixed one stops building one day
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra cpu --extra serve --no-install-project
COPY CMakeLists.txt LICENSE README.md ./
COPY native native
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --extra cpu --extra serve --no-editable

FROM python:3.15-slim-trixie@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
# LightGBM needs libgomp1 and the slim image leaves it out
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
  && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin quantlab
COPY --from=build /opt/venv /opt/venv
COPY configs /quantlab/configs
# matplotlib writes a cache when it is imported, and the disk is read-only: /tmp has to be a tmpfs
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp
WORKDIR /quantlab
USER 10001:10001
ENTRYPOINT ["quantlab"]
CMD ["--help"]
