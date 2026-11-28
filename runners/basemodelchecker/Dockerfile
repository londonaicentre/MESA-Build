FROM python:3.13.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

COPY --from=types pyproject.toml /app/lib/types/
COPY --from=types src /app/lib/types/src
COPY --from=utils pyproject.toml /app/lib/utils/
COPY --from=utils src /app/lib/utils/src
COPY . /app/runners/basemodelchecker

WORKDIR /app/runners/basemodelchecker
RUN uv sync --frozen --no-dev

RUN useradd --create-home checker
USER checker

ENTRYPOINT ["/app/runners/basemodelchecker/.venv/bin/mesa-build-check-base-model"]
