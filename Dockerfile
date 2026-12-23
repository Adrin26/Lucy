# Two stages: the first one builds, the second one has only what Lucy needs to run.
FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv==0.13.3
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# First only the dependencies: this slow layer is reused until uv.lock changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
# Not root: a bug in Lucy must not own the container.
RUN useradd --uid 10001 --create-home lucy && mkdir /data && chown lucy /data
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 LUCY_DATA_DIR=/data
USER lucy
WORKDIR /home/lucy
VOLUME /data
EXPOSE 8400
CMD ["lucy", "serve", "--host", "0.0.0.0"]
