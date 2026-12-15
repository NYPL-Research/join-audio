# ---- build stage: resolve deps from poetry.lock ----
FROM python:3.12.8-slim-bookworm AS build
ENV POETRY_VERSION=1.8.5 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=true
RUN pip install --no-cache-dir "poetry==$POETRY_VERSION"
WORKDIR /app
COPY pyproject.toml poetry.lock README.md ./
RUN poetry install --only main --no-root
COPY join_audio ./join_audio
RUN poetry install --only main

# ---- runtime stage ----
FROM python:3.12.8-slim-bookworm
COPY --from=build /app /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TZ=America/New_York
# Run as nobody:nogroup (65534) to match the NFS share's existing ownership
# (squashed). Override with --user UID:GID if the share moves to a service account.
USER 65534:65534
WORKDIR /data
ENTRYPOINT ["join_parts"]
