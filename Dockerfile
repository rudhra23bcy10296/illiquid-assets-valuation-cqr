FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install strictly pinned direct and transitive dependencies for reproducible builds.
COPY pyproject.toml requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY input/ ./input/

CMD ["sh", "-c", "python -m src.main --auto-input && pytest -v"]
